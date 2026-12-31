from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from _gate_synth import SynthMarket, write_gz
from mmlab.data_ingestion import gate_download
from mmlab.data_ingestion.gate_archive import archive_ref
from mmlab.mftda import vortex_calib5 as v5
from mmlab.mftda import vortex_fixed as vf
from mmlab.mftda import vortex_wide as vw
from test_vortex_calib5 import grid_counts
from test_vortex_census import H0


@pytest.fixture(autouse=True)
def absent_files_are_404(monkeypatch: pytest.MonkeyPatch) -> None:
    def fetch(ref: Any, root: Path) -> Path | None:
        return gate_download.fetch(ref, root) if Path(ref.url.removeprefix("file://")).exists() else None

    monkeypatch.setattr(vw, "fetch", fetch)


def name(i: int) -> str:
    return (H0 + timedelta(hours=i)).strftime("%Y-%m-%dT%H")


def archive(tmp: Path, market: str, hours: int, seed: int = 3) -> str:
    """Consecutive hourly files of one synthetic market; returns the base address."""
    base = f"file://{tmp}/server"
    s = SynthMarket("futures", seed=seed)
    for i in range(hours):
        h = H0 + timedelta(hours=i)
        ref = archive_ref("futures_usdt", "orderbooks", market, h.strftime("%Y%m"), h.day, h.hour, base)
        path = Path(ref.url.removeprefix("file://"))
        path.parent.mkdir(parents=True, exist_ok=True)
        write_gz(path, s.hour(int(h.timestamp()), steps=3000))
    return base


def test_grid_hours_stay_inside_and_cover_the_day() -> None:
    fit, test = vw.grid_hours(vw.FIT_STEP, vw.FIT_OFFSET), vw.grid_hours(vw.STEP, vw.TEST_OFFSET)
    assert not set(fit) & set(test)
    assert (len(fit), len(test)) == (65, 258)
    assert test[-1] < "2023-08-31T23"
    assert len({h[-2:] for h in test}) == 24


def test_an_hour_has_to_link_to_the_next(tmp_path: Path) -> None:
    base = archive(tmp_path, "SOL_USDT", 3)
    r = vw._hour(("SOL_USDT", name(0), str(tmp_path / "w"), base, None))
    assert r["ok"], r
    assert r["best"].dtype == np.float32
    assert ("band", 20) in r["imb"]
    assert vw._hour(("SOL_USDT", name(2), str(tmp_path / "w"), base, None))["error"] == "missing"
    other = archive(tmp_path / "b", "SOL_USDT", 3, seed=8)
    swap = "SOL_USDT-" + (H0 + timedelta(hours=1)).strftime("%Y%m%d%H") + ".csv.gz"
    a, b = (next(Path(x.removeprefix("file://")).rglob(swap)) for x in (base, other))
    a.write_bytes(b.read_bytes())
    r = vw._hour(("SOL_USDT", name(0), str(tmp_path / "w"), base, None))
    assert r["error"] == "next hour does not link"
    assert list((tmp_path / "w").iterdir()) == []
    with pytest.raises(ValueError, match="development"):
        vw._hour(("SOL_USDT", "2023-08-31T23", str(tmp_path), base, None))


def test_clean_z_and_mirror() -> None:
    c = grid_counts()
    z = vw.clean_z(c)
    np.testing.assert_allclose(vw.clean_z(c.T), -z, atol=1e-9)
    assert np.abs(vw.clean_z(c + c.T)).max() < 1e-9
    assert vw.mirror(vw.clean_z(c + c[::-1, ::-1])) == pytest.approx(1.0)
    assert vw.mirror(vw.clean_z(c + c[::-1, ::-1].T)) == pytest.approx(-1.0)


def made(p: float = 0.0001, verdict: str = "V", mean: float = 0.02, like: float = 0.8) -> dict[str, Any]:
    return {
        "enters": True,
        "verdict": {"verdict": verdict},
        "like_step8": like,
        "variants": {"band": {"all": {"p": 0.0001}, "ratchet_clean": {"p": p, "mean": [mean]}}},
    }


def test_score_and_outcome() -> None:
    ms: dict[str, Any] = {m: made() for m in vw.MAIN + vw.WIDE}
    s = vw.score(ms)
    assert all(s[f"N{i}"] for i in range(1, 7))
    assert s["outcome"] == "repeats"
    s = vw.score(ms | {"SOL_USDT": made(mean=-0.02)})
    assert (s["N2"], s["N3"], s["outcome"]) == (True, False, "repeats on part of the contracts")
    s = vw.score(ms | {m: made(verdict="R") for m in vw.MAIN[:2]})
    assert (s["main_repeats"], s["outcome"]) == (1, "does not repeat")
    s = vw.score(ms | {m: {"enters": False} for m in vw.MAIN[:2]})
    assert s["outcome"] == "not tested"
    s = vw.score(ms | {m: made(p=0.2) for m in vw.WIDE[:3]})
    assert (s["wide_repeats"], s["N5"], s["N6"]) == (3, True, False)


def test_run_goes_on_from_its_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = archive(tmp_path, "SOL_USDT", 9)
    monkeypatch.setattr(vw, "FLIPS", 199)
    monkeypatch.setattr(vw, "MAIN", ("SOL_USDT",))
    monkeypatch.setattr(vw, "WIDE", ("DOT_USDT",))  # no files: does not enter
    p, pi = v5.reversible_chain(grid_counts())
    seq = v5.simulate(p, v5.draw_starts(pi, 1, np.random.default_rng(1)), 5000, np.random.default_rng(2))
    counts = {"clean": v5.move_counts(seq[0]).tolist()}
    step8 = {"BTC_USDT": {"variants": {"band": {"counts": counts}}}}
    hours = ([name(0), name(2)], [name(1), name(3), name(5), name(7)])
    args = (tmp_path / "w", tmp_path / "parts", base)
    res = vw.run(*args, hours=hours, step8=step8)
    sol = res["markets"]["SOL_USDT"]
    assert sol["hours"] == 4
    assert sol["enters"]
    assert not res["markets"]["DOT_USDT"]["enters"]
    assert res["markets"]["DOT_USDT"]["fit_skipped"] == {"missing": 2}
    assert "does not enter" in vw.report(res)
    assert set(sol["variants"]) == set(vf.VARIANTS)

    def fail(*a: Any, **k: Any) -> Any:
        raise AssertionError("a finished contract is not read again")

    monkeypatch.setattr(vw, "contract", fail)
    again = vw.run(*args, hours=hours, step8=step8)
    assert json.dumps(again) == json.dumps(res)
    with pytest.raises(ValueError, match="overlap"):
        vw.run(*args, hours=(hours[0], hours[0]), step8=step8)
