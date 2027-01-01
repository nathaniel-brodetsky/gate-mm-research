from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.data_ingestion import bybit_book_file as bb
from mmlab.mftda import vortex_common as co
from mmlab.mftda import vortex_tick as tk
from mmlab.mftda import vortex_turn as vt
from mmlab.mftda import vortex_venue as vv
from mmlab.mftda import vortex_wide as vw
from test_vortex_common import counts


def test_periods_avoid_the_changes_and_the_contracts_are_new() -> None:
    names = (*tk.SWITCH, *tk.NEAR_RULE, *tk.STILL)
    assert len(names) == len(set(names)) == 40
    assert len(tk.SWITCH) == 11
    assert not {f"{m}_USDT" for m in names} & {*vt.MARKETS, *co.NEW}
    for m in names:
        days = []
        for d in tk.periods(m):
            fit, test = tk.split_days(d)
            assert (len(fit), len(test)) == (4, 12)
            assert not set(fit) & set(test)
            days += fit + test
        assert len(set(days)) == 32
        assert not {"2023-02-03", "2023-02-04"} & set(days) or m in tk.NEAR_RULE + tk.LATE
        assert not {"2023-02-24", "2023-02-25"} & set(days)
    early = tk.split_days(tk.P1)
    assert max(early[0] + early[1]) == "2023-02-02"
    late = tk.split_days(tk.P3)
    assert max(late[0] + late[1]) == "2023-02-23"


def test_label() -> None:
    assert [tk.label(x) for x in (0.5, 3.5, 5.0, 7.0, 20.0)] == ["in", "in", "between", "out", "out"]


def test_mean_difference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tk, "PERMUTATIONS", 1999)
    r = tk.mean_difference([0.8, 0.9, 0.7, 0.8, 0.9], [0.0, 0.1, -0.1, 0.0, 0.1, 0.05], 1)
    assert r["difference"] > 0.7
    assert r["p"] < 0.01
    assert tk.mean_difference([0.0, 0.1, 0.0], [0.1, 0.0, 0.0], 1)["p"] > 0.3


def made(bp: float, like: float, area: float = 50.0) -> dict[str, Any]:
    return {
        "enters": True,
        "tick_bp": bp,
        "label": tk.label(bp),
        "like": like,
        "turn": {"area": area, "p": 0.0001},
    }


def test_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tk, "PERMUTATIONS", 1999)
    ms: dict[str, Any] = {m: {"before": made(12, 0.1, -5), "after": made(1.2, 0.9)} for m in tk.SWITCH}
    ms |= {m: {"before": made(5, 0.5), "after": made(2, 0.9)} for m in tk.NEAR_RULE}
    ms |= {m: {"before": made(12, 0.1), "after": made(12, 0.15)} for m in tk.STILL}
    ms |= {m: {"before": made(2, 0.9), "after": made(2, 0.95)} for m in tk.STILL[:6]}
    s = tk.score(ms)
    assert [s[f"S{i}"] for i in range(1, 5)] == [True, True, True, True]
    assert s["outcome"] == "the tick sets the form"
    assert s["labels_right"] == {"in": (12, 12), "out": (36, 36)}
    had = {m: {"before": made(12, 0.85), "after": made(1.2, 0.9)} for m in tk.SWITCH}
    s = tk.score(ms | had)  # the form was there before the change
    assert (s["S1"], s["outcome"]) == (False, "the tick does not set the form")
    s = tk.score(ms | {m: had[m] for m in tk.SWITCH[:5]})
    assert (len(s["form_appears"]), s["outcome"]) == (6, "the tick sets the form in part")
    drift = {m: {"before": made(12, 0.1), "after": made(12, 0.9)} for m in tk.STILL}
    s = tk.score(ms | drift)  # the same jump without a change of the tick
    assert (s["S1"], s["S2"], s["outcome"]) == (True, False, "the tick does not set the form")
    gone = {m: {"before": {"enters": False}, "after": made(1.2, 0.9)} for m in tk.SWITCH[:4]}
    s = tk.score(ms | gone)
    assert (s["valid_switches"], s["outcome"]) == (7, "not tested")


def test_run_goes_on_from_its_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def day(task: Any) -> dict[str, Any]:
        symbol, d, _, _, grid = task
        fine = d >= "2023-02-04" and symbol != "VETUSDT"
        out: dict[str, Any] = {"day": d, "ok": True, "tick": "0.1" if fine else "1", "level5": 4.0}
        out |= {"bytes": 1, "tick_bp": 1.5 if fine else 15.0}
        if grid is None:
            x = np.random.default_rng(1).uniform(-1, 1, 500).astype(np.float32)
            return out | {"best": x, "band": dict.fromkeys(vv.WIDTHS, x)}
        seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(symbol + d))
        return out | {"counts": counts(0.7 if fine else 0.0, 4000, seed), "spread": 0.99, "zero": 0.0}

    monkeypatch.setattr(vv, "_day", day)
    monkeypatch.setattr(vv, "FLIPS", 199)
    monkeypatch.setattr(tk, "PERMUTATIONS", 199)
    for k, v in {"SWITCH": ("ICP",), "NEAR_RULE": (), "STILL": ("VET",), "SWITCH_MIN": 1}.items():
        monkeypatch.setattr(tk, k, v)
    common = vw.clean_z(counts(0.7, 200_000, 9)).tolist()
    res = tk.run(tmp_path, tmp_path / "parts", template=common)
    json.dumps(res)
    icp = res["markets"]["ICP"]
    assert icp["before"]["like"] < 0.5
    assert icp["after"]["like"] > 0.7
    assert (icp["before"]["label"], icp["after"]["label"]) == ("out", "in")
    assert res["score"]["form_appears"] == ["ICP"]
    assert "STILL" in tk.report(res)

    def fail(*a: Any, **k: Any) -> Any:
        raise AssertionError("a finished contract is not read again")

    monkeypatch.setattr(tk, "period", fail)
    assert json.dumps(tk.run(tmp_path, tmp_path / "parts", template=common)) == json.dumps(res)


def test_the_day_reports_its_relative_tick(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_vortex_venue import DAY, stream, write_day

    src = write_day(tmp_path / "d.zip", stream())

    def fake(url: str, dest: Path) -> bool:
        dest.parent.mkdir(parents=True)
        dest.write_bytes(src.read_bytes())
        return True

    monkeypatch.setattr(bb, "download", fake)
    r = vv._day(("XRPUSDT", DAY, str(tmp_path / "w"), "x", None))
    assert r["tick_bp"] == pytest.approx(10.0, rel=0.1)  # a tick of 0.01 at a price near 10
