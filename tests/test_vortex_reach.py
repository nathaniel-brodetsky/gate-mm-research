from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.data_ingestion import bybit_book_file as bb
from mmlab.mftda import vortex_common as co
from mmlab.mftda import vortex_reach as rc
from mmlab.mftda import vortex_sign as sg
from mmlab.mftda import vortex_tick as tk
from mmlab.mftda import vortex_turn as vt
from mmlab.mftda import vortex_venue as vv
from test_vortex_common import counts
from test_vortex_venue import DAY, stream, write_day


def test_days_and_contracts() -> None:
    names = (*rc.OLD, *rc.NEW)
    assert len(names) == len(set(names)) == 120
    assert not {f"{m}_USDT" for m in names} & {*vt.MARKETS, *co.NEW}
    fit, test = rc.split_days()
    assert (len(fit), len(test)) == (4, 20)
    assert not set(fit) & set(test)
    assert min(fit + test) > max(sg.split_days()[0] + sg.split_days()[1])


def test_width_at() -> None:
    assert rc.width_at(1.5, 30) == 20
    assert rc.width_at(10.0, 30) == 3
    assert rc.width_at(10.0, 60) == 6
    assert rc.width_at(20.0, 30) is None
    for bp in np.geomspace(0.3, 40, 60):
        w = rc.width_at(float(bp), 30)
        assert w is None or 30 / 1.41 < w * bp < 30 * 1.41


def made(bp: float, area: Callable[[float, int], float]) -> dict[str, Any]:
    return {
        "enters": True,
        "tick_class": rc.tick_class(bp),
        "width_at": {str(x): rc.width_at(bp, x) for x in rc.REACH},
        "turn": {str(w): {"area": area(bp, w), "p": 0.0001} for w in vv.WIDTHS},
    }


def world(area: Callable[[float, int], float]) -> dict[str, Any]:
    small = np.linspace(1.1, 1.6, 12)
    large = np.linspace(7.5, 13.5, 12)
    return {f"m{i}": made(float(b), area) for i, b in enumerate([*small, *large])}


def test_score_tells_the_tick_from_the_distance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tk, "PERMUTATIONS", 1999)
    monkeypatch.setattr(rc, "FLIPS", 1999)
    s = rc.score(world(lambda bp, w: 30 - 20 * math.log(bp)))
    assert (s["U1"], s["U2"], s["U3"]) == (True, True, False)
    assert s["outcome"] == "the tick counts and the distance is not seen to"
    s = rc.score(world(lambda bp, w: 80 - 20 * math.log(bp * w)))
    assert (s["U2"], s["U3"]) == (False, True)
    assert abs(s["equal"]["30"]["left"]) < 0.25
    assert s["outcome"] == "the distance accounts for the direction"
    s = rc.score(world(lambda bp, w: 80 - 20 * math.log(bp) - 10 * math.log(bp * w)))
    assert (s["U2"], s["U3"]) == (True, True)
    assert s["outcome"] == "the tick and the distance both count"
    few = dict(list(world(lambda bp, w: 1.0).items())[:20])
    s = rc.score(few)
    assert s["outcome"] == "not tested"
    json.dumps(s)


def test_run_goes_on_from_its_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def day(task: Any) -> dict[str, Any]:
        symbol, d, _, _, grid = task
        if symbol == "AGLDUSDT":
            return {"day": d, "ok": False, "error": "missing"}
        fine = symbol == "APEUSDT"
        out: dict[str, Any] = {"day": d, "ok": True, "tick": "1", "level5": 4.0, "spread": 0.99}
        out["tick_bp"] = 1.5 if fine else 10.0
        if grid is None:
            x = np.random.default_rng(1).uniform(-1, 1, 500).astype(np.float32)
            return out | {"best": x, "band": dict.fromkeys(vv.WIDTHS, x)}
        assert set(grid["bands"]) == {str(w) for w in vv.WIDTHS}
        seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(symbol + d))
        c = counts(0.7, 4000, seed)
        by = {w: (c if fine else c.T) for w in vv.WIDTHS}
        return out | {"counts": c, "zero": 0.0, "counts_by_width": by}

    monkeypatch.setattr(vv, "_day", day)
    monkeypatch.setattr(vv, "FLIPS", 199)
    monkeypatch.setattr(rc, "OLD", ("APE", "VET"))
    monkeypatch.setattr(rc, "NEW", ("AGLD",))
    res = rc.run(tmp_path, tmp_path / "parts")
    ape, vet, agld = (res["markets"][m] for m in ("APE", "VET", "AGLD"))
    assert (ape["tick_class"], vet["tick_class"]) == ("small", "large")
    assert ape["width_at"] == {"30": 20, "60": 50}
    assert ape["turn"]["20"]["area"] * vet["turn"]["3"]["area"] < 0
    assert (agld["enters"], agld["fit_skipped"]) == (False, {"missing": 4})
    assert res["score"]["outcome"] == "not tested"
    assert "does not enter" in rc.report(res)

    def fail(*a: Any, **k: Any) -> Any:
        raise AssertionError("a finished contract is not read again")

    monkeypatch.setattr(rc, "contract", fail)
    assert json.dumps(rc.run(tmp_path, tmp_path / "parts")) == json.dumps(res)


def test_a_day_at_every_width(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = write_day(tmp_path / "d.zip", stream())

    def fake(url: str, dest: Path) -> bool:
        dest.parent.mkdir(parents=True)
        dest.write_bytes(src.read_bytes())
        return True

    monkeypatch.setattr(bb, "download", fake)
    task = ("XRPUSDT", DAY, str(tmp_path / "w"), "x")
    grid = vv.make_grid([vv._day((*task, None))])
    plain = vv._day((*task, grid))
    assert "counts_by_width" not in plain
    bands = {str(w): grid["band"] for w in vv.WIDTHS}
    r = vv._day((*task, grid | {"bands": bands}))
    assert set(r["counts_by_width"]) == set(vv.WIDTHS)
    np.testing.assert_array_equal(r["counts_by_width"][grid["width"]], plain["counts"])
    np.testing.assert_array_equal(r["counts"], plain["counts"])
    for w in vv.WIDTHS:
        one = vv._day((*task, grid | {"far": {"width": w, "band": grid["band"]}}))
        np.testing.assert_array_equal(r["counts_by_width"][w], one["counts_far"])
