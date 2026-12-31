from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.mftda import vortex_calib5 as v5
from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_fixed as vf
from mmlab.mftda import vortex_shock as sh
from mmlab.mftda import vortex_turn as vt
from mmlab.mftda import vortex_wide as vw
from test_vortex_calib5 import grid_counts


def hours_of(p: Any, pi: Any, seed: int, hours: int = 40, moves: int = 3000) -> Any:
    rng = np.random.default_rng(seed)
    return np.array([v5.move_counts(s) for s in v5.simulate(p, v5.draw_starts(pi, hours, rng), moves, rng)])


def test_the_hours_are_new() -> None:
    step9 = set(vw.grid_hours(vw.STEP, vw.TEST_OFFSET)) | set(vw.grid_hours(vw.FIT_STEP, vw.FIT_OFFSET))
    hs = vt.turn_hours("SOL_USDT")
    assert len(hs) == 257
    assert not set(hs) & step9
    btc = vt.turn_hours("BTC_USDT")
    assert set(btc) < set(hs)
    good = vc.good_hours(vc.HOURS_CSV, "BTC_USDT")
    assert not set(btc) & {h for o in vt.READ_BIG for h in vc.pick(good, o, vc.EVERY)}


def test_the_area_has_the_sign_of_the_planted_cycle() -> None:
    p, pi = v5.reversible_chain(grid_counts())
    flips = sh.sign_flips(40, 999, np.random.default_rng(0))
    q = v5.plant(p, 0.7)
    up = hours_of(q, pi, 1)
    a = vt.turn_test(up, flips)
    b = vt.turn_test(up.transpose(0, 2, 1), flips)  # time backwards
    still = vt.turn_test(hours_of(p, pi, 2), flips)
    assert a["area"] > 0
    assert a["p"] == pytest.approx(1 / 1000)
    assert b["area"] == pytest.approx(-a["area"])
    assert b["p"] == a["p"]
    assert still["p"] > 0.01
    assert abs(a["area"]) > 4 * a["se"]
    mirrored = up[:, ::-1, ::-1]  # bid and ask exchanged
    assert vt.turn_test(mirrored, flips)["area"] == pytest.approx(a["area"])
    swapped = up.reshape(-1, 5, 5, 5, 5).transpose(0, 2, 1, 4, 3).reshape(-1, 25, 25)  # best and band
    assert vt.turn_test(swapped, flips)["area"] == pytest.approx(-a["area"])


def test_a_band_that_leads_gives_a_negative_area() -> None:
    # band up, best up, band down, best down, again and again; coordinates (best, band)
    loop = [(1, 1), (1, 3), (3, 3), (3, 1)]
    seq = np.array([b * 5 + d for b, d in loop * 100], dtype=np.int64)
    c = v5.move_counts(seq)[None].repeat(3, axis=0)
    a, m = vt.hourly_area(c)
    assert (a < 0).all()
    assert (a / m)[0] == pytest.approx(-1.0, abs=0.02)  # an area of 4 in every 4 moves


def test_ranks_and_the_shift_test() -> None:
    np.testing.assert_allclose(vt.ranks(np.array([5.0, np.nan, 1.0])), [2**-0.5, 0.0, -(2**-0.5)])
    assert vt.ranks(np.ones(4)).tolist() == [0.0] * 4
    rng = np.random.default_rng(1)
    s = rng.normal(size=(4, 100))
    a = s + rng.normal(size=(4, 100))
    a[0, :10] = np.nan
    r = vt.hours_test(a, s)
    assert r["rho"] > 0.5
    assert r["p"] == pytest.approx(0.01)
    assert vt.hours_test(a, -s)["p"] > 0.9
    assert len(r["by_contract"]) == 4


def made(area: float, p: float = 0.0001, se: float = 4.0) -> dict[str, Any]:
    return {"enters": True, "turn": {"area": area, "p": p, "se": se}}


def test_score() -> None:
    ms: dict[str, Any] = {m: made(-60.0) for m in vt.SEVEN}
    ms |= {
        "XRP_USDT": made(50.0),
        "FIL_USDT": made(5.0, 0.3),
        "BTC_USDT": made(-2.0, 0.6),
        "ETH_USDT": made(-20.0),
    }
    ac = {"rho_contracts": 0.7, "hours": {"p": 0.004}}
    s = vt.score(ms, ac)
    assert all(s[f"O{i}"] for i in range(1, 7))
    assert s["outcome"] == "the turn is confirmed"
    s = vt.score(ms | {"BNB_USDT": made(-30.0, 0.2), "ETH_USDT": made(-26.0)}, ac)
    assert (s["O1"], s["O3"], s["outcome"]) == (False, False, "the turn is confirmed")
    s = vt.score(ms | {"XRP_USDT": made(-50.0)}, ac)
    assert (s["O2"], s["outcome"]) == (False, "confirmed in part")
    s = vt.score(ms | {m: made(60.0) for m in vt.SEVEN[:4]}, {"rho_contracts": None, "hours": None})
    assert (s["O5"], s["O6"], s["outcome"]) == (False, False, "not confirmed")


def test_run_goes_on_from_its_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p, pi = v5.reversible_chain(grid_counts())
    q = v5.plant(p, 0.7)

    def hour(task: tuple[str, str, str, str, dict[str, Any]]) -> dict[str, Any]:
        market, h, _, _, grid = task
        assert grid == {"of": market}
        rng = np.random.default_rng([ord(ch) for ch in market + h])
        seq = v5.simulate(q, v5.draw_starts(pi, 1, rng), 2000, rng)[0]
        one = vf.split_kinds(seq, rng.integers(0, 3, len(seq)))
        split = np.array([one] * len(vf.VARIANTS))
        return {"hour": h, "ok": True, "tick": "0.1", "split": split, "spread": float(rng.random())}

    monkeypatch.setattr(vw, "_hour", hour)
    monkeypatch.setattr(vt, "FLIPS", 199)
    grids = {m: {"of": m} for m in vt.MARKETS}
    hs = vw.grid_hours(vw.STEP, vt.OFFSET)[:12]
    res = vt.run(tmp_path, tmp_path / "parts", hours=hs, grids=grids)
    json.dumps(res)
    assert res["score"]["negative_of_seven"] == 0  # the planted cycle turns the other way
    assert res["across"]["contracts"] == 11
    assert res["across"]["hours"]["shifts"] == 12
    assert "rank corr" in vt.report(res)

    def fail(*a: Any, **k: Any) -> Any:
        raise AssertionError("a finished contract is not read again")

    monkeypatch.setattr(vt, "contract", fail)
    assert json.dumps(vt.run(tmp_path, tmp_path / "parts", hours=hs, grids=grids)) == json.dumps(res)
