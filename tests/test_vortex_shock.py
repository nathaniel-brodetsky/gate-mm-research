from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.mftda import vortex_calib5 as v5
from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_depth as vd
from mmlab.mftda import vortex_shock as sh
from test_vortex_calib5 import grid_counts
from test_vortex_census import write_hours


def sid(x: int, y: int) -> int:
    return x * sh.SIDE + y


def two_speeds() -> np.ndarray:
    """The grid walk with four times more moves of the deep imbalance than of the best one."""
    c = grid_counts()
    for u in range(sh.NSTATE):
        for v in range(sh.NSTATE):
            if u // sh.SIDE == v // sh.SIDE:
                c[u, v] *= 4
    return c


def steady_hour(task: tuple[str, str, str, str]) -> dict[str, Any]:
    rng = np.random.default_rng([ord(ch) for ch in task[0] + task[1]])
    n = vc.SLOTS - 1
    hold = rng.random((2, n)) < 0.9  # each imbalance is drawn again in one slot of ten
    at = np.maximum.accumulate(np.where(hold, 0, np.arange(n)), axis=1)
    x = np.take_along_axis(rng.uniform(-1, 1, (2, n)), at, axis=1).astype(np.float32)
    return {"market": task[0], "hour": task[1], "ok": True, "imb": x[0], "deep": x[1]}


def test_flow_test_separates_a_cycle_from_a_reversible_chain() -> None:
    rng = np.random.default_rng(0)
    p, pi = v5.reversible_chain(grid_counts())
    flips = sh.sign_flips(40, 499, rng)
    null = v5.window_counts(v5.simulate(p, v5.draw_starts(pi, 40, rng), 4000, rng)).astype(np.int64)
    turned = v5.window_counts(v5.simulate(v5.plant(p, 0.5), v5.draw_starts(pi, 40, rng), 4000, rng)).astype(
        np.int64
    )
    a, b = sh.flow_test(list(null), flips), sh.flow_test(list(turned), flips)
    assert a["p"] > 0.01
    assert b["p"] == pytest.approx(1 / 500)
    assert b["rms_asymmetry"] > a["rms_asymmetry"]
    assert a["moves"] == 160_000


def test_flow_test_does_not_change_when_time_runs_backwards() -> None:
    c = [grid_counts(i, 50) for i in range(12)]
    flips = sh.sign_flips(12, 199, np.random.default_rng(1))
    fwd, back = sh.flow_test(c, flips), sh.flow_test([x.T for x in c], flips)
    assert fwd == pytest.approx(back)
    np.testing.assert_allclose(sh.flow_z(c), -sh.flow_z([x.T for x in c]))


def test_swept_area_of_a_square_and_of_its_mirror() -> None:
    square = [sid(1, 1), sid(3, 1), sid(3, 3), sid(1, 3)] * 20
    s = np.repeat(np.array(square, dtype=np.int64), 3)  # stays do not count as moves
    area, ok = sh.swept(s, (4, 8))
    np.testing.assert_allclose(area[0][ok], 4.0)
    np.testing.assert_allclose(area[1][ok], 8.0)
    assert not ok[-1]
    mirror = 24 - s  # bid and ask exchanged: both imbalances change sign
    np.testing.assert_allclose(sh.swept(mirror, (4, 8))[0][0][ok], 4.0)  # the turn does not
    np.testing.assert_allclose(sh.swept(s[::-1].copy(), (4,))[0][0][:100], -4.0)


def test_a_reversible_chain_sweeps_area_from_a_corner() -> None:
    p, pi = v5.reversible_chain(two_speeds())
    base = sh.expected_area(p, (5, 20))
    assert abs(pi @ base[1]) < 1e-9  # none on average over the stationary law
    assert base[1][sh.CORNERS[0]] > 0.1  # but some from a corner
    rng = np.random.default_rng(2)
    seq = v5.simulate(p, np.full(40_000, sh.CORNERS[0]), 20, rng)
    assert sh.cross_area(seq).sum(axis=1).mean() == pytest.approx(base[1][sh.CORNERS[0]], abs=0.06)


def test_matched_controls_remove_the_state_effect() -> None:
    p, pi = v5.reversible_chain(two_speeds())
    base = sh.expected_area(p)
    rows = []
    for i in range(30):
        seq, marks = sh.simulate_marked(p, p, pi, 5000, 1, np.random.default_rng([3, i]))
        got = sh.matched(seq[0], marks[0], ~marks[0], base)
        assert got is not None
        assert got["used"] <= got["shocks"]
        rows.append(got)
    c, d = (np.array([r[k] for r in rows])[:, 1] for k in ("c", "d"))
    assert abs(d.mean()) < 4 * d.std() / np.sqrt(30)
    assert c.mean() > 4 * c.std() / np.sqrt(30)
    none = np.zeros(5001, dtype=bool)
    assert sh.matched(seq[0], none, ~none, base) is None


def test_mean_test() -> None:
    rng = np.random.default_rng(4)
    flips = sh.sign_flips(50, 999, rng)
    x = rng.normal(size=(50, 3))
    assert sh.mean_test(x - x.mean(axis=0), flips)["p"] > 0.5
    r = sh.mean_test(x + np.array([0.0, 2.0, 0.0]), flips)
    assert r["p"] == pytest.approx(1 / 1000)
    assert r["hours"] == 50


def test_shocks_are_the_slots_above_the_median_of_the_traded_ones() -> None:
    buy = np.array([9.0, 0.0, 1.0, 0.0, 5.0, 0.0])
    sell = np.array([0.0, 0.0, 0.0, 3.0, 1.0, 0.0])
    shock, quiet, sign = sh.shocks_of(buy, sell)  # traded totals 9 1 3 6: median 4.5
    assert shock.tolist() == [False, False, False, True, False]
    assert quiet.tolist() == [True, False, False, False, True]
    assert sign.tolist() == [0, 1, -1, 1, 0]
    assert not sh.shocks_of(np.zeros(4), np.zeros(4))[0].any()


def test_slot_volumes_reads_only_the_wanted_hours(tmp_path: Path) -> None:
    h = 1_646_481_600  # 2022-03-05T12
    rows = [
        (h - 1.5, 7),
        (h + 0.05, 2),
        (h + 0.099999, -3),
        (h + 0.1, 4),
        (h + 3599.95, -5),
        (h + 3600.0, 8),
        (h + 7200.25, 6),
        (h + 90_000.0, 9),
    ]
    p = tmp_path / "t.csv.gz"
    for order in (rows, rows[::-1]):  # old files run from the end of the month to its start
        with gzip.open(p, "wt") as fh:
            fh.writelines(f"{t:.6f},{i + 1},100.5,{q}\n" for i, (t, q) in enumerate(order))
        out = sh.slot_volumes(p, [h, h + 7200])
        buy, sell = out[h]
        assert (buy[0], sell[0], buy[1], sell[-1]) == (2.0, 3.0, 4.0, 5.0)
        assert buy.sum() + sell.sum() == 14.0
        assert out[h + 7200][0][2] == 6.0


def test_month_deletes_its_file_records_errors_and_refuses_held_out_hours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_fetch(ref: Any, root: Path, timeout: float) -> Path:
        root.mkdir(parents=True)
        with gzip.open(root / "t.csv.gz", "wt") as fh:
            fh.write("1646481600.050000,1,100.5,2\n")
        return root / "t.csv.gz"

    monkeypatch.setattr(sh, "fetch", fake_fetch)
    r = sh._month(("BTC_USDT", "202203", ["2022-03-05T12"], str(tmp_path), "file://x"))
    assert r["hours"]["2022-03-05T12"][0][0] == 2.0
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(sh, "fetch", lambda ref, root, timeout: None)
    r = sh._month(("BTC_USDT", "202203", ["2022-03-05T12"], str(tmp_path), "file://x"))
    assert r == {"error": "missing trades file", "hours": {}}
    with pytest.raises(ValueError, match="development"):
        sh._month(("BTC_USDT", "202309", ["2023-09-01T00"], str(tmp_path), "file://x"))


def test_calibrate_small() -> None:
    hours = [grid_counts(i, 25).tolist() for i in range(12)]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sh, "STRENGTHS_A", (0.0, 1.0))
        mp.setattr(sh, "STRENGTHS_B", (0.0,))
        mp.setattr(sh, "CAL_FLIPS", 199)
        r = sh.calibrate({"BTC_USDT": {"per_hour": hours}}, reps=5)
    m = r["markets"]["BTC_USDT"]
    assert m["hours"] == 12
    assert m["A"]["1.0"]["rejected"] == 1.0
    assert set(m["B"]["0.0"]) == {"c", "d"}
    assert "D rejected" in sh.report_calibration(r)


def test_run_end_to_end_on_fake_hours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_month(task: tuple[str, str, list[str], str, str]) -> dict[str, Any]:
        rng = np.random.default_rng(len(task[2]))
        size = rng.exponential(size=(2, vc.SLOTS)) * (rng.random((2, vc.SLOTS)) < 0.1)
        return {"hours": {h: (size[0], size[1]) for h in task[2]}, "bytes": 10}

    write_hours(tmp_path / "h.csv", 60)
    monkeypatch.setattr(vd, "_hour", steady_hour)
    monkeypatch.setattr(sh, "_month", fake_month)
    monkeypatch.setattr(sh, "FLIPS", 199)
    per_hour = [grid_counts(i, 50) for i in range(12)]
    one = {"pooled": np.sum(per_hour, axis=0).tolist(), "per_hour": [x.tolist() for x in per_hour]}
    edges = {"edges_best": [-0.5, -0.1, 0.1, 0.5], "edges_deep": [-0.5, -0.1, 0.1, 0.5]}
    res = sh.run(
        tmp_path,
        tmp_path / "h.csv",
        every=4,
        offset=1,
        counts=dict.fromkeys(vc.MARKETS, one),
        edges=dict.fromkeys(vc.MARKETS, edges),
    )
    json.dumps(res)
    assert set(res["score"]) == {f"K{i}" for i in range(1, 10)}
    for m in res["markets"].values():
        assert m["B"]["any"]["hours"] == m["census_hours"]
        assert 0 < m["A"]["census"]["p"] <= 1
    assert "all slots" in sh.report(res)
    res["markets"]["BTC_USDT"]["B"]["buy"] = {"hours": 3}
    assert sh.score(res) == {}
    assert "too few hours" in sh.report(res)
