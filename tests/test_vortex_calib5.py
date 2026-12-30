from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.mftda import vortex_calib5 as vcal
from mmlab.mftda import vortex_depth as vd
from test_vortex_census import write_hours
from test_vortex_depth import fake_depth_hour

N = vcal.NSTATE


def grid_counts(seed: int = 0, scale: int = 400) -> np.ndarray:
    """Counts of a walk on the 5 x 5 grid: neighbours often, diagonals rarely, a little asymmetry."""
    rng = np.random.default_rng(seed)
    c = np.zeros((N, N), dtype=np.int64)
    for u in range(N):
        ux, uy = divmod(u, vcal.SIDE)
        for v in range(N):
            vx, vy = divmod(v, vcal.SIDE)
            d = abs(ux - vx) + abs(uy - vy)
            if d == 1:
                c[u, v] = rng.poisson(scale)
            elif d == 2 and abs(ux - vx) == 1:
                c[u, v] = rng.poisson(scale // 10)
    return c


def test_the_reversible_chain_satisfies_detailed_balance() -> None:
    p, pi = vcal.reversible_chain(grid_counts())
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_allclose(pi.sum(), 1.0)
    flow = pi[:, None] * p
    np.testing.assert_allclose(flow, flow.T, atol=1e-12)
    np.testing.assert_allclose(vcal.stationary(p), pi, atol=1e-9)
    assert vcal.true_epr(p) == pytest.approx(0.0, abs=1e-12)


def test_a_state_with_no_moves_keeps_a_zero_row() -> None:
    c = grid_counts()
    c[7, :] = 0
    c[:, 7] = 0
    p, pi = vcal.reversible_chain(c)
    assert p[7].sum() == 0
    assert pi[7] == 0
    assert vcal.stationary(p)[7] == 0


def test_planting_breaks_detailed_balance_by_the_strength() -> None:
    p, _ = vcal.reversible_chain(grid_counts())
    np.testing.assert_allclose(vcal.plant(p, 0.0), p)
    eprs = [vcal.true_epr(vcal.plant(p, a)) for a in (0.1, 0.25, 0.5)]
    assert all(e > 0 for e in eprs)
    assert eprs == sorted(eprs)
    assert vcal.true_epr(vcal.plant(p, 1.0)) == float("inf")  # a one-way edge
    q = vcal.plant(p, 0.5)
    np.testing.assert_allclose(q.sum(axis=1), 1.0)
    u, v = vcal.cycle_edges()[0]
    assert q[u, v] > q[v, u]  # the cycle runs the way it is listed (rows are renormalised, so only the sign)
    q1 = vcal.plant(p, 1.0)
    assert q1[v, u] == 0.0
    bad = p.copy()
    bad[u, v] = 0.0
    with pytest.raises(ValueError, match="not in the support"):
        vcal.plant(bad, 0.1)


def test_simulation_follows_the_support_and_the_stationary_law() -> None:
    p, pi = vcal.reversible_chain(grid_counts())
    rng = np.random.default_rng(1)
    seq = vcal.simulate(p, vcal.draw_starts(pi, 200, rng), 2000, rng)
    assert seq.shape == (200, 2001)
    u, v = seq[:, :-1].ravel(), seq[:, 1:].ravel()
    assert (p[u, v] > 0).all()
    share = np.bincount(seq.ravel(), minlength=N) / seq.size
    np.testing.assert_allclose(share, pi, atol=0.01)


def test_area_and_epr_on_known_paths() -> None:
    def sid(x: int, y: int) -> int:
        return int(np.ravel_multi_index((x, y), vd.SHAPE))

    square = np.array([[sid(2, 2), sid(3, 2), sid(3, 3), sid(2, 3), sid(2, 2)]])
    assert vcal.t_area(square)[0] == pytest.approx(1.0)
    assert vcal.t_area(square[:, ::-1].copy())[0] == pytest.approx(1.0)  # the area is absolute
    line = np.array([[sid(2, 2), sid(3, 2), sid(2, 2), sid(3, 2)]])
    assert vcal.t_area(line)[0] == 0.0
    a, b = sid(2, 2), sid(3, 2)
    assert vcal.t_epr(np.array([[a, b, a, b, a]]))[0] == pytest.approx(0.0)  # 2 there, 2 back
    one_way = np.array([[a, b, a, b, a, b]])  # 3 there, 2 back
    assert vcal.t_epr(one_way)[0] == pytest.approx(1 * np.log(3.5 / 2.5))


def test_window_counts_agree_with_move_counts() -> None:
    p, pi = vcal.reversible_chain(grid_counts())
    rng = np.random.default_rng(2)
    seq = vcal.simulate(p, vcal.draw_starts(pi, 5, rng), 300, rng)
    n = vcal.window_counts(seq)
    for i in range(5):
        np.testing.assert_array_equal(n[i], vcal.move_counts(seq[i]))


def small(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in {
        "WINDOW_MOVES": 150,
        "R_NULL": 3000,
        "R_POWER": 600,
        "R_HET": 300,
        "R_SELF": 40,
        "R_INNER": 40,
    }.items():
        monkeypatch.setattr(vcal, k, v)
    monkeypatch.setattr(vcal, "STRENGTHS", (0.0, 0.5, 1.0))


def test_calibrate_market_has_the_right_shape_and_power_grows(monkeypatch: pytest.MonkeyPatch) -> None:
    small(monkeypatch)
    pooled = grid_counts()
    hours = [grid_counts(i, 60) for i in range(1, 6)]
    r = vcal.calibrate_market(pooled, hours, seed=3)
    assert r["pairs_in_support"] > 40
    assert set(r["power"]) == {"0.0", "0.5", "1.0"}
    for s in vcal.STATS:
        assert r["power"]["1.0"][s] > r["power"]["0.0"][s]
        assert 0.0 <= r["homogeneous_fpr"][s] <= 0.2
    assert r["power"]["0.0"]["true_epr_per_window"] == pytest.approx(0.0, abs=1e-9)
    assert r["power"]["1.0"]["true_epr_per_window"] is None  # infinite: a one-way edge
    assert r["power"]["0.5"]["true_epr_per_window"] > 0
    assert r["heterogeneous_fpr"]["hours"] == 5
    assert set(r["self"]) == {"0.0", "0.25", "1.0"}
    json.dumps(r)


def test_fit_counts_pool_the_hours() -> None:
    fit = [fake_depth_hour(("BTC_USDT", f"2022-01-01T{h:02d}", "", "")) for h in range(3)]
    pooled, per_hour = vcal.fit_counts(fit)
    assert len(per_hour) == 3
    np.testing.assert_array_equal(pooled, np.sum(per_hour, axis=0))
    assert (np.diag(pooled) == 0).all()


def test_read_counts_run_and_main_on_fake_hours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    small(monkeypatch)
    write_hours(tmp_path / "h.csv", 48)
    monkeypatch.setattr(vd, "_hour", fake_depth_hour)
    counts = vcal.read_counts(tmp_path, tmp_path / "h.csv", every=6, offset=1)
    assert set(counts) == {"BTC_USDT", "ETH_USDT"}
    assert counts["BTC_USDT"]["fit_hours"] >= 5
    json.dumps(counts)
    cin = tmp_path / "counts.json"
    cin.write_text(json.dumps(counts))
    # a random-walk fake has no edge around the centre of the grid for every state: use the real shape
    monkeypatch.setattr(vcal, "calibrate_market", lambda p, h, seed: {"stub": seed})
    monkeypatch.setattr(vcal, "score", lambda res: {"H1": True})
    monkeypatch.setattr(vcal, "report", lambda res: "report")
    out = tmp_path / "out.json"
    assert vcal.main(["--counts-in", str(cin), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["markets"]["BTC_USDT"] == {
        "stub": 20261230,
        "fit_hours": counts["BTC_USDT"]["fit_hours"],
        "skipped": {},
    }
    assert "report" in capsys.readouterr().out


def test_main_needs_exactly_one_source(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        vcal.main(["--out", str(tmp_path / "o.json")])
    with pytest.raises(SystemExit):
        vcal.main(["--root", str(tmp_path), "--counts-in", str(tmp_path / "c.json"), "--out", "o"])


def test_score_reads_the_bands() -> None:
    def market(
        hom: float = 0.05,
        het: float = 0.05,
        self_epr: float = 0.05,
        self_area: float = 0.05,
        high: float = 0.8,
        low: float = 0.1,
        weak: float = 0.05,
        epr_half: float = 0.2,
        area_half: float = 0.4,
    ) -> dict[str, Any]:
        power = {
            "1.0": {"epr": 0.9, "area": high},
            "0.1": {"epr": low, "area": low},
            "0.5": {"epr": epr_half, "area": area_half},
        }
        for a in vcal.WEAK_A:
            power[str(a)] = {"epr": weak, "area": weak}
        return {
            "homogeneous_fpr": {"epr": hom, "area": hom},
            "heterogeneous_fpr": {"epr": het, "area": het, "hours": 60},
            "self": {"0.0": {"epr": self_epr, "area": self_area}},
            "power": power,
        }

    def sc(m: dict[str, Any]) -> dict[str, bool]:
        return vcal.score({"markets": {"BTC_USDT": m, "ETH_USDT": m}})

    base = sc(market())
    assert [base[k] for k in ("H1", "H2", "H3", "H4", "H5", "H6")] == [True, False, False, True, True, True]
    s = sc(market(het=0.12, self_epr=0.12))
    assert s["H2"]
    assert s["H3"]
    assert not sc(market(hom=0.09))["H1"]
    assert not sc(market(high=0.3))["H4"]
    assert not sc(market(weak=0.2))["H5"]
    assert not sc(market(area_half=0.1))["H6"]
