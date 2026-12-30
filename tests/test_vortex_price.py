from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.mftda import vortex_calib5 as v5
from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_depth as vd
from mmlab.mftda import vortex_price as vp
from mmlab.mftda import vortex_shock as sh
from test_vortex_calib5 import grid_counts
from test_vortex_census import write_hours
from test_vortex_shock import steady_hour


def synthetic(p: Any, pi: Any, hours: int, moves: int, seed: int) -> Any:
    rng = np.random.default_rng(seed)
    seq = v5.simulate(p, v5.draw_starts(pi, hours, rng), moves, rng)
    return np.array([vp.split_counts(s, rng.random(moves + 1) < 0.3) for s in seq])


def test_split_counts_puts_each_move_in_the_slot_of_its_arrival() -> None:
    s = np.array([3, 3, 7, 7, 3])
    c = vp.split_counts(s, np.array([True, True, True, False, False]))
    assert c[0, 3, 7] == 1
    assert c[1, 7, 3] == 1
    assert c.sum() == 2


def test_price_changed_sees_the_mid_and_the_spread() -> None:
    dm = np.array([2, 3, 2, 2, 0], dtype=np.int8)
    sp = np.array([0, 0, 0, 2, 2], dtype=np.int8)
    assert vp.price_changed(dm, sp).tolist() == [False, True, False, True, True]


def test_the_projector_splits_a_flow_into_gradient_and_cycles() -> None:
    c = grid_counts()
    n = (c + c.T)[vp.IU].astype(float)
    proj = vp.cyclic_projector(n)
    phi = np.random.default_rng(0).normal(size=vp.NSTATE)
    grad = n * (phi[vp.IU[0]] - phi[vp.IU[1]])
    np.testing.assert_allclose(proj @ grad, 0.0, atol=1e-6 * np.abs(grad).max())
    j = np.zeros((vp.NSTATE, vp.NSTATE))
    for u, v in v5.cycle_edges():
        j[u, v], j[v, u] = 1.0, -1.0
    np.testing.assert_allclose(proj @ j[vp.IU], j[vp.IU], atol=1e-9)
    x = np.random.default_rng(1).normal(size=len(n)) * (n > 0)
    y = proj @ x
    ok = n > 0
    assert ((x - y)[ok] * y[ok] / n[ok]).sum() == pytest.approx(0.0, abs=1e-9)  # orthogonal


def test_analyse_on_a_reversible_and_on_a_turning_chain() -> None:
    p, pi = v5.reversible_chain(grid_counts())
    flips = sh.sign_flips(30, 499, np.random.default_rng(2))
    q = v5.plant(p, 0.6)
    turned = synthetic(q, pi, 30, 4000, 3)
    template = vp.upper(synthetic(q, pi, 30, 4000, 4).sum(axis=(0, 1)))
    a = vp.analyse(synthetic(p, pi, 30, 4000, 5), template, flips)
    b = vp.analyse(turned, template, flips)
    for k in ("all", "price", "quiet", "quiet_cyclic"):
        assert a[k]["p"] > 0.005
        assert b[k]["p"] == pytest.approx(1 / 500)
    assert b["replication"] > 0.7 > a["replication"]
    # the labels are drawn at random, so the price moves carry their share of the flow
    assert b["price_share_flow"] == pytest.approx(b["price_share_moves"], abs=0.05)
    assert abs(b["quiet_gradient_share"]) < 0.3


def test_a_loop_that_closes_through_the_price_is_a_gradient_for_the_quiet_moves() -> None:
    u, v, w = 12, 13, 14
    one = vp.split_counts(np.array([u, v, w] * 400), np.array([True, False, False] * 400))
    noise = synthetic(*v5.reversible_chain(grid_counts()), 30, 4000, 6)
    split = noise + one  # quiet u > v > w, then back to u with a change of price
    r = vp.analyse(split, vp.upper(split.sum(axis=(0, 1))), sh.sign_flips(30, 499, np.random.default_rng(7)))
    assert r["quiet"]["p"] == pytest.approx(1 / 500)
    assert r["quiet_gradient_share"] > 0.4
    assert r["price_share_flow"] > r["price_share_moves"]


def test_ratchet_and_time_reversal() -> None:
    c = np.zeros((1, vp.NSTATE, vp.NSTATE), dtype=np.int64)
    c[0, 12, 14] = 1  # centre to the edge in one jump of two bins
    c[0, 14, 13] = c[0, 13, 12] = 1  # back in two steps
    assert vp.ratchet(c)[0] == pytest.approx(1.0)
    assert vp.ratchet(c.transpose(0, 2, 1))[0] == pytest.approx(-1.0)


def test_run_end_to_end_on_fake_hours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def hour(task: tuple[str, str, str, str]) -> dict[str, Any]:
        r = steady_hour(task)
        rng = np.random.default_rng(1)
        n = vc.SLOTS - 1
        return r | {"dm": rng.integers(1, 4, n).astype(np.int8), "sp": np.zeros(n, dtype=np.int8)}

    write_hours(tmp_path / "h.csv", 60)
    monkeypatch.setattr(vd, "_hour", hour)
    monkeypatch.setattr(vp, "FLIPS", 199)
    cuts = [-0.5, -0.1, 0.1, 0.5]
    kw: dict[str, Any] = {
        "counts": {key: {"pooled": grid_counts().tolist()} for key in vc.MARKETS},
        "edges": {key: {"edges_best": cuts, "edges_deep": cuts} for key in vc.MARKETS},
        "step6": {key: {"A": {"net_flow_census": np.zeros((25, 25)).tolist()}} for key in vc.MARKETS},
    }
    res = vp.run(tmp_path, tmp_path / "h.csv", every=8, offsets=(0, 4), read_before=(2, 6), **kw)
    json.dumps(res)
    assert set(res["score"]) == {f"L{i}" for i in range(1, 7)}
    assert "gradient share" in vp.report(res)
    with pytest.raises(ValueError, match="read before"):
        vp.run(tmp_path, tmp_path / "h.csv", every=8, offsets=(2,), read_before=(2, 6), **kw)
