from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.mftda import vortex as vx

SMALL = (3, 3, 3)


def test_grid_and_chain() -> None:
    xy = vx.grid()
    assert xy.shape == (75, 3)
    assert tuple(xy.max(axis=0)) == (4, 2, 4)
    p = vx.reversible_chain()
    assert p.shape == (75, 75)
    assert np.allclose(p.sum(axis=1), 1.0)
    pi = vx.stationary(p)
    assert pi.sum() == pytest.approx(1.0)
    assert np.allclose(pi @ p, pi)
    f = pi[:, None] * p
    assert np.allclose(f, f.T)  # detailed balance
    assert vx.true_ep(p) == pytest.approx(0.0, abs=1e-12)


def test_ring_is_a_circuit_on_the_grid() -> None:
    for shape in (vx.SHAPE, SMALL, (2, 3, 4)):
        rim = vx.ring(shape)
        xy = vx.grid(shape)
        nd, _, ni = shape
        assert len(rim) == len(set(rim)) == 2 * (nd + ni) - 4
        for j, u in enumerate(rim):
            v = rim[(j + 1) % len(rim)]
            assert int(np.abs(xy[u] - xy[v]).sum()) == 1
        assert {int(xy[u][1]) for u in rim} == {shape[1] // 2}
    with pytest.raises(ValueError, match="2 x 2"):
        vx.ring((1, 3, 5))


def test_planted_chain_is_irreversible_and_ordered() -> None:
    p = vx.reversible_chain()
    rim = vx.ring()
    assert np.allclose(vx.planted(p, rim, 0.0), p)
    eps = [vx.true_ep(vx.planted(p, rim, a)) for a in (0.0, 0.5, 1.0, 2.0)]
    assert eps[0] == pytest.approx(0.0, abs=1e-12)
    assert all(x < y for x, y in itertools.pairwise(eps))
    q = vx.planted(p, rim, 1.0)
    assert np.allclose(q.sum(axis=1), 1.0)
    assert q[rim[0], rim[1]] > p[rim[0], rim[1]] * 0.9  # forward edge raised before renormalising
    assert q[rim[1], rim[0]] < p[rim[1], rim[0]]


def test_simulate_follows_the_chain() -> None:
    p = vx.planted(vx.reversible_chain(SMALL), vx.ring(SMALL), 1.0)
    rng = np.random.default_rng(1)
    paths = vx.simulate(p, 4000, 50, rng)
    assert paths.shape == (50, 4001)
    c = np.sum([vx.counts(paths[r], len(p)) for r in range(50)], axis=0)
    freq = c / c.sum(axis=1, keepdims=True)
    assert np.abs(freq - p).max() < 0.03
    assert c.sum() == 50 * 4000


def test_ep_plugin_on_exact_counts_and_never_negative() -> None:
    p = vx.planted(vx.reversible_chain(SMALL), vx.ring(SMALL), 2.0)
    pi = vx.stationary(p)
    c = np.rint(1e9 * pi[:, None] * p).astype(np.int64)
    assert vx.ep_plugin(c) == pytest.approx(vx.true_ep(p), rel=1e-5)
    rng = np.random.default_rng(2)
    for _ in range(20):
        small = rng.integers(0, 3, size=(6, 6)).astype(np.int64)
        small[0, 1] += 1
        assert vx.ep_plugin(small) >= 0.0


def test_plugin_is_biased_on_a_reversible_chain() -> None:
    p = vx.reversible_chain(SMALL)
    rng = np.random.default_rng(3)
    paths = vx.simulate(p, 400, 30, rng)
    ep = [vx.ep_plugin(vx.counts(paths[r], len(p))) for r in range(30)]
    assert float(np.median(ep)) > 0.05  # the truth is 0


def test_z_score_null_and_constants() -> None:
    rng = np.random.default_rng(4)
    m = 12
    z = []
    for _ in range(400):
        n = rng.integers(0, 12, size=(m, m)).astype(np.int64)
        c = np.zeros((m, m), dtype=np.int64)
        iu = np.triu_indices(m, 1)
        total = n[iu] + n.T[iu]
        up = rng.binomial(total, 0.5)
        c[iu] = up
        c.T[iu] = total - up
        z.append(vx.z_score(c))
    assert abs(float(np.mean(z))) < 0.2
    assert 0.8 < float(np.std(z)) < 1.2
    assert vx.z_score(np.zeros((5, 5), dtype=np.int64)) == 0.0
    one = np.zeros((5, 5), dtype=np.int64)
    one[0, 1] = 1
    assert vx.z_score(one) == 0.0  # a pair crossed once has no variance
    assert vx.LADDER == (0.0, 0.5, 1.0, 2.0)
    assert vx.LENGTHS == (3000, 30000)
    assert vx.REPS == (1000, 300)
    assert vx.SHAPE == (5, 3, 5)


def test_calibrate_score_and_main(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cells = vx.calibrate(ladder=(0.0, 2.0), lengths=(300, 1200), reps=(20, 10), shape=SMALL)
    assert [(c["a"], c["n"]) for c in cells] == [(0.0, 300), (0.0, 1200), (2.0, 300), (2.0, 1200)]
    assert cells[0]["true_ep"] == pytest.approx(0.0, abs=1e-12)
    assert cells[2]["true_ep"] > 0.0
    s = vx.score(cells)
    assert set(s["predictions"]) == {"P1", "P2", "P3", "P4", "P5", "P6"}
    assert s["verdict"] in {"usable as it stands", "not usable as it stands"}
    text = vx.report(cells)
    assert "verdict:" in text
    with pytest.raises(KeyError):
        vx.find(cells, 9.0, 300)
    # the same seeds give the same cells
    again = vx.calibrate(ladder=(0.0, 2.0), lengths=(300, 1200), reps=(20, 10), shape=SMALL)
    assert again == cells
    out = tmp_path / "vortex.json"
    orig = vx.calibrate
    monkeypatch.setattr(
        vx, "calibrate", lambda: orig(ladder=(0.0, 2.0), lengths=(300, 1200), reps=(20, 10), shape=SMALL)
    )
    assert vx.main(["calibrate", "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    assert doc["seed"] == vx.SEED
    assert len(doc["cells"]) == 4
    assert "predictions" in doc
    assert "verdict:" in capsys.readouterr().out


def test_lattice_chain_is_sparse_reversible_and_holds_the_rim() -> None:
    p = vx.lattice_chain()
    assert p.shape == (75, 75)
    assert np.allclose(p.sum(axis=1), 1.0)
    off = (p > 0) & ~np.eye(75, dtype=bool)
    assert int(off.sum()) // 2 == 170  # 60 + 50 + 60 edges of the 5 x 3 x 5 grid
    assert np.array_equal(off, off.T)
    assert vx.true_ep(p) == pytest.approx(0.0, abs=1e-12)
    rim = vx.ring()
    for j, u in enumerate(rim):
        assert p[u, rim[(j + 1) % len(rim)]] > 0
    eps = [vx.true_ep(vx.planted(p, rim, a)) for a in vx.LADDER2]
    assert all(np.isfinite(eps))
    assert all(x < y for x, y in itertools.pairwise(eps))
    assert eps[0] == pytest.approx(0.0, abs=1e-12)


def test_true_ep_is_infinite_for_a_one_way_pair() -> None:
    cycle = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    assert vx.true_ep(cycle) == float("inf")
    two = np.array([[0.0, 1.0], [0.5, 0.5]])  # two states: always reversible
    assert vx.true_ep(two) == pytest.approx(0.0, abs=1e-12)


def test_fitted_chain_is_reversible_and_stays_on_unseen_states() -> None:
    c = np.zeros((4, 4), dtype=np.int64)
    c[0, 1], c[1, 0], c[1, 1], c[0, 0], c[0, 1] = 3, 1, 2, 1, 5
    p, start = vx.fitted_chain(c)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert start.sum() == pytest.approx(1.0)
    assert p[2, 2] == 1.0
    assert p[3, 3] == 1.0
    f = start[:, None] * p
    assert np.allclose(f, f.T)  # detailed balance with the row sums
    assert vx.true_ep(p[:2, :2]) == pytest.approx(0.0, abs=1e-12)


def test_null_stats_and_window() -> None:
    p = vx.lattice_chain(SMALL)
    rng = np.random.default_rng(5)
    path = vx.simulate(p, 600, 1, rng)[0]
    c = vx.counts(path, len(p))
    ep0, z0 = vx.null_stats(c, 20, rng)
    assert ep0.shape == z0.shape == (20,)
    assert (ep0 >= 0).all()
    w = vx.window(c, 20, rng)
    assert set(w) == {"ep", "ep_corrected", "z", "p_ep", "p_z", "pairs"}
    assert 1 / 21 <= w["p_z"] <= 1.0
    assert 1 / 21 <= w["p_ep"] <= 1.0
    assert w["pairs"] > 0


def test_bootstrap_p_values_are_spread_on_a_reversible_chain() -> None:
    p = vx.lattice_chain(SMALL)
    rng = np.random.default_rng(6)
    paths = vx.simulate(p, 2000, 60, rng)
    pz = [vx.window(vx.counts(paths[r], len(p)), 39, rng)["p_z"] for r in range(60)]
    assert 0.3 < float(np.mean(pz)) < 0.7
    assert float(np.mean(np.array(pz) <= vx.ALPHA)) < 0.2


def test_sparse_cells_score_and_main(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    kw: dict[str, Any] = {
        "ladder": (0.0, 0.25, 1.0, 2.0),
        "lengths": (200, 3000),
        "reps": (8, 6),
        "shape": SMALL,
        "b": 19,
    }
    cells = vx.calibrate_sparse(**kw)
    assert [(c["a"], c["n"]) for c in cells][:3] == [(0.0, 200), (0.0, 3000), (0.25, 200)]
    assert len(cells) == 8
    assert cells[0]["true_ep"] == pytest.approx(0.0, abs=1e-12)
    assert cells[-1]["true_ep"] > cells[-3]["true_ep"] > 0.0
    assert vx.calibrate_sparse(**kw) == cells
    s = vx.score_sparse(cells)
    assert set(s["predictions"]) == {f"S{i}" for i in range(1, 8)}
    assert s["verdict"] in {"bootstrap null calibrated", "bootstrap null not calibrated"}
    assert set(s["weakest_found"]) == {"200", "3000"}
    assert "verdict:" in vx.report_sparse(cells)
    out = tmp_path / "sparse.json"
    orig = vx.calibrate_sparse
    monkeypatch.setattr(vx, "calibrate_sparse", lambda workers=1: orig(**kw))
    assert vx.main(["sparse", "--out", str(out), "--workers", "1"]) == 0
    doc = json.loads(out.read_text())
    assert doc["seed"] == vx.SEED
    assert len(doc["cells"]) == 8
    assert set(doc["predictions"]) == {f"S{i}" for i in range(1, 8)}
    assert "verdict:" in capsys.readouterr().out


def test_sparse_constants() -> None:
    assert vx.LADDER2 == (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
    assert vx.LENGTHS2 == (1000, 3000, 10000)
    assert vx.REPS2 == (300, 200, 100)
    assert vx.BOOT == 99
    assert vx.HOLD == 2.0
    assert vx.ALPHA == 0.05
