from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.mftda import cascades as ca
from mmlab.mftda import multifractal as mf


def test_measure() -> None:
    rng = np.random.default_rng(1)
    mu = ca.measure(rng, 3, 0.7)
    assert mu.shape == (8,)
    assert np.mean(mu) == pytest.approx(1.0)
    want = {round(8 * 0.7**k * 0.3 ** (3 - k), 12) for k in range(4)}
    assert {round(float(v), 12) for v in mu} <= want
    pairs = mu.reshape(4, 2)
    np.testing.assert_allclose(np.max(pairs, axis=1) / np.min(pairs, axis=1), 0.7 / 0.3)
    np.testing.assert_allclose(ca.measure(rng, 5, 0.5), np.ones(32))
    with pytest.raises(ValueError, match="strictly between"):
        ca.measure(rng, 3, 1.0)


def test_returns() -> None:
    a = ca.returns(np.random.default_rng(4), 1024, 0.7)
    b = ca.returns(np.random.default_rng(4), 1024, 0.7)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (1024,)
    big = ca.returns(np.random.default_rng(5), 2**16, 0.6)
    assert np.var(big) == pytest.approx(1.0, abs=0.05)
    with pytest.raises(ValueError, match="power of two"):
        ca.returns(np.random.default_rng(4), 1000, 0.7)


def test_theory() -> None:
    assert float(ca.GOLDEN / (1 - ca.GOLDEN)) == pytest.approx((1 + np.sqrt(5)) / 2)
    assert ca.measure_width(ca.GOLDEN) == pytest.approx(np.log2((1 + np.sqrt(5)) / 2))
    assert ca.measure_width(0.3) == pytest.approx(ca.measure_width(0.7))
    np.testing.assert_allclose(ca.theory_h(mf.QS, 0.5), 0.5)
    for p in (0.55, ca.GOLDEN, 0.7):
        h = ca.theory_h(mf.QS, p)
        assert h[mf.QS.index(2.0)] == pytest.approx(0.5)
        assert np.all(np.diff(h) < 0)
        assert h[mf.QS.index(0.0)] == pytest.approx(ca.theory_h([1e-6], p)[0], abs=1e-5)
        fine = np.linspace(-200.0, 200.0, 4001)
        tau = fine * ca.theory_h(fine.tolist(), p) - 1.0
        alpha = np.gradient(tau, fine)
        assert float(np.max(alpha) - np.min(alpha)) == pytest.approx(ca.measure_width(p) / 2, rel=0.02)
    t = ca.theory(ca.GOLDEN)
    assert 0 < t["mfdfa_width"] < ca.measure_width(ca.GOLDEN) / 2
    assert t["mfdfa_spread"] > 0
    assert ca.theory(0.5) == pytest.approx({"mfdfa_width": 0.0, "mfdfa_spread": 0.0}, abs=1e-12)


def test_statistics_and_run(tmp_path: Path) -> None:
    s = ca.statistics(ca.returns(np.random.default_rng(2), 1024, 0.7))
    assert set(s) == {*ca.STATS, "mfdfa_h2"}
    res = ca.run(seed=3, per_class=6, lengths=(1024,))
    assert set(res["cells"]) == {f"1024/{k}" for k in (*ca.SHARES, *ca.FGN)}
    assert set(res["shares"]) == {f"1024/{st}" for st in ca.STATS}
    assert res == ca.run(seed=3, per_class=6, lengths=(1024,))
    d = ca.decide(res, (1024,))
    assert set(d) == {*ca.STATS}
    assert set(d["mfdfa_spread"]) == {"A", "B", "C", "minimal_window"}
    out = tmp_path / "p.json"
    assert ca.main(["--per-class", "4", "--lengths", "1024", "--seed", "5", "--out", str(out)]) == 0
    saved = json.loads(out.read_text())
    assert saved["config"]["theory"]["golden"]["mfdfa_width"] == pytest.approx(
        ca.theory(ca.GOLDEN)["mfdfa_width"]
    )


def test_decide_reads_the_rule() -> None:
    def share(detects: float, inside: float, mean: float) -> dict[str, float]:
        return {"detects": detects, "p55_inside": inside, "p70_inside": inside, "golden_mean": mean,
                "golden_theory": 0.2}  # fmt: skip

    cells = {
        f"4096/{k}": {"mfdfa_h2": {"mean": h}} for k, h in (("fgn30", 0.33), ("p50", 0.5), ("fgn70", 0.76))
    }
    res: dict[str, dict[str, Any]] = {
        "cells": cells,
        "shares": {
            **{f"4096/{st}": share(0.9, 0.1, 0.2) for st in ca.STATS},
            "16384/mfdfa_width": share(0.9, 0.1, 0.24),
            "16384/mfdfa_spread": share(0.9, 0.3, 0.3),
        },
    }
    d = ca.decide(res, (4096, 16384))
    assert d["mfdfa_width"] == {"A": True, "B": True, "C": True, "minimal_window": 4096}
    assert d["mfdfa_spread"] == {"A": True, "B": False, "C": False, "minimal_window": 4096}
    res["shares"]["16384/mfdfa_spread"] = share(0.7, 0.1, 0.2)
    res["shares"]["4096/mfdfa_spread"] = share(0.7, 0.1, 0.2)
    assert ca.decide(res, (4096, 16384))["mfdfa_spread"] == {
        "A": False,
        "B": True,
        "C": True,
        "minimal_window": None,
    }
    assert d["D"]["holds"] is False
    assert d["D"]["gaps"]["fgn70"] == pytest.approx(0.06)
