from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mmlab.mftda import calibration as cb
from mmlab.mftda import cascades as ca


def test_lognormal_returns() -> None:
    a = cb.lognormal_returns(np.random.default_rng(1), 1024, 0.05)
    b = cb.lognormal_returns(np.random.default_rng(1), 1024, 0.05)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (1024,)
    flat = cb.lognormal_returns(np.random.default_rng(2), 2**14, 0.0)
    rng = np.random.default_rng(2)
    for k in range(14):
        rng.standard_normal(2 ** (k + 1))
    np.testing.assert_allclose(flat, rng.standard_normal(2**14))  # nu = 0: the noise alone
    wild = cb.lognormal_returns(np.random.default_rng(3), 2**14, 0.15)
    kurt = float(np.mean(wild**4) / np.mean(wild**2) ** 2)
    assert kurt > 6.0  # a cascade's volatility fattens the tails; noise has 3
    with pytest.raises(ValueError, match="power of two"):
        cb.lognormal_returns(np.random.default_rng(1), 1000, 0.05)
    with pytest.raises(ValueError, match="negative"):
        cb.lognormal_returns(np.random.default_rng(1), 1024, -0.1)


def test_keys_and_tasks() -> None:
    assert cb.key("binomial", 0.6) == "binomial/0.60"
    assert cb.key("binomial", float(ca.GOLDEN)) == cb.GOLDEN_KEY
    assert cb.key("lognormal", 0.1) == "lognormal/0.10"
    assert len(cb.SHARES) == 31
    assert cb.SHARES[0] == 0.5
    assert cb.SHARES[-1] == 0.8
    assert cb.NUS[-1] == 0.15
    todo = cb.tasks((0.5, 0.6), (0.0,), 1024, 25, 9, size=10)
    assert len(todo) == 4 * 3
    assert [t[3] for t in todo[:3]] == [10, 10, 5]
    assert [t[5] for t in todo[:3]] == [0, 1, 2]
    assert {t[0] for t in todo} == {"binomial", "lognormal"}


def test_run_does_not_depend_on_workers() -> None:
    one = cb.run((0.5, 0.7), (0.0, 0.1), 1024, 6, 4, workers=1)
    two = cb.run((0.5, 0.7), (0.0, 0.1), 1024, 6, 4, workers=2)
    assert set(one) == {"binomial/0.50", "binomial/0.70", cb.GOLDEN_KEY, "lognormal/0.00", "lognormal/0.10"}
    for k, cell in one.items():
        assert cell["gauss"].shape == (6,)
        np.testing.assert_array_equal(cell["gauss"], two[k]["gauss"])
        np.testing.assert_array_equal(cell["raw"], two[k]["raw"])
    assert not np.array_equal(one["binomial/0.50"]["raw"], one["lognormal/0.00"]["raw"])


def test_curve_and_invert() -> None:
    samples = {
        "binomial/0.50": {"gauss": np.array([0.10, 0.12])},
        "binomial/0.60": {"gauss": np.array([0.08, 0.10])},  # a dip: the running maximum flattens it
        "binomial/0.70": {"gauss": np.array([0.30, 0.32])},
    }
    grid = (0.5, 0.6, 0.7)
    med = cb.curve(samples, "binomial", grid)
    np.testing.assert_allclose(med, [0.11, 0.11, 0.31])
    np.testing.assert_allclose(cb.invert(0.21, grid, med), [0.65])
    np.testing.assert_allclose(cb.invert(np.array([0.0, 0.11, 0.31, 9.0]), grid, med), [0.5, 0.5, 0.7, 0.7])
    line = np.array([0.1, 0.2, 0.3])
    np.testing.assert_allclose(cb.invert(np.array([0.15, 0.2, 0.275]), grid, line), [0.55, 0.6, 0.675])


def fake_samples() -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(0)
    out = {}
    for p in cb.SHARES:
        out[f"binomial/{p:.2f}"] = {"gauss": p + 0.02 * rng.standard_normal(400), "raw": np.zeros(400)}
    out[cb.GOLDEN_KEY] = {"gauss": ca.GOLDEN + 0.02 * rng.standard_normal(400), "raw": np.zeros(400)}
    for v in cb.NUS:
        out[f"lognormal/{v:.2f}"] = {
            "gauss": 0.5 + 2.0 * v + 0.02 * rng.standard_normal(400),
            "raw": np.zeros(400),
        }
    return out


def test_resolution_twin_and_decide() -> None:
    samples = fake_samples()
    res = cb.resolution(samples, cb.SHARES, 3, draws=300)
    assert set(res) == set(cb.PROBES)
    assert set(res["golden"]) == {str(m) for m in cb.SET_SIZES}
    g12, g200 = res["golden"]["12"], res["golden"]["200"]
    assert g12["lo"] < ca.GOLDEN < g12["hi"]
    assert g200["hi"] - g200["lo"] < g12["hi"] - g12["lo"]
    assert res == cb.resolution(samples, cb.SHARES, 3, draws=300)
    d = cb.decide(res)
    assert d["smallest"] == 12  # a width equal to the share plus noise of 0.02 resolves at once
    t = cb.twin(samples, cb.NUS)
    assert t["nu2"] == pytest.approx((ca.GOLDEN - 0.5) / 2.0, abs=0.005)
    assert t["nearest_cell"] == "lognormal/0.06"
    blurred = {
        k: {m: {"lo": 0.5, "median": 0.62, "hi": 0.8} for m in map(str, cb.SET_SIZES)} for k in cb.PROBES
    }
    assert cb.decide(blurred) == {"usable_set_sizes": [], "smallest": None}


def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cb, "SHARES", (0.5, 0.55, 0.6, 0.65, 0.7))
    monkeypatch.setattr(cb, "NUS", (0.0, 0.1))
    out = tmp_path / "c.json"
    assert cb.main(["--window", "1024", "--per-cell", "6", "--seed", "2", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert len(res["table"]) == 5 + 1 + 2
    assert len(res["curve"]["binomial"]) == 5
    assert set(res["decision"]) == {"usable_set_sizes", "smallest"}
    assert res["twin"]["nearest_cell"].startswith("lognormal/")
