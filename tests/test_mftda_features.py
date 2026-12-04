from __future__ import annotations

import numpy as np
import pytest

from mmlab.mftda import features as ft
from mmlab.mftda import multifractal as mf
from mmlab.topology import persistence as ph


def test_acf_and_variance_ratio() -> None:
    x = np.array([1.0, -1.0] * 50)
    assert ft.acf(x, 1) == pytest.approx(-99 / 100)
    assert ft.acf(x, 2) == pytest.approx(98 / 100)
    assert ft.acf(np.ones(10), 1) == 0.0
    assert ft.variance_ratio(x, 8) == pytest.approx(0.0)
    assert ft.variance_ratio(np.ones(16), 8) == 1.0
    rng = np.random.default_rng(1)
    assert ft.variance_ratio(rng.standard_normal(80_000), 8) == pytest.approx(1.0, abs=0.05)
    trend = np.repeat([1.0, -1.0], 8)  # blocks of 8: sums are +-8, variance 64 / (8 * 1)
    assert ft.variance_ratio(np.tile(trend, 10), 8) == pytest.approx(8.0)


def test_baseline() -> None:
    r = np.array([1.0, -1.0, 2.0, -2.0, 0.0, 0.0, 3.0, -3.0] * 8)
    b = dict(zip(ft.BASELINE, ft.baseline(r), strict=True))
    z = (r - r.mean()) / r.std()
    assert b["std"] == pytest.approx(r.std())
    assert b["skew"] == pytest.approx(0.0)
    assert b["excess_kurtosis"] == pytest.approx(np.mean(z**4) - 3)
    assert b["max_abs_z"] == pytest.approx(3 / r.std())
    assert b["tail_share"] == pytest.approx(np.mean(np.abs(z) > 2))
    n = np.random.default_rng(2).standard_normal(4000)
    zn = (n - n.mean()) / n.std()
    assert ft.baseline(n)[ft.BASELINE.index("tail_share")] == pytest.approx(np.mean(np.abs(zn) > 2))
    assert b["acf1"] == pytest.approx(ft.acf(r, 1))
    assert b["acf2"] == pytest.approx(ft.acf(r, 2))
    assert b["variance_ratio8"] == pytest.approx(ft.variance_ratio(r, 8))
    for lag in (1, 5, 20):
        assert b[f"abs_acf{lag}"] == pytest.approx(ft.acf(np.abs(r), lag))
    assert ft.acf(np.abs(r), 5) != ft.acf(np.abs(r), 1)


def test_framework_vector() -> None:
    r = np.random.default_rng(4).standard_normal(128)
    v = dict(zip(ft.FRAMEWORK, ft.framework(r), strict=True))
    assert len(ft.FRAMEWORK) == 16
    h1 = ph.rips_h1(ph.delay_embedding(r, 3, 1))
    assert v["h1_total"] == pytest.approx(ph.total(h1))
    assert v["h1_max"] == pytest.approx(ph.longest(h1))
    assert v["h1_entropy"] == pytest.approx(ph.entropy(h1))
    h = mf.hurst(r)
    for q, hq in zip(mf.QS, h, strict=True):
        assert v[f"h_q{int(q):+d}"] == pytest.approx(hq)
    width, peak = mf.width_and_peak(mf.QS, h)
    assert v["delta_alpha"] == pytest.approx(width)
    assert v["alpha0"] == pytest.approx(peak)


def test_framework_uses_raw_returns() -> None:
    r = np.random.default_rng(6).standard_normal(128)
    a = dict(zip(ft.FRAMEWORK, ft.framework(r), strict=True))
    b = dict(zip(ft.FRAMEWORK, ft.framework(2.0 * r), strict=True))
    assert b["h1_total"] == pytest.approx(2.0 * a["h1_total"])
    assert b["h1_max"] == pytest.approx(2.0 * a["h1_max"])
    assert b["h1_entropy"] == pytest.approx(a["h1_entropy"])
    assert b["delta_alpha"] == pytest.approx(a["delta_alpha"])


def test_long_baseline_and_multifractal_part() -> None:
    r = np.random.default_rng(12).standard_normal(1024)
    b = dict(zip(ft.BASELINE_LONG, ft.baseline_long(r), strict=True))
    assert ft.baseline_long(r)[: len(ft.BASELINE)] == ft.baseline(r)
    assert b["abs_acf50"] == pytest.approx(ft.acf(np.abs(r), 50))
    assert b["abs_acf200"] == pytest.approx(ft.acf(np.abs(r), 200))
    assert b["variance_ratio64"] == pytest.approx(ft.variance_ratio(r, 64))
    assert len(ft.MULTIFRACTAL) == 13
    assert ft.MULTIFRACTAL[0] == "h_q-5"
    np.testing.assert_allclose(ft.multifractal(r[:256]), ft.framework(r[:256])[3:])


def test_framework_is_unchanged_when_returns_change_sign() -> None:
    r = np.random.default_rng(8).gamma(2.0, 1.0, 256) - 1.5  # skewed, with a drift
    np.testing.assert_allclose(ft.framework(-r), ft.framework(r), rtol=1e-9, atol=1e-12)
    skew = ft.BASELINE.index("skew")
    assert ft.baseline(r)[skew] > 0.5
    assert ft.baseline(-r)[skew] == pytest.approx(-ft.baseline(r)[skew])
