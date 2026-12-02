from __future__ import annotations

import numpy as np
import pytest

from mmlab.mftda import multifractal as mf
from mmlab.mftda import processes as pr


def test_scales() -> None:
    assert mf.scales(256).tolist() == [10, 13, 17, 22, 29, 38, 49, 64]
    assert mf.scales(128).tolist() == [10, 12, 14, 16, 19, 23, 27, 32]
    assert mf.scales(44).tolist() == [10, 11]
    with pytest.raises(ValueError, match="one scale"):
        mf.scales(40)
    with pytest.raises(ValueError, match="too short"):
        mf.scales(39)


def test_fluctuations_cut_from_both_ends_and_detrend() -> None:
    rng = np.random.default_rng(3)
    r = rng.standard_normal(10)
    y = np.cumsum(r - r.mean())
    segs = [y[0:4], y[4:8], y[2:6], y[6:10]]  # two from the start, two from the end
    t = np.arange(4.0)
    want = [np.mean((v - np.polyval(np.polyfit(t, v, 1), t)) ** 2) for v in segs]
    np.testing.assert_allclose(mf.fluctuations(r, 4), want, atol=1e-12)
    want2 = [np.mean((v - np.polyval(np.polyfit(t, v, 2), t)) ** 2) for v in segs]
    np.testing.assert_allclose(mf.fluctuations(r, 4, order=2), want2, atol=1e-12)
    with pytest.raises(ValueError, match="exceeds"):
        mf.fluctuations(r, 11)


def test_the_series_is_centred_before_the_profile() -> None:
    r = np.random.default_rng(9).standard_normal(64)
    np.testing.assert_allclose(
        mf.fluctuations(r + 5.0, 16, order=0), mf.fluctuations(r, 16, order=0), atol=1e-9
    )


def test_a_linear_drift_leaves_no_fluctuation_after_quadratic_detrending() -> None:
    r = np.arange(64.0)  # profile is quadratic
    assert np.max(mf.fluctuations(r, 16, order=2)) < 1e-18
    assert np.min(mf.fluctuations(r, 16, order=1)) > 1e-3


def test_fq() -> None:
    f2 = np.array([1.0, 4.0, 16.0])
    assert mf.fq(f2, 2) == pytest.approx(np.sqrt(7.0))
    assert mf.fq(f2, 0) == pytest.approx(np.exp(0.5 * np.mean(np.log(f2))))
    assert mf.fq(f2, 0) == pytest.approx(4.0**0.5)  # geometric mean of 1, 4, 16 is 4
    assert mf.fq(f2, -2) == pytest.approx(np.mean(1.0 / f2) ** -0.5)
    assert mf.fq(f2, 4) == pytest.approx(np.mean(f2**2) ** 0.25)


def test_hurst_of_white_noise_and_of_fgn() -> None:
    rng = np.random.default_rng(11)
    sc = mf.scales(2**14, 16, 12)
    h = mf.hurst(rng.standard_normal(2**14), scale_set=sc)
    assert h[mf.QS.index(2.0)] == pytest.approx(0.5, abs=0.03)
    chol = pr._cholesky("fgn", 2048, 0.75)
    sc = mf.scales(2048, 16, 8)
    h2 = np.mean(
        [mf.hurst(chol @ rng.standard_normal(2048), scale_set=sc)[mf.QS.index(2.0)] for _ in range(8)]
    )
    assert h2 == pytest.approx(0.75, abs=0.04)


def test_hurst_of_the_binomial_cascade() -> None:
    a, levels = 0.75, 14
    ones = np.array([bin(i).count("1") for i in range(2**levels)])
    x = a**ones * (1 - a) ** (levels - ones)
    h = mf.hurst(x, scale_set=mf.scales(len(x), 16, 12))
    for q in (-5.0, -4.0, -3.0):
        exact = 1 / q - np.log(a**q + (1 - a) ** q) / (q * np.log(2))
        assert h[mf.QS.index(q)] == pytest.approx(exact, abs=0.01)
    assert np.all(np.diff(h) < 0)


def test_spectrum_of_a_monofractal_and_of_a_linear_h() -> None:
    q = np.array(mf.QS)
    alpha, f = mf.spectrum(q, np.full(len(q), 0.6))
    np.testing.assert_allclose(alpha, 0.6)
    np.testing.assert_allclose(f, 1.0)
    assert mf.width_and_peak(q, np.full(len(q), 0.6)) == pytest.approx((0.0, 0.6), abs=1e-12)
    h = 0.5 - 0.03 * q  # tau = q h - 1 is quadratic: alpha = 0.5 - 0.06 q exactly, at the edges too
    alpha, f = mf.spectrum(q, h)
    np.testing.assert_allclose(alpha, 0.5 - 0.06 * q, atol=1e-12)
    np.testing.assert_allclose(f, q * alpha - (q * h - 1), atol=1e-12)
    width, peak = mf.width_and_peak(q, h)
    assert width == pytest.approx(0.6)
    assert peak == pytest.approx(0.5)
    with pytest.raises(ValueError, match="contain 0"):
        mf.width_and_peak([1.0, 2.0, 3.0], np.array([0.5, 0.5, 0.5]))
