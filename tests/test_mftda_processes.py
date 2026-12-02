from __future__ import annotations

import numpy as np
import pytest

from mmlab.mftda import features as ft
from mmlab.mftda import processes as pr


def sample(kind: str, strength: float | None = None, windows: int = 200, n: int = 256) -> np.ndarray:
    return np.vstack([pr.window(np.random.default_rng([7, i]), kind, n, strength) for i in range(windows)])


def test_strengths_cover_every_process() -> None:
    assert set(pr.STRENGTHS) == set(pr.KINDS)
    with pytest.raises(ValueError, match="unknown process"):
        pr.window(np.random.default_rng(0), "levy", 10)


@pytest.mark.parametrize("kind", pr.KINDS)
def test_unit_variance(kind: str) -> None:
    x = sample(kind, windows=300)
    assert x.shape == (300, 256)
    assert np.mean(x * x) == pytest.approx(1.0, abs=0.04)
    assert abs(float(np.mean(x))) < 0.02


@pytest.mark.parametrize(
    ("kind", "strength"),
    [("student", 5.0), ("garch", 0.15), ("jumps", 0.5), ("mrw", 0.05), ("regime", 2.5), ("fgn", 0.7)],
)
def test_unit_variance_at_other_strengths(kind: str, strength: float) -> None:
    x = sample(kind, strength, windows=400)
    assert np.mean(x * x) == pytest.approx(1.0, abs=0.08)


def test_fgn_autocovariance() -> None:
    g = pr.fgn_autocovariance(4, 0.75)
    assert g[0] == pytest.approx(1.0)
    assert g[1] == pytest.approx(2**0.5 - 1)
    np.testing.assert_allclose(pr.fgn_autocovariance(5, 0.5), [1, 0, 0, 0, 0], atol=1e-15)


def test_mechanisms() -> None:
    def mean_stat(x: np.ndarray, f) -> float:  # type: ignore[no-untyped-def]
        return float(np.mean([f(w) for w in x]))

    abs_acf1 = lambda w: ft.acf(np.abs(w), 1)  # noqa: E731
    kurt = lambda w: float(np.mean(((w - w.mean()) / w.std()) ** 4) - 3)  # noqa: E731
    assert mean_stat(sample("gauss"), abs_acf1) == pytest.approx(0.0, abs=0.01)
    assert mean_stat(sample("garch", 0.15), abs_acf1) > 0.1  # clustering
    assert mean_stat(sample("regime", 2.5), abs_acf1) > 0.1
    assert mean_stat(sample("mrw", 0.05), abs_acf1) > 0.05
    assert mean_stat(sample("student", 5.0), abs_acf1) == pytest.approx(0.0, abs=0.01)  # tails only
    assert mean_stat(sample("student", 5.0), kurt) > 2
    assert mean_stat(sample("jumps", 0.5), kurt) > 5
    assert mean_stat(sample("gauss"), kurt) == pytest.approx(0.0, abs=0.1)
    f = sample("fgn", 0.75)  # the mean is known (0): no bias from removing it window by window
    assert float(np.mean(f[:, :-1] * f[:, 1:]) / np.mean(f * f)) == pytest.approx(2**0.5 - 1, abs=0.02)
    assert mean_stat(sample("gauss"), lambda w: ft.acf(w, 1)) == pytest.approx(0.0, abs=0.01)


def test_jump_share_and_intensity() -> None:
    x = sample("jumps", 0.5, windows=400)
    big = np.abs(x) > 4.0  # diffusion sd ~0.71: almost never beyond 4; jumps sd 5
    assert float(np.mean(big)) == pytest.approx(pr.JUMP_INTENSITY * 0.42, rel=0.2)


def test_regime_levels() -> None:
    s = 1.4
    low = np.sqrt(2.0 / (1.0 + s * s))
    assert (low**2 + (low * s) ** 2) / 2 == pytest.approx(1.0)
    x = sample("regime", 3.0, windows=400)
    v = np.var(x, axis=1)
    assert np.quantile(v, 0.95) / np.quantile(v, 0.05) > 3  # windows differ by state
    flat = sample("regime", 1.0, windows=200)
    assert np.mean(flat * flat) == pytest.approx(1.0, abs=0.04)


def test_mrw_without_intermittency_is_gaussian_noise() -> None:
    a = pr.window(np.random.default_rng(5), "mrw", 64, 1e-12)
    assert np.all(np.isfinite(a))
    kurt = float(np.mean([np.mean(w**4) for w in sample("mrw", 1e-9)]))
    assert kurt == pytest.approx(3.0, abs=0.1)
