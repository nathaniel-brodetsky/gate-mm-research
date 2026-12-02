"""Return processes with unit unconditional variance, one window at a time.

Each class differs from iid Gaussian returns by one mechanism, at a strength set in `STRENGTHS`:

- gauss: iid N(0, 1) (the reference);
- student: iid Student t with `nu` degrees of freedom, scaled to unit variance (heavy tails only);
- garch: GARCH(1, 1), persistence alpha + beta = 0.97, strength alpha (volatility clustering);
- jumps: a Gaussian diffusion plus Poisson jumps (intensity 0.02 per step) carrying a share of the
  variance (jumps only);
- mrw: the multifractal random walk (Bacry, Delour, Muzy 2001): eps_t exp(omega_t), omega Gaussian
  with Cov(omega_t, omega_t+k) = lambda^2 ln(T / (|k| + 1)) for |k| < T (T = 512), strength lambda^2
  (log-correlated volatility: genuine multifractality);
- regime: two volatility states in a Markov chain (mean spell 64 steps, half the time in each), the
  high state's volatility a multiple of the low one's (regime switching);
- fgn: fractional Gaussian noise with Hurst exponent H (linear long memory, monofractal).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]

KINDS = ("gauss", "student", "garch", "jumps", "mrw", "regime", "fgn")
GARCH_PERSISTENCE = 0.97
GARCH_BURN = 500
JUMP_INTENSITY = 0.02
MRW_SCALE = 512
REGIME_SPELL = 64.0
# Set on the baselines alone (`mmlab.mftda.lab --calibrate`, seed 999) before any MF-TDA feature was
# computed on these classes: each class against gauss reaches a baseline AUC near 0.80 at 256 steps.
STRENGTHS: dict[str, float] = {
    "gauss": 0.0,
    "student": 15.0,
    "garch": 0.06,
    "jumps": 0.1,
    "mrw": 0.01,
    "regime": 1.4,
    "fgn": 0.55,
}


def fgn_autocovariance(n: int, hurst: float) -> F:
    """gamma(k) = (|k + 1|^2H - 2 |k|^2H + |k - 1|^2H) / 2 for k = 0..n-1."""
    k = np.arange(n, dtype=np.float64)
    two_h = 2.0 * hurst
    return np.asarray(
        0.5 * (np.abs(k + 1) ** two_h - 2 * k**two_h + np.abs(k - 1) ** two_h), dtype=np.float64
    )


@lru_cache(maxsize=32)
def _cholesky(kind: str, n: int, strength: float) -> F:
    if kind == "fgn":
        g = fgn_autocovariance(n, strength)
    elif kind == "mrw":
        k = np.arange(n, dtype=np.float64)
        g = np.where(k < MRW_SCALE, strength * np.log(MRW_SCALE / (k + 1.0)), 0.0)
    else:
        raise ValueError(kind)
    idx = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    return np.asarray(np.linalg.cholesky(g[idx] + 1e-12 * np.eye(n)), dtype=np.float64)


def window(rng: np.random.Generator, kind: str, n: int, strength: float | None = None) -> F:
    """n consecutive returns of the process, with unit unconditional variance."""
    if kind not in KINDS:
        raise ValueError(f"unknown process: {kind!r}")
    s = STRENGTHS[kind] if strength is None else float(strength)
    if kind == "gauss":
        return rng.standard_normal(n)
    if kind == "student":
        return np.asarray(rng.standard_t(s, n) * np.sqrt((s - 2.0) / s), dtype=np.float64)
    if kind == "garch":
        alpha, beta = s, GARCH_PERSISTENCE - s
        omega = 1.0 - GARCH_PERSISTENCE
        z = rng.standard_normal(GARCH_BURN + n)
        r = np.empty(GARCH_BURN + n)
        var = 1.0
        for t in range(GARCH_BURN + n):
            r[t] = np.sqrt(var) * z[t]
            var = omega + alpha * r[t] * r[t] + beta * var
        return r[GARCH_BURN:]
    if kind == "jumps":
        diffusion = np.sqrt(1.0 - s) * rng.standard_normal(n)
        jumps = rng.random(n) < JUMP_INTENSITY
        return np.asarray(
            diffusion + jumps * rng.normal(0.0, np.sqrt(s / JUMP_INTENSITY), n), dtype=np.float64
        )
    if kind == "mrw":
        var_omega = s * np.log(MRW_SCALE)
        omega = _cholesky("mrw", n, s) @ rng.standard_normal(n) - var_omega
        return np.asarray(rng.standard_normal(n) * np.exp(omega), dtype=np.float64)
    if kind == "regime":
        low = np.sqrt(2.0 / (1.0 + s * s))
        flips = rng.random(n) < 1.0 / REGIME_SPELL
        state = (int(rng.random() < 0.5) + np.cumsum(flips)) % 2
        return np.asarray(rng.standard_normal(n) * low * np.where(state == 1, s, 1.0), dtype=np.float64)
    if kind == "fgn":
        return np.asarray(_cholesky("fgn", n, s) @ rng.standard_normal(n), dtype=np.float64)
    raise AssertionError(kind)
