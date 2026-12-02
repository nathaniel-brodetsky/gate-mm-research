"""Features of a window of returns: simple statistics (the baseline) and the framework's vector.

The framework vector follows eq. (2.1) of the 2025 description: the total and the largest H1
persistence and the persistence entropy of the Vietoris-Rips diagram of the delay embedding
(eq. 1.3) of the returns, then h(q) for q = -5..5, the spectrum width Delta alpha and its peak alpha0
from MF-DFA. Choices the description leaves open (fixed in docs/mftda-plan.md before any run):
embedding dimension 3 and delay 1, raw (not standardised) returns, entropy of the H1 bars, scales
from 10 to n / 4 (8 log-spaced), linear detrending.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from mmlab.mftda import multifractal as mf
from mmlab.topology import persistence as ph

F = NDArray[np.float64]

EMBED_DIM = 3
EMBED_DELAY = 1
BASELINE = (
    "std",
    "skew",
    "excess_kurtosis",
    "max_abs_z",
    "tail_share",
    "acf1",
    "acf2",
    "variance_ratio8",
    "abs_acf1",
    "abs_acf5",
    "abs_acf20",
)
FRAMEWORK = (
    "h1_total",
    "h1_max",
    "h1_entropy",
    *(f"h_q{int(q):+d}" for q in mf.QS),
    "delta_alpha",
    "alpha0",
)
# Long windows (target 1b): the same statistics plus lags matched to the MF-DFA scales (up to n / 4),
# and the multifractal part of the vector only (Rips H1 of 2,000 points takes ~40 s a window).
BASELINE_LONG = (*BASELINE, "abs_acf50", "abs_acf200", "variance_ratio64")
MULTIFRACTAL = FRAMEWORK[3:]


def acf(x: F, lag: int) -> float:
    """Sample autocorrelation at `lag` (mean removed, normalised by the lag-0 sum)."""
    d = np.asarray(x, dtype=np.float64) - float(np.mean(x))
    den = float(np.dot(d, d))
    return float(np.dot(d[:-lag], d[lag:]) / den) if den > 0 else 0.0


def variance_ratio(r: F, k: int) -> float:
    """Variance of non-overlapping k-step sums over k times the one-step variance."""
    r = np.asarray(r, dtype=np.float64)
    m = len(r) // k
    v1 = float(np.var(r))
    return float(np.var(r[: m * k].reshape(m, k).sum(axis=1)) / (k * v1)) if v1 > 0 and m > 1 else 1.0


def baseline(r: F) -> list[float]:
    r = np.asarray(r, dtype=np.float64)
    sd = float(np.std(r))
    z = (r - float(np.mean(r))) / sd
    a = np.abs(r)
    return [
        sd,
        float(np.mean(z**3)),
        float(np.mean(z**4) - 3.0),
        float(np.max(np.abs(z))),
        float(np.mean(np.abs(z) > 2.0)),
        acf(r, 1),
        acf(r, 2),
        variance_ratio(r, 8),
        acf(a, 1),
        acf(a, 5),
        acf(a, 20),
    ]


def framework(r: F) -> list[float]:
    r = np.asarray(r, dtype=np.float64)
    h1 = ph.rips_h1(ph.delay_embedding(r, EMBED_DIM, EMBED_DELAY))
    h = mf.hurst(r)
    width, peak = mf.width_and_peak(mf.QS, h)
    return [ph.total(h1), ph.longest(h1), ph.entropy(h1), *(float(x) for x in h), width, peak]


def baseline_long(r: F) -> list[float]:
    r = np.asarray(r, dtype=np.float64)
    a = np.abs(r)
    return [*baseline(r), acf(a, 50), acf(a, 200), variance_ratio(r, 64)]


def multifractal(r: F) -> list[float]:
    """h(q) for q = -5..5, Delta alpha and alpha0: the framework vector without its topology."""
    h = mf.hurst(np.asarray(r, dtype=np.float64))
    width, peak = mf.width_and_peak(mf.QS, h)
    return [*(float(x) for x in h), width, peak]
