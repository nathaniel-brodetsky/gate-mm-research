"""Multifractal detrended fluctuation analysis (MF-DFA, Kantelhardt et al., Physica A 316, 2002).

- `fluctuations`: the profile of the centred series is cut into segments of length s from both ends
  (2 floor(n / s) segments); in each a polynomial trend of the given order is removed and the mean
  squared residual F2(s, v) is kept.
- `hurst`: the generalised Hurst exponents h(q), slopes of log F_q(s) on log s, with
  F_q(s) = (mean_v F2(s, v)^(q/2))^(1/q) and, for q = 0, exp(mean_v log F2(s, v) / 2).
- `spectrum`: tau(q) = q h(q) - 1, alpha = d tau / d q (second-order differences on the q grid),
  f(alpha) = q alpha - tau. Width: max alpha - min alpha; alpha0: alpha at q = 0, the top of f.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]

QS: tuple[float, ...] = tuple(float(q) for q in range(-5, 6))
MIN_SCALE = 10
N_SCALES = 8
ORDER = 1


def scales(n: int, smallest: int = MIN_SCALE, count: int = N_SCALES) -> NDArray[np.int64]:
    """Up to `count` distinct, log-spaced integer scales from `smallest` to n // 4."""
    largest = n // 4
    if largest < smallest:
        raise ValueError(f"series of {n} values is too short for scales from {smallest}")
    s = np.unique(np.round(np.geomspace(smallest, largest, count)).astype(np.int64))
    if len(s) < 2:
        raise ValueError(f"series of {n} values gives one scale: a slope needs two")
    return s


def _residual_projector(s: int, order: int) -> F:
    """I - X (X'X)^-1 X' for the polynomial design on 0..s-1: removes the least-squares trend."""
    t = np.arange(s, dtype=np.float64) / s
    x = np.vander(t, order + 1)
    q, _ = np.linalg.qr(x)
    return np.eye(s) - q @ q.T


def fluctuations(r: F, s: int, order: int = ORDER) -> F:
    """F2(s, v) for the 2 floor(n / s) segments of the profile, cut from the start and from the end."""
    y = np.cumsum(np.asarray(r, dtype=np.float64) - float(np.mean(r)))
    n = len(y)
    k = n // s
    if k == 0:
        raise ValueError(f"scale {s} exceeds the series length {n}")
    seg = np.concatenate([y[: k * s].reshape(k, s), y[n - k * s :].reshape(k, s)])
    res = seg @ _residual_projector(s, order)
    return np.asarray(np.mean(res * res, axis=1), dtype=np.float64)


def fq(f2: F, q: float) -> float:
    """Generalised fluctuation F_q of the segment variances f2."""
    f2 = np.asarray(f2, dtype=np.float64)
    if q == 0:
        return float(np.exp(0.5 * np.mean(np.log(f2))))
    return float(np.mean(f2 ** (q / 2.0)) ** (1.0 / q))


def hurst(
    r: F, qs: Sequence[float] = QS, scale_set: NDArray[np.int64] | None = None, order: int = ORDER
) -> F:
    """h(q) for each q: least-squares slope of log F_q(s) on log s."""
    s_all = scales(len(r)) if scale_set is None else np.asarray(scale_set, dtype=np.int64)
    f2s = [fluctuations(r, int(s), order) for s in s_all]
    log_s = np.log(s_all.astype(np.float64))
    out = np.empty(len(qs))
    for i, q in enumerate(qs):
        log_f = np.log([fq(f2, q) for f2 in f2s])
        out[i] = np.polyfit(log_s, log_f, 1)[0]
    return out


def spectrum(qs: Sequence[float] | F, h: F) -> tuple[F, F]:
    """Singularity spectrum (alpha, f(alpha)) from h(q) by the Legendre transform."""
    q = np.asarray(qs, dtype=np.float64)
    tau = q * np.asarray(h, dtype=np.float64) - 1.0
    alpha = np.gradient(tau, q, edge_order=2)
    return alpha, q * alpha - tau


def width_and_peak(qs: Sequence[float] | F, h: F) -> tuple[float, float]:
    """Delta alpha = max alpha - min alpha, and alpha0 = alpha at q = 0 (where f = 1)."""
    q = np.asarray(qs, dtype=np.float64)
    zero = np.flatnonzero(q == 0)
    if len(zero) != 1:
        raise ValueError("the q grid must contain 0 once")
    alpha, _ = spectrum(q, h)
    return float(np.max(alpha) - np.min(alpha)), float(alpha[zero[0]])
