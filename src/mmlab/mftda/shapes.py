"""The shape lab: is there a task on which topology beats strong statistics? (docs/shape-plan.md)

Every earlier test asked about volatility, tails, memory or direction, where loops in a cloud of returns
only restate scale. Topology has a reason to win only where the data have a shape. Three tasks, each a
binary choice between two kinds of window that have the same variance (every window is standardised):

- periodic: a periodic signal of random non-sinusoidal shape whose period drifts by up to 30% across
  the window, plus Gaussian noise, against Gaussian noise alone;
- shape: a sawtooth, a pulse train or a square wave (drifting period) plus noise, against an IAAFT
  surrogate of such a window, which keeps its power spectrum and its values but not its shape;
- chaos: the logistic map, the Henon map or the Lorenz flow, plus observation noise, against an IAAFT
  surrogate of such a window.

Each at window lengths 128 and 256 and noise of 0.5, 1 and 2 times the signal's standard deviation:
18 cells, 500 windows per class to fit and 500 more to test.

Features. Strong statistics (21): 10 moments and autocorrelations (features.BASELINE without the
standard deviation, which standardising fixes), 4 of the periodogram (largest share, its frequency,
spectral entropy, flatness), time-reversal asymmetry at lags 1, 2, 4 and 8, skewness and kurtosis of the
increments, and the log error of a 5-nearest-neighbour forecast (embedding 3), the standard test for
determinism. Topology (16): for delays 1, 2, 4 and 8 of a 3-dimensional delay embedding, the total H0
persistence (minimum spanning tree), and the total, longest and entropy of the H1 bars of the Rips
filtration. Reported: the 16 framework features of the 2025 description.

Models: ridge logistic regression; each model's penalty is chosen by 5-fold cross-validation on its
training windows only. Rule, written before the run: topology helps in a cell if the statistics plus
topology lower the test log loss of the statistics by at least 0.02 nats with the lower end of the
1 - 0.05/18 interval (resampling test windows within classes) above 0.

Usage:
    python -m mmlab.mftda.shapes --workers 12 --out results/mftda/shapes.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import signal, stats
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

from mmlab.mftda import features as ft
from mmlab.mftda import lab
from mmlab.topology import persistence as ph
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
Ints = NDArray[np.int64]

TASKS = ("periodic", "shape", "chaos")
LENGTHS = (128, 256)
NOISES = (0.5, 1.0, 2.0)
PER_CLASS = 500
DELAYS = (1, 2, 4, 8)
DIM = 3
PERIOD = (8.0, 32.0)
DRIFT = 0.3
IAAFT_ITERS = 100
L2_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
FOLDS = 5
MIN_GAIN = 0.02
CELLS = len(TASKS) * len(LENGTHS) * len(NOISES)
LEVEL = 1.0 - 0.05 / CELLS
BOOTS = 2000
SEED = 20261216
SEED_CONFIRM = 20261217
TASK_IDS = {"periodic": 0, "shape": 1, "chaos": 2, "novel": 3, "sharp": 4, "smoothed": 5}
# The confirmation (docs/shape-plan.md, registered before its run): the nine cells where the framework
# helped, on new seeds, and four cells of systems the lab never saw.
REPLICATE = (
    ("shape", 128, 0.5),
    ("shape", 128, 1.0),
    ("shape", 256, 0.5),
    ("shape", 256, 1.0),
    ("chaos", 128, 0.5),
    ("chaos", 128, 1.0),
    ("chaos", 256, 0.5),
    ("chaos", 256, 1.0),
    ("chaos", 256, 2.0),
)
TOPOLOGY_NICHE = ("shape 128 0.5", "shape 256 0.5", "shape 256 1", "chaos 128 0.5", "chaos 256 0.5")
NOVEL = (("novel", 128, 0.5), ("novel", 128, 1.0), ("novel", 256, 0.5), ("novel", 256, 1.0))
LEVEL_CONFIRM = 1.0 - 0.05 / (len(REPLICATE) + len(TOPOLOGY_NICHE) + 2 * len(NOVEL))  # 22 tests
# The mechanism test (docs/shape-plan.md, registered before its run): the same signals with their
# singularities intact ("sharp") or smoothed away below two samples ("smoothed").
SEED_MECHANISM = 20261218
SMOOTH_SIGMA = 1.5  # samples; the cycles are 8-32 samples long
MECHANISM_CELLS = tuple((t, n, z) for t in ("sharp", "smoothed") for n in LENGTHS for z in (0.5, 1.0))
LEVEL_MECHANISM = 1.0 - 0.05 / 20  # 8 cells x (framework, topology) + 4 contrasts
INFORMATIVE_AUC = 0.6
STATS = (
    *(c for c in ft.BASELINE if c != "std"),
    "fisher_g",
    "peak_frequency",
    "spectral_entropy",
    "spectral_flatness",
    *(f"time_asymmetry_{k}" for k in (1, 2, 4, 8)),
    "increment_skew",
    "increment_kurtosis",
    "nn_log_error",
)
TOPOLOGY = tuple(f"{s}_d{d}" for d in DELAYS for s in ("h0_total", "h1_total", "h1_max", "h1_entropy"))
MODELS = ("stats", "topology", "both", "framework", "stats+framework")


# ---------------------------------------------------------------- signals


def _phase(n: int, rng: np.random.Generator) -> F:
    """Phase of an oscillation whose period starts near P and drifts linearly by up to DRIFT."""
    period = rng.uniform(*PERIOD)
    drift = rng.uniform(0, DRIFT) * rng.choice([-1.0, 1.0])
    freq = (1.0 + drift * (np.arange(n) / n - 0.5)) / period
    return np.asarray(2 * np.pi * np.cumsum(freq) + rng.uniform(0, 2 * np.pi), dtype=np.float64)


def _unit(x: F) -> F:
    s = float(np.std(x))
    return np.asarray((x - np.mean(x)) / (s if s > 0 else 1.0), dtype=np.float64)


def periodic(n: int, rng: np.random.Generator) -> F:
    """A random shape: three harmonics with random amplitudes and phases."""
    phi = _phase(n, rng)
    a = np.r_[1.0, rng.uniform(0, 0.8, 2)]
    th = rng.uniform(0, 2 * np.pi, 3)
    return _unit(sum(a[k] * np.sin((k + 1) * phi + th[k]) for k in range(3)))


def waveform(n: int, rng: np.random.Generator) -> F:
    """A sawtooth, a narrow pulse train or a square wave: shapes whose harmonics are phase-locked."""
    phi = _phase(n, rng)
    w = np.mod(phi, 2 * np.pi)
    kind = int(rng.integers(0, 3))
    if kind == 0:
        x = w / np.pi - 1.0
    elif kind == 1:
        x = np.exp(-((w - np.pi) ** 2) / (2 * 0.3**2))
    else:
        x = np.sign(np.sin(phi))
    return _unit(np.asarray(x, dtype=np.float64))


def chaotic(n: int, rng: np.random.Generator) -> F:
    """The logistic map (r = 4), the Henon map (1.4, 0.3) or the Lorenz flow (x, every 0.05)."""
    kind = int(rng.integers(0, 3))
    x = np.empty(n)
    if kind == 0:
        v = rng.uniform(0.1, 0.9)
        for _ in range(100):
            v = 4 * v * (1 - v)
        for i in range(n):
            v = 4 * v * (1 - v)
            x[i] = v
    elif kind == 1:
        u, v = rng.uniform(-0.1, 0.1, 2)
        for _ in range(100):
            u, v = 1 - 1.4 * u * u + v, 0.3 * u
        for i in range(n):
            u, v = 1 - 1.4 * u * u + v, 0.3 * u
            x[i] = u
    else:
        s = np.array([1.0, 1.0, 1.0]) + rng.normal(0, 1, 3)

        def f(p: F) -> F:
            return np.array([10 * (p[1] - p[0]), p[0] * (28 - p[2]) - p[1], p[0] * p[1] - 8 / 3 * p[2]])

        dt = 0.01
        for i in range(1000 + 5 * n):
            k1 = f(s)
            k2 = f(s + dt / 2 * k1)
            k3 = f(s + dt / 2 * k2)
            k4 = f(s + dt * k3)
            s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            j = i - 1000
            if j >= 0 and j % 5 == 4:
                x[j // 5] = s[0]
    return _unit(x)


def iaaft(x: F, rng: np.random.Generator, iters: int = IAAFT_ITERS) -> F:
    """Iterated amplitude-adjusted Fourier surrogate: the spectrum and the values of x, its shape lost."""
    sorted_x = np.sort(x)
    amp = np.abs(np.fft.rfft(x))
    y = rng.permutation(x)
    for _ in range(iters):
        spec = np.fft.rfft(y)
        y = np.fft.irfft(amp * np.exp(1j * np.angle(spec)), n=len(x))
        y = sorted_x[np.argsort(np.argsort(y))]
    return np.asarray(y, dtype=np.float64)


def _van_der_pol(
    n: int, rng: np.random.Generator, samples_per_cycle: float, mu_range: tuple[float, float] = (1.0, 5.0)
) -> F:
    mu = rng.uniform(*mu_range)

    def f(_t: float, p: F) -> list[float]:
        return [p[1], mu * (1 - p[0] ** 2) * p[1] - p[0]]

    longest = 12.0 if mu_range[1] <= 5.0 else 25.0  # the period is about 11.6 at mu 5, 19 at mu 10
    t_end = 72.0 + n * longest / PERIOD[0] + (0.0 if longest == 12.0 else 2 * longest)
    sol = solve_ivp(f, (0.0, t_end), rng.uniform(-2, 2, 2), method="LSODA", dense_output=True, rtol=1e-7)
    grid = np.arange(50.0, t_end, 0.01)
    x = sol.sol(grid)[0]
    up = grid[1:][(x[:-1] < 0) & (x[1:] >= 0)]
    period = float(np.mean(np.diff(up)))
    t = 50.0 + rng.uniform(0, period) + period / samples_per_cycle * np.arange(n)
    return np.asarray(sol.sol(t)[0], dtype=np.float64)


def _rossler(n: int, rng: np.random.Generator, samples_per_cycle: float) -> F:
    def f(_t: float, p: F) -> list[float]:
        return [-p[1] - p[2], p[0] + 0.2 * p[1], 0.2 + p[2] * (p[0] - 5.7)]

    dt = 5.9 / samples_per_cycle  # the mean return time of the Rossler attractor is about 5.9
    t = 100.0 + dt * np.arange(n)
    y0 = np.array([1.0, 1.0, 0.0]) + rng.normal(0, 0.5, 3)
    sol = solve_ivp(f, (0.0, float(t[-1]) + 1.0), y0, method="LSODA", t_eval=t, rtol=1e-7)
    return np.asarray(sol.y[0], dtype=np.float64)


def _mackey_glass(n: int, rng: np.random.Generator, samples_per_cycle: float) -> F:
    dt, tau = 0.1, 17.0
    lag = round(tau / dt)
    step = max(1, round(50.0 / samples_per_cycle / dt))  # its pseudo-period is about 50
    burn = round(500.0 / dt)
    x = np.empty(lag + 1 + burn + n * step)
    x[: lag + 1] = 1.2 + rng.normal(0, 0.05, lag + 1)
    for i in range(lag + 1, len(x)):
        xl = x[i - 1 - lag]
        x[i] = x[i - 1] + dt * (0.2 * xl / (1 + xl**10) - 0.1 * x[i - 1])
    return np.asarray(x[lag + 1 + burn :: step][:n], dtype=np.float64)


def novel(n: int, rng: np.random.Generator) -> F:
    """Systems the lab never saw: the van der Pol relaxation oscillator (mu 1-5), the Rossler attractor
    and the Mackey-Glass delay equation (tau 17), each sampled at 8-32 points per cycle."""
    per_cycle = rng.uniform(*PERIOD)
    kind = int(rng.integers(0, 3))
    gen = (_van_der_pol, _rossler, _mackey_glass)[kind]
    return _unit(gen(n, rng, per_cycle))


def singular(n: int, rng: np.random.Generator) -> F:
    """Signals with sharp features: a sawtooth, a pulse train or a square wave (as `waveform`), or the van
    der Pol oscillator deep in relaxation (mu 5-10), whose jumps are near discontinuities."""
    if rng.integers(0, 4) < 3:
        return waveform(n, rng)
    return _unit(_van_der_pol(n, rng, rng.uniform(*PERIOD), (5.0, 10.0)))


def smoothed(n: int, rng: np.random.Generator) -> F:
    """The same signals with every feature narrower than about two samples smoothed away."""
    return _unit(
        np.asarray(gaussian_filter1d(singular(n, rng), SMOOTH_SIGMA, mode="nearest"), dtype=np.float64)
    )


GENERATORS = {
    "periodic": periodic,
    "shape": waveform,
    "chaos": chaotic,
    "novel": novel,
    "sharp": singular,
    "smoothed": smoothed,
}


def window(task: str, n: int, noise: float, cls: int, rng: np.random.Generator) -> F:
    """Class 1: the structure plus noise; class 0: noise (periodic) or a surrogate of such a window."""
    if task == "periodic" and cls == 0:
        return _unit(rng.standard_normal(n))
    x = _unit(GENERATORS[task](n, rng) + noise * rng.standard_normal(n))
    return x if cls == 1 else _unit(iaaft(x, rng))


# ---------------------------------------------------------------- features


def spectral(x: F) -> list[float]:
    f, p = signal.periodogram(x, detrend="constant")
    f, p = f[1:], p[1:]
    share = p / p.sum()
    return [
        float(share.max()),
        float(f[np.argmax(p)]),
        float(-np.sum(share * np.log(np.maximum(share, 1e-300))) / np.log(len(share))),
        float(np.exp(np.mean(np.log(np.maximum(p, 1e-300)))) / np.mean(p)),
    ]


def time_asymmetry(x: F, k: int) -> float:
    d = x[k:] - x[:-k]
    m2 = float(np.mean(d**2))
    return float(np.mean(d**3) / m2**1.5) if m2 > 0 else 0.0


def nn_log_error(x: F, dim: int = DIM, k: int = 5) -> float:
    """Log of the mean squared error of a k-nearest-neighbour forecast of the second half from the
    first, over the variance: well below 0 for a deterministic map, near 0 for noise."""
    n = len(x)
    rows = np.column_stack([x[i : n - dim + i] for i in range(dim)])
    target = x[dim:]
    half = len(rows) // 2
    d = ((rows[half:, None, :] - rows[None, :half, :]) ** 2).sum(-1)
    pred = target[:half][np.argsort(d, axis=1)[:, :k]].mean(axis=1)
    q = target[half:]
    v = float(np.var(q))
    return float(np.log(max(float(np.mean((q - pred) ** 2)), 1e-12) / v)) if v > 0 else 0.0


def strong_stats(x: F) -> list[float]:
    base = ft.baseline(x)[1:]  # without the standard deviation
    inc = np.diff(x)
    return [
        *base,
        *spectral(x),
        *(time_asymmetry(x, k) for k in (1, 2, 4, 8)),
        float(stats.skew(inc)),
        float(stats.kurtosis(inc)),
        nn_log_error(x),
    ]


def h0_total(points: F) -> float:
    """Total H0 persistence of the Rips filtration: the length of the minimum spanning tree."""
    return float(minimum_spanning_tree(squareform(pdist(points))).sum())


def topology(x: F) -> list[float]:
    out: list[float] = []
    for d in DELAYS:
        pts = ph.delay_embedding(x, DIM, d)
        bars = ph.rips_h1(pts)
        out += [h0_total(pts), ph.total(bars), ph.longest(bars), ph.entropy(bars)]
    return out


def row(task: tuple[str, int, float, int, int, int, int]) -> list[float]:
    """Draw one window from its own seed and compute all three feature groups."""
    name, n, noise, split, cls, i, seed = task
    rng = np.random.default_rng(
        [seed, TASK_IDS[name], n, NOISES.index(noise) if noise in NOISES else 99, split, cls, i]
    )
    x = window(name, n, noise, cls, rng)
    return [*strong_stats(x), *topology(x), *ft.framework(x)]


def rows(
    name: str, n: int, noise: float, split: int, per_class: int, workers: int, seed: int = SEED
) -> tuple[F, Ints]:
    tasks = [(name, n, noise, split, c, i, seed) for c in (0, 1) for i in range(per_class)]
    if workers <= 1:
        out = [row(t) for t in tasks]
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            out = list(ex.map(row, tasks, chunksize=8))
    y = np.repeat(np.array([0, 1], dtype=np.int64), per_class)
    return np.asarray(out, dtype=np.float64), y


# ---------------------------------------------------------------- models


def columns(model: str) -> Ints:
    s, t, f = len(STATS), len(TOPOLOGY), len(ft.FRAMEWORK)
    sets: dict[str, Ints] = {
        "stats": np.arange(s),
        "topology": np.arange(s, s + t),
        "both": np.arange(s + t),
        "framework": np.arange(s + t, s + t + f),
        "stats+framework": np.r_[np.arange(s), np.arange(s + t, s + t + f)],
    }
    return sets[model]


def choose_l2(x: F, y: Ints, seed: int) -> float:
    """The penalty with the lowest cross-validated log loss on the training windows."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=np.int64)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        fold[rng.permutation(idx)] = np.arange(len(idx)) % FOLDS
    best, best_loss = L2_GRID[0], np.inf
    for l2 in L2_GRID:
        losses = []
        for k in range(FOLDS):
            tr, va = fold != k, fold == k
            m = lab.fit_softmax(x[tr], y[tr], 2, l2)
            losses.append(lab.log_losses(lab.predict(m, x[va]), y[va]))
        loss = float(np.mean(np.concatenate(losses)))
        if loss < best_loss:
            best, best_loss = l2, loss
    return best


def cell(
    name: str,
    n: int,
    noise: float,
    per_class: int,
    workers: int,
    boots: int,
    seed0: int = SEED,
    level: float = LEVEL,
    keep_losses: bool = False,
) -> dict[str, Any]:
    xtr, ytr = rows(name, n, noise, 0, per_class, workers, seed0)
    xte, yte = rows(name, n, noise, 1, per_class, workers, seed0)
    ok_tr, ok_te = np.isfinite(xtr).all(1), np.isfinite(xte).all(1)
    xtr, ytr, xte, yte = xtr[ok_tr], ytr[ok_tr], xte[ok_te], yte[ok_te]
    losses: dict[str, F] = {}
    out: dict[str, Any] = {"train": len(ytr), "test": len(yte), "models": {}}
    for k, m in enumerate(MODELS):
        cols = columns(m)
        l2 = choose_l2(xtr[:, cols], ytr, seed0 + k)
        p = lab.predict(lab.fit_softmax(xtr[:, cols], ytr, 2, l2), xte[:, cols])
        losses[m] = lab.log_losses(p, yte)
        out["models"][m] = {"l2": l2, "log_loss": float(losses[m].mean()), "auc": auc(p[:, 1], yte)}
    seed = seed0 + 100
    out["gain"] = lab.bootstrap_gain(losses["stats"] - losses["both"], yte, boots, seed, level)
    out["topology_vs_stats"] = lab.bootstrap_gain(
        losses["stats"] - losses["topology"], yte, boots, seed, level
    )
    out["framework_gain"] = lab.bootstrap_gain(
        losses["stats"] - losses["stats+framework"], yte, boots, seed, level
    )
    g, fg = out["gain"], out["framework_gain"]
    out["topology_helps"] = bool(g["gain"] >= MIN_GAIN and g["lo"] > 0)
    out["framework_helps"] = bool(fg["gain"] >= MIN_GAIN and fg["lo"] > 0)
    if keep_losses:
        out["_losses"] = (losses, yte)
    return out


def diff_interval(d1: F, y1: Ints, d2: F, y2: Ints, boots: int, seed: int, level: float) -> dict[str, float]:
    """mean(d1) - mean(d2) for two independent test sets, resampling each within its classes."""
    rng = np.random.default_rng(seed)
    g1 = [np.flatnonzero(y1 == c) for c in np.unique(y1)]
    g2 = [np.flatnonzero(y2 == c) for c in np.unique(y2)]
    draws = np.empty(boots)
    for b in range(boots):
        i1 = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in g1])
        i2 = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in g2])
        draws[b] = float(np.mean(d1[i1]) - np.mean(d2[i2]))
    lo, hi = np.quantile(draws, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"diff": float(np.mean(d1) - np.mean(d2)), "lo": float(lo), "hi": float(hi)}


def mechanism(per_class: int, workers: int, boots: int) -> dict[str, Any]:
    """The registered mechanism test: sharp against smoothed versions of the same signals."""
    res: dict[str, Any] = {
        "config": {
            "per_class": per_class,
            "seed": SEED_MECHANISM,
            "boots": boots,
            "level": LEVEL_MECHANISM,
            "smooth_sigma": SMOOTH_SIGMA,
        },
        "cells": {},
        "contrasts": {},
    }
    kept: dict[str, Any] = {}
    for name, n, noise in MECHANISM_CELLS:
        key = f"{name} {n} {noise:g}"
        c = cell(name, n, noise, per_class, workers, boots, SEED_MECHANISM, LEVEL_MECHANISM, keep_losses=True)
        kept[key] = c.pop("_losses")
        res["cells"][key] = c
    for k, (_, n, noise) in enumerate(t for t in MECHANISM_CELLS if t[0] == "sharp"):
        (ls, ys), (lm, ym) = kept[f"sharp {n} {noise:g}"], kept[f"smoothed {n} {noise:g}"]
        pair: dict[str, Any] = {}
        for fam, model in (("framework", "stats+framework"), ("topology", "both")):
            pair[fam] = diff_interval(
                ls["stats"] - ls[model],
                ys,
                lm["stats"] - lm[model],
                ym,
                boots,
                SEED_MECHANISM + 200 + k,
                LEVEL_MECHANISM,
            )
        res["contrasts"][f"{n} {noise:g}"] = pair
    c = res["cells"]
    sharp = [k for k in c if k.startswith("sharp")]
    smooth = [k for k in c if k.startswith("smoothed")]
    out: dict[str, Any] = {}
    for fam, flag in (("framework", "framework_helps"), ("topology", "topology_helps")):
        helps_sharp = sum(c[k][flag] for k in sharp)
        helps_smooth = sum(c[k][flag] for k in smooth)
        contrast = sum(p[fam]["lo"] > 0 for p in res["contrasts"].values())
        out[fam] = {
            "helps_in_sharp": helps_sharp,
            "helps_in_smoothed": helps_smooth,
            "contrasts_above_0": contrast,
            "supported": helps_sharp >= 3 and helps_smooth <= 1 and contrast >= 3,
        }
    informative = sum(c[k]["models"]["stats"]["auc"] >= INFORMATIVE_AUC for k in smooth)
    res["claims"] = out | {"smoothed_cells_informative": informative, "informative": informative >= 3}
    return res


def run(per_class: int, workers: int, boots: int) -> dict[str, Any]:
    res: dict[str, Any] = {
        "config": {
            "per_class": per_class,
            "seed": SEED,
            "boots": boots,
            "level": LEVEL,
            "min_gain": MIN_GAIN,
            "delays": list(DELAYS),
            "l2_grid": list(L2_GRID),
            "stats": list(STATS),
            "topology": list(TOPOLOGY),
        },
        "cells": {},
    }
    for name in TASKS:
        for n in LENGTHS:
            for noise in NOISES:
                res["cells"][f"{name} {n} {noise:g}"] = cell(name, n, noise, per_class, workers, boots)
    res["niche"] = [k for k, c in res["cells"].items() if c["topology_helps"]]
    return res


def confirm(per_class: int, workers: int, boots: int) -> dict[str, Any]:
    """The registered confirmation: new seeds for the nine cells, four cells of unseen systems."""
    res: dict[str, Any] = {
        "config": {"per_class": per_class, "seed": SEED_CONFIRM, "boots": boots, "level": LEVEL_CONFIRM},
        "cells": {},
    }
    for name, n, noise in (*REPLICATE, *NOVEL):
        key = f"{name} {n} {noise:g}"
        res["cells"][key] = cell(name, n, noise, per_class, workers, boots, SEED_CONFIRM, LEVEL_CONFIRM)
    c = res["cells"]
    low = [f"{t} {n} {z:g}" for t, n, z in REPLICATE if z <= 1.0]
    novel_keys = [f"{t} {n} {z:g}" for t, n, z in NOVEL]
    res["claims"] = {
        "framework_replicated": sum(c[k]["framework_helps"] for k in low) >= len(low) - 1,
        "topology_replicated": sum(c[k]["topology_helps"] for k in TOPOLOGY_NICHE) >= len(TOPOLOGY_NICHE) - 1,
        "framework_generalizes": sum(c[k]["framework_helps"] for k in novel_keys) >= len(novel_keys) - 1,
        "topology_generalizes": sum(c[k]["topology_helps"] for k in novel_keys) >= len(novel_keys) - 1,
    }
    res["counts"] = {
        "framework, 8 cells at noise <= 1": sum(c[k]["framework_helps"] for k in low),
        "topology, 5 niche cells": sum(c[k]["topology_helps"] for k in TOPOLOGY_NICHE),
        "framework, 4 novel cells": sum(c[k]["framework_helps"] for k in novel_keys),
        "topology, 4 novel cells": sum(c[k]["topology_helps"] for k in novel_keys),
    }
    return res


def compact_confirm(res: dict[str, Any]) -> str:
    lines = ["cell | AUC stats / +topology / +framework | gain of +topology | gain of +framework | helps t/f"]
    for k, c in res["cells"].items():
        m, g, f = c["models"], c["gain"], c["framework_gain"]
        lines.append(
            f"{k:>16} | {m['stats']['auc']:.3f} / {m['both']['auc']:.3f} / {m['stats+framework']['auc']:.3f}"
            f" | {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]"
            f" | {f['gain']:+.4f} [{f['lo']:+.4f}, {f['hi']:+.4f}]"
            f" | {c['topology_helps']}/{c['framework_helps']}"
        )
    lines.append(f"counts: {res['counts']}")
    lines.append(f"claims: {res['claims']}")
    return "\n".join(lines)


def compact(res: dict[str, Any]) -> str:
    lines = ["cell | AUC stats / topology / both / framework | gain of both over stats [interval] | helps"]
    for k, c in res["cells"].items():
        m, g = c["models"], c["gain"]
        lines.append(
            f"{k:>18} | {m['stats']['auc']:.3f} / {m['topology']['auc']:.3f} / {m['both']['auc']:.3f}"
            f" / {m['framework']['auc']:.3f} | {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]"
            f" | {c['topology_helps']}"
        )
    lines.append(f"niche: {res['niche'] or 'none'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="The shape lab: topology against strong statistics.")
    p.add_argument("--per-class", type=int, default=PER_CLASS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--boots", type=int, default=BOOTS)
    p.add_argument("--confirm", action="store_true", help="the registered confirmation run")
    p.add_argument("--mechanism", action="store_true", help="the registered mechanism test")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.mechanism:
        res = mechanism(a.per_class, a.workers, a.boots)
    elif a.confirm:
        res = confirm(a.per_class, a.workers, a.boots)
    else:
        res = run(a.per_class, a.workers, a.boots)
    with open(a.out, "w") as fh:
        fh.write(json.dumps(res, indent=1) + "\n")
    if a.mechanism:
        print(compact_confirm(res | {"counts": res["contrasts"]}))
    else:
        print(compact_confirm(res) if a.confirm else compact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
