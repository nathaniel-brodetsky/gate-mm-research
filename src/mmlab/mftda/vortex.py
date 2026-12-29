"""The step of docs/vortex-plan.md: can a planted cycle in a chain of 75 book states be told from none?

A reversible chain on the 5 x 3 x 5 grid of book states (change of the mid in ticks, spread, imbalance)
gets a cycle planted around the rim of the mid-and-imbalance plane. Windows of N transitions are
simulated; two estimates of the irreversibility are read from the counts of transitions: the plug-in
entropy production (with a count of one half on every edge seen) and a z-score for the net flows against
a reversible null. The true entropy production of every planted chain is computed exactly. No market data
are read.

Usage:
    python -m mmlab.mftda.vortex calibrate --out results/mftda/vortex_calibration.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]
I64 = NDArray[np.int64]

SHAPE = (5, 3, 5)
SCALE = 1.5
SIGMA_G = 0.5
SEED = 20261229
LADDER = (0.0, 0.5, 1.0, 2.0)
LENGTHS = (3000, 30000)
REPS = (1000, 300)
Z_CUT = 1.645
HALF = 0.5
BIAS_MIN = 0.1
FPR_BAND = (0.02, 0.08)
POWER_LONG = 0.8
POWER_SHORT = 0.5
SWAMP = 1.2


def grid(shape: tuple[int, int, int] = SHAPE) -> I64:
    """Coordinates of the states, one row each, in the order of their index."""
    return np.array(np.unravel_index(np.arange(int(np.prod(shape))), shape), dtype=np.int64).T


def reversible_chain(shape: tuple[int, int, int] = SHAPE, seed: int = SEED) -> F:
    """P[u, v] proportional to g_u g_v exp(-d(u, v) / SCALE), d the city-block distance on the grid and
    g lognormal with spread SIGMA_G: symmetric weights, so the chain is reversible."""
    xy = grid(shape)
    d = np.abs(xy[:, None, :] - xy[None, :, :]).sum(axis=2)
    g = np.exp(SIGMA_G * np.random.default_rng(seed).standard_normal(len(xy)))
    w = g[:, None] * g[None, :] * np.exp(-d / SCALE)
    return np.asarray(w / w.sum(axis=1, keepdims=True), dtype=np.float64)


def ring(shape: tuple[int, int, int] = SHAPE) -> list[int]:
    """The rim of the (mid change, imbalance) rectangle at the middle spread, as indices of states in the
    order of one circuit; neighbours in the list are neighbours on the grid."""
    nd, ns, ni = shape
    if nd < 2 or ni < 2:
        raise ValueError("the rim needs at least 2 x 2 cells")
    s = ns // 2
    cells = [(0, i) for i in range(ni)]
    cells += [(d, ni - 1) for d in range(1, nd)]
    cells += [(nd - 1, i) for i in range(ni - 2, -1, -1)]
    cells += [(d, 0) for d in range(nd - 2, 0, -1)]
    return [int(np.ravel_multi_index((d, s, i), shape)) for d, i in cells]


def planted(p: F, rim: Sequence[int], a: float) -> F:
    """The chain with the edges along the rim multiplied by 1 + a forward and by 1 / (1 + a) backward, the
    rows then normalised. a = 0 gives the chain back."""
    q = p.copy()
    k = len(rim)
    for j in range(k):
        u, v = rim[j], rim[(j + 1) % k]
        q[u, v] *= 1.0 + a
        q[v, u] /= 1.0 + a
    return np.asarray(q / q.sum(axis=1, keepdims=True), dtype=np.float64)


def stationary(p: F) -> F:
    """The stationary distribution: the solution of pi P = pi with the entries summing to one."""
    m = len(p)
    a = p.T - np.eye(m)
    a[-1, :] = 1.0
    rhs = np.zeros(m)
    rhs[-1] = 1.0
    return np.asarray(np.linalg.solve(a, rhs), dtype=np.float64)


def true_ep(p: F) -> float:
    """Entropy production per step in nats: the sum over pairs u < v of (f_uv - f_vu) ln(f_uv / f_vu), with
    f_uv = pi_u P_uv. Zero if and only if the chain is reversible."""
    pi = stationary(p)
    f = pi[:, None] * p
    iu = np.triu_indices(len(p), 1)
    fa, fb = f[iu], f.T[iu]
    return float(np.sum((fa - fb) * np.log(fa / fb)))


def simulate(p: F, n: int, reps: int, rng: np.random.Generator) -> NDArray[np.int16]:
    """`reps` paths of n transitions each (n + 1 states), started from the stationary distribution."""
    m = len(p)
    cum = np.cumsum(p, axis=1)
    cum[:, -1] = 1.0
    s = rng.choice(m, size=reps, p=stationary(p))
    out = np.empty((reps, n + 1), dtype=np.int16)
    out[:, 0] = s
    for t in range(n):
        u = rng.random(reps)
        s = np.minimum((u[:, None] > cum[s]).sum(axis=1), m - 1)
        out[:, t + 1] = s
    return out


def counts(path: NDArray[np.int16], m: int) -> I64:
    """N[u, v]: the number of steps from u to v along the path."""
    x = path.astype(np.int64)
    return np.asarray(np.bincount(x[:-1] * m + x[1:], minlength=m * m).reshape(m, m), dtype=np.int64)


def pairs(c: I64) -> tuple[F, F]:
    """The counts N_uv and N_vu of the pairs u < v seen at least once, as floats."""
    iu = np.triu_indices(len(c), 1)
    a, b = c[iu].astype(np.float64), c.T[iu].astype(np.float64)
    seen = (a + b) > 0
    return a[seen], b[seen]


def ep_plugin(c: I64) -> float:
    """The plug-in entropy production per step from counts: the sum over pairs seen of
    (N_uv - N_vu) / n * ln((N_uv + 1/2) / (N_vu + 1/2)), n the number of steps. Never negative."""
    a, b = pairs(c)
    n = float(c.sum())
    return float(np.sum((a - b) / n * np.log((a + HALF) / (b + HALF))))


def z_score(c: I64) -> float:
    """The irreversibility statistic against independent fair splits of the crossings of every pair: the
    sum over pairs of (N_uv - N_vu)^2 / (N_uv + N_vu) has mean 1 and variance 2 - 2 / (N_uv + N_vu) for
    each pair under that null, so z = (sum - pairs) / sqrt(sum of variances). 0 if no pair varies."""
    a, b = pairs(c)
    e = a + b
    var = float(np.sum(2.0 - 2.0 / e))
    if var <= 0.0:
        return 0.0
    return float((np.sum((a - b) ** 2 / e) - len(e)) / np.sqrt(var))


def cell(
    p: F, a: float, n: int, reps: int, rng: np.random.Generator, shape: tuple[int, int, int] = SHAPE
) -> dict[str, Any]:
    """One cell of the ladder: planted strength a, windows of n steps, `reps` windows."""
    q = planted(p, ring(shape), a)
    paths = simulate(q, n, reps, rng)
    m = len(p)
    ep = np.empty(reps)
    z = np.empty(reps)
    for r in range(reps):
        c = counts(paths[r], m)
        ep[r] = ep_plugin(c)
        z[r] = z_score(c)
    return {
        "a": a,
        "n": n,
        "reps": reps,
        "true_ep": true_ep(q),
        "plugin_median": float(np.median(ep)),
        "plugin_q05": float(np.quantile(ep, 0.05)),
        "plugin_q95": float(np.quantile(ep, 0.95)),
        "z_median": float(np.median(z)),
        "rate": float(np.mean(z > Z_CUT)),
    }


def calibrate(
    ladder: Sequence[float] = LADDER,
    lengths: Sequence[int] = LENGTHS,
    reps: Sequence[int] = REPS,
    shape: tuple[int, int, int] = SHAPE,
) -> list[dict[str, Any]]:
    p = reversible_chain(shape)
    out = []
    for i, a in enumerate(ladder):
        for j, n in enumerate(lengths):
            out.append(cell(p, a, n, reps[j], np.random.default_rng([SEED, i, j]), shape))
    return out


def find(cells: Sequence[dict[str, Any]], a: float, n: int) -> dict[str, Any]:
    for c in cells:
        if c["a"] == a and c["n"] == n:
            return c
    raise KeyError((a, n))


def score(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The registered predictions P1 to P6 and the verdict."""
    n0, n1 = min(c["n"] for c in cells), max(c["n"] for c in cells)
    top = max(c["a"] for c in cells)
    null0, null1 = find(cells, 0.0, n0), find(cells, 0.0, n1)
    top0, top1 = find(cells, top, n0), find(cells, top, n1)
    pred = {
        "P1": null0["plugin_median"] > BIAS_MIN,
        "P2": 0.0 < null1["plugin_median"] < 0.5 * null0["plugin_median"],
        "P3": all(FPR_BAND[0] <= c["rate"] <= FPR_BAND[1] for c in (null0, null1)),
        "P4": top1["rate"] >= POWER_LONG,
        "P5": top0["plugin_median"] < SWAMP * null0["plugin_median"],
        "P6": top0["rate"] >= POWER_SHORT,
    }
    verdict = "usable as it stands" if pred["P3"] and pred["P4"] else "not usable as it stands"
    return {"predictions": pred, "verdict": verdict}


def report(cells: Sequence[dict[str, Any]]) -> str:
    lines = ["a      n  reps  true EP   plug-in median (5%..95%)   z median   rate"]
    for c in cells:
        lines.append(
            f"{c['a']:<4} {c['n']:>6} {c['reps']:>5}  {c['true_ep']:.5f}   "
            f"{c['plugin_median']:.4f} ({c['plugin_q05']:.4f}..{c['plugin_q95']:.4f})   "
            f"{c['z_median']:+.2f}   {c['rate']:.3f}"
        )
    s = score(cells)
    lines.append(" ".join(f"{k}:{'pass' if v else 'FAIL'}" for k, v in s["predictions"].items()))
    lines.append(f"verdict: {s['verdict']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["calibrate"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    cells = calibrate()
    s = score(cells)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"seed": SEED, "shape": list(SHAPE), "cells": cells, **s}
    args.out.write_text(json.dumps(doc, indent=2) + "\n")
    print(report(cells))
    print(f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
