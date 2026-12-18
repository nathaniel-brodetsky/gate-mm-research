"""The calibration of docs/calibration-plan.md: from the width of a window to the share of a cascade.

Synthetic windows of 16,384 steps of binomial cascades on a fine grid of shares and of lognormal cascades
on a grid of nu^2; per window Delta alpha as drawn and of the Gaussianised ranks. From the samples: the
table, the estimator p_hat (the share whose median Gaussianised width equals a set's median), how well M
windows resolve a share, and which lognormal cascade is as wide as the golden one.

Cells are cut into chunks with their own seeds, so the result does not depend on the number of workers.

Usage:
    python -m mmlab.mftda.calibration --workers 24 --out results/mftda/calibration.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmlab.mftda import cascades as ca
from mmlab.mftda import sources as so

F = NDArray[np.float64]

WINDOW = 16384
PER_CELL = 2000
CHUNK = 50
SEED = 20261221
SHARES: tuple[float, ...] = tuple(round(0.50 + 0.01 * i, 2) for i in range(31))
NUS: tuple[float, ...] = tuple(round(0.01 * i, 2) for i in range(16))
GOLDEN_KEY = "binomial/golden"
SET_SIZES = (12, 25, 50, 100, 200)
PROBES: dict[str, float] = {
    "golden": float(ca.GOLDEN),
    "0.55": 0.55,
    "0.60": 0.60,
    "0.65": 0.65,
    "0.70": 0.70,
}
DRAWS = 2000
NEAR = (0.58, 0.66)
Task = tuple[str, float, int, int, int, int]


def lognormal_returns(rng: np.random.Generator, n: int, nu2: float) -> F:
    """n = 2^k returns sqrt(mu_t) eps_t, mu a cascade whose halves are each multiplied by an independent
    exp(nu g - nu^2 / 2) at every split. nu^2 = 0 is iid Gaussian noise."""
    levels = int(np.log2(n))
    if 2**levels != n:
        raise ValueError(f"a cascade needs a power of two, got {n}")
    if nu2 < 0:
        raise ValueError(f"nu^2 must not be negative, got {nu2}")
    nu = float(np.sqrt(nu2))
    log_mu = np.zeros(1)
    for _ in range(levels):
        log_mu = np.repeat(log_mu, 2) + nu * rng.standard_normal(2 * len(log_mu)) - nu2 / 2.0
    return np.asarray(np.exp(log_mu / 2.0) * rng.standard_normal(n), dtype=np.float64)


def key(family: str, value: float) -> str:
    if family == "binomial" and value == float(ca.GOLDEN):
        return GOLDEN_KEY
    return f"{family}/{value:.2f}"


def chunk(task: Task) -> tuple[list[float], list[float]]:
    """Gaussianised and raw widths of one chunk of windows of one cell."""
    family, value, window, count, seed, index = task
    rng = np.random.default_rng([seed, 0 if family == "binomial" else 1, round(value * 1e6), index])
    gauss, raw = [], []
    for _ in range(count):
        x = ca.returns(rng, window, value) if family == "binomial" else lognormal_returns(rng, window, value)
        gauss.append(so.width(so.gaussianise(x)))
        raw.append(so.width(x))
    return gauss, raw


def tasks(
    shares: Sequence[float], nus: Sequence[float], window: int, per_cell: int, seed: int, size: int = CHUNK
) -> list[Task]:
    cells = [("binomial", float(p)) for p in (*shares, float(ca.GOLDEN))] + [
        ("lognormal", float(v)) for v in nus
    ]
    out: list[Task] = []
    for family, value in cells:
        done = 0
        index = 0
        while done < per_cell:
            count = min(size, per_cell - done)
            out.append((family, value, window, count, seed, index))
            done += count
            index += 1
    return out


def run(
    shares: Sequence[float] = SHARES,
    nus: Sequence[float] = NUS,
    window: int = WINDOW,
    per_cell: int = PER_CELL,
    seed: int = SEED,
    workers: int = 1,
) -> dict[str, dict[str, F]]:
    """Samples per cell: {"gauss": widths, "raw": widths}."""
    todo = tasks(shares, nus, window, per_cell, seed)
    if workers <= 1:
        done = [chunk(t) for t in todo]
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            done = list(ex.map(chunk, todo))
    out: dict[str, dict[str, list[float]]] = {}
    for task, (gauss, raw) in zip(todo, done, strict=True):
        cell = out.setdefault(key(task[0], task[1]), {"gauss": [], "raw": []})
        cell["gauss"] += gauss
        cell["raw"] += raw
    return {k: {name: np.asarray(v, dtype=np.float64) for name, v in cell.items()} for k, cell in out.items()}


def curve(samples: dict[str, dict[str, F]], family: str, grid: Sequence[float]) -> F:
    """Median Gaussianised width at each node of the grid, made non-decreasing by a running maximum."""
    med = np.array([float(np.median(samples[f"{family}/{v:.2f}"]["gauss"])) for v in grid])
    return np.asarray(np.maximum.accumulate(med), dtype=np.float64)


def invert(width: float | F, grid: Sequence[float], medians: F) -> F:
    """The grid value at which the curve equals the width: linear between nodes, clipped at the ends. On a
    flat stretch of the curve the first node of the stretch is returned."""
    w = np.atleast_1d(np.asarray(width, dtype=np.float64))
    g = np.asarray(grid, dtype=np.float64)
    out = np.empty(len(w))
    for i, x in enumerate(w):
        if x <= medians[0]:
            out[i] = g[0]
        elif x >= medians[-1]:
            out[i] = g[int(np.argmax(medians >= medians[-1]))]
        else:
            j = int(np.searchsorted(medians, x, side="left"))
            lo, hi = medians[j - 1], medians[j]
            out[i] = g[j - 1] + (g[j] - g[j - 1]) * (x - lo) / (hi - lo)
    return out


def resolution(
    samples: dict[str, dict[str, F]], shares: Sequence[float], seed: int, draws: int = DRAWS
) -> dict[str, dict[str, dict[str, float]]]:
    """For each probe share and set size M: the 2.5%, 50% and 97.5% quantiles of p_hat over sets of M
    windows drawn with replacement from the probe's cell."""
    medians = curve(samples, "binomial", shares)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for j, (name, p) in enumerate(PROBES.items()):
        cell = samples[key("binomial", p)]["gauss"]
        out[name] = {}
        for m in SET_SIZES:
            rng = np.random.default_rng([seed, 5, j, m])
            sets = cell[rng.integers(0, len(cell), (draws, m))]
            est = invert(np.median(sets, axis=1), shares, medians)
            lo, mid, hi = np.quantile(est, [0.025, 0.5, 0.975])
            out[name][str(m)] = {"lo": float(lo), "median": float(mid), "hi": float(hi)}
    return out


def decide(res: dict[str, dict[str, dict[str, float]]]) -> dict[str, Any]:
    """The smallest set size at which the golden interval lies inside NEAR and the intervals of 0.55 and
    0.70 do not contain the golden share."""
    usable = []
    for m in SET_SIZES:
        g = res["golden"][str(m)]
        near = NEAR[0] <= g["lo"] and g["hi"] <= NEAR[1]
        apart = res["0.55"][str(m)]["hi"] < ca.GOLDEN and res["0.70"][str(m)]["lo"] > ca.GOLDEN
        if near and apart:
            usable.append(m)
    return {"usable_set_sizes": usable, "smallest": min(usable) if usable else None}


def twin(samples: dict[str, dict[str, F]], nus: Sequence[float]) -> dict[str, Any]:
    """The lognormal cascade as wide as the golden one: its nu^2 and the bands of both."""
    golden = samples[GOLDEN_KEY]["gauss"]
    medians = curve(samples, "lognormal", nus)
    nu2 = float(invert(float(np.median(golden)), nus, medians)[0])
    nearest = min(nus, key=lambda v: abs(v - nu2))
    return {
        "nu2": nu2,
        "nearest_cell": f"lognormal/{nearest:.2f}",
        "nearest_band": ca.summary(samples[f"lognormal/{nearest:.2f}"]["gauss"]),
        "golden_band": ca.summary(golden),
    }


def compact(res: dict[str, Any]) -> str:
    lines = ["cell: gauss median (2.5%..97.5%); raw median"]
    for k, cell in res["table"].items():
        g, r = cell["gauss"], cell["raw"]
        lines.append(f"  {k}: {g['median']:.3f} ({g['q025']:.3f}..{g['q975']:.3f}); {r['median']:.3f}")
    lines.append("p_hat of M windows, 2.5%..97.5%:")
    for name, per in res["resolution"].items():
        parts = [f"M={m} {v['lo']:.3f}..{v['hi']:.3f}" for m, v in per.items()]
        lines.append(f"  {name}: " + "; ".join(parts))
    t = res["twin"]
    lines.append(
        f"lognormal twin of the golden cascade: nu^2 = {t['nu2']:.3f} (nearest cell {t['nearest_cell']})"
    )
    lines.append("decision: " + json.dumps(res["decision"]))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Calibration of the cascade estimator on synthetic windows.")
    p.add_argument("--window", type=int, default=WINDOW)
    p.add_argument("--per-cell", type=int, default=PER_CELL)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out")
    a = p.parse_args(argv)
    samples = run(SHARES, NUS, a.window, a.per_cell, a.seed, a.workers)
    res_m = resolution(samples, SHARES, a.seed)
    res = {
        "config": {"window": a.window, "per_cell": a.per_cell, "seed": a.seed, "shares": list(SHARES),
                   "nus": list(NUS), "golden": float(ca.GOLDEN), "set_sizes": list(SET_SIZES)},
        "table": {k: {name: ca.summary(v) for name, v in cell.items()} for k, cell in samples.items()},
        "curve": {"binomial": curve(samples, "binomial", SHARES).tolist(),
                  "lognormal": curve(samples, "lognormal", NUS).tolist()},
        "resolution": res_m,
        "twin": twin(samples, NUS),
        "decision": decide(res_m),
    }  # fmt: skip
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    print(compact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
