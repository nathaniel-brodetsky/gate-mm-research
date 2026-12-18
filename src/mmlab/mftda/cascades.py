"""The passport of docs/cascade-plan.md: MF-DFA on binomial cascades, whose spectrum is known.

- `measure`: the density of a binomial cascade on 2^levels steps (mean 1); `returns`: sqrt(density) times
  iid Gaussian noise, unit variance, the volatility a cascade. p = 0.5 is iid Gaussian noise.
- `theory_h`: the known h(q) of those returns in the convention of `mmlab.mftda.multifractal`,
  q h(q) = 1 + tau(q / 2) with tau(u) = -log2(p^u + (1 - p)^u).
- `run`: two statistics per window (MF-DFA width, MF-DFA spread h(0.5) - h(5)) on
  cascades with p = 0.5, 0.55, 1/phi, 0.70 and on fractional Gaussian noise, and the registered rule.

Usage:
    python -m mmlab.mftda.cascades --out results/mftda/cascade_passport.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmlab.mftda import multifractal as mf
from mmlab.mftda import processes as pr

F = NDArray[np.float64]

GOLDEN = (np.sqrt(5.0) - 1.0) / 2.0  # 1 / phi: the larger share of a split in the ratio phi : 1
SEED = 20261218
LENGTHS = (1024, 4096, 16384)
DECIDING = 16384
PER_CLASS = 200
SHARES: dict[str, float] = {"p50": 0.5, "p55": 0.55, "golden": float(GOLDEN), "p70": 0.70}
FGN: dict[str, float] = {"fgn30": 0.3, "fgn70": 0.7}
FGN_MAX = 4096
SPREAD_QS: tuple[float, float] = (0.5, 5.0)
MFDFA_QS: tuple[float, ...] = (*mf.QS, 0.5)
STATS = ("mfdfa_width", "mfdfa_spread")
DETECT_MIN = 0.80
NEIGHBOUR_MAX = 0.20
NEAR = 0.25
MONO_TOL = 0.05
MONO_LENGTH = 4096


def measure(rng: np.random.Generator, levels: int, p: float) -> F:
    """Density of a binomial cascade on 2^levels steps: at each split one half, drawn at random, gets the
    share p of the mass and the other 1 - p. The mean is 1."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"the share must lie strictly between 0 and 1, got {p}")
    mu = np.ones(1)
    for _ in range(levels):
        left = np.where(rng.random(len(mu)) < 0.5, p, 1.0 - p)
        mu = np.stack([mu * 2.0 * left, mu * 2.0 * (1.0 - left)], axis=1).reshape(-1)
    return np.asarray(mu, dtype=np.float64)


def returns(rng: np.random.Generator, n: int, p: float) -> F:
    """n = 2^k returns sqrt(mu_t) eps_t: unit variance, uncorrelated, cascade volatility."""
    levels = int(np.log2(n))
    if 2**levels != n:
        raise ValueError(f"a cascade needs a power of two, got {n}")
    mu = measure(rng, levels, p)
    return np.asarray(np.sqrt(mu) * rng.standard_normal(n), dtype=np.float64)


def tau_measure(u: F | float, p: float) -> F:
    """tau(u) = -log2(p^u + (1 - p)^u): the sum of the box masses to the power u scales as size^tau."""
    v = np.asarray(u, dtype=np.float64)
    return np.asarray(-np.log2(p**v + (1.0 - p) ** v), dtype=np.float64)


def measure_width(p: float) -> float:
    """Full width of the spectrum of the measure: log2(max(p, 1 - p) / min(p, 1 - p))."""
    return float(abs(np.log2(p / (1.0 - p))))


def theory_h(qs: Sequence[float], p: float) -> F:
    """h(q) of the cascade returns: (1 + tau(q / 2)) / q, and at q = 0 its limit."""
    q = np.asarray(qs, dtype=np.float64)
    safe = np.where(q == 0, 1.0, q)
    h = (1.0 + tau_measure(safe / 2.0, p)) / safe
    at_zero = -0.25 * (np.log2(p) + np.log2(1.0 - p))
    return np.asarray(np.where(q == 0, at_zero, h), dtype=np.float64)


def theory(p: float) -> dict[str, float]:
    """The two statistics for an infinitely long cascade with share p."""
    h = theory_h(mf.QS, p)
    lo, hi = theory_h(SPREAD_QS, p)
    return {"mfdfa_width": mf.width_and_peak(mf.QS, h)[0], "mfdfa_spread": float(lo - hi)}


def statistics(r: F) -> dict[str, float]:
    """The two statistics of one window, and h(2)."""
    h = mf.hurst(r, MFDFA_QS)
    grid = h[: len(mf.QS)]
    return {
        "mfdfa_width": mf.width_and_peak(mf.QS, grid)[0],
        "mfdfa_spread": float(h[-1] - grid[mf.QS.index(SPREAD_QS[1])]),
        "mfdfa_h2": float(grid[mf.QS.index(2.0)]),
    }


def draw(rng: np.random.Generator, kind: str, n: int) -> F:
    if kind in SHARES:
        return returns(rng, n, SHARES[kind])
    return pr.window(rng, "fgn", n, FGN[kind])


def summary(x: F) -> dict[str, float]:
    lo, mid, hi = np.quantile(x, [0.025, 0.5, 0.975])
    mean, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    return {"mean": mean, "sd": sd, "q025": float(lo), "median": float(mid), "q975": float(hi)}


def run(seed: int = SEED, per_class: int = PER_CLASS, lengths: Sequence[int] = LENGTHS) -> dict[str, Any]:
    """Statistics of every process and length, and the shares the rule reads."""
    cells: dict[str, Any] = {}
    samples: dict[tuple[int, str], dict[str, F]] = {}
    for n in lengths:
        kinds = [*SHARES, *(FGN if n <= FGN_MAX else ())]
        for k, kind in enumerate(kinds):
            rng = np.random.default_rng([seed, n, k])
            rows = [statistics(draw(rng, kind, n)) for _ in range(per_class)]
            cols = {name: np.array([row[name] for row in rows]) for name in rows[0]}
            samples[(n, kind)] = cols
            cells[f"{n}/{kind}"] = {name: summary(v) for name, v in cols.items()}
    shares: dict[str, Any] = {}
    for n in lengths:
        for stat in STATS:
            gold = samples[(n, "golden")][stat]
            lo, hi = np.quantile(gold, [0.025, 0.975])
            null_top = float(np.quantile(samples[(n, "p50")][stat], 0.975))
            shares[f"{n}/{stat}"] = {
                "detects": float(np.mean(gold > null_top)),
                "p55_inside": float(
                    np.mean((samples[(n, "p55")][stat] >= lo) & (samples[(n, "p55")][stat] <= hi))
                ),
                "p70_inside": float(
                    np.mean((samples[(n, "p70")][stat] >= lo) & (samples[(n, "p70")][stat] <= hi))
                ),
                "golden_mean": float(np.mean(gold)),
                "golden_theory": theory(SHARES["golden"])[stat],
            }
    return {"cells": cells, "shares": shares}


def decide(res: dict[str, Any], lengths: Sequence[int] = LENGTHS) -> dict[str, Any]:
    """The registered rule: A, B and C per statistic at the deciding length, D for h(2)."""
    out: dict[str, Any] = {}
    for stat in STATS:
        per_length: dict[int, bool] = {}
        for n in lengths:
            s = res["shares"][f"{n}/{stat}"]
            a = s["detects"] >= DETECT_MIN
            b = s["p55_inside"] <= NEIGHBOUR_MAX and s["p70_inside"] <= NEIGHBOUR_MAX
            per_length[n] = bool(a and b)
            if n == max(lengths):
                c = abs(s["golden_mean"] - s["golden_theory"]) <= NEAR * s["golden_theory"]
                out[stat] = {"A": bool(a), "B": bool(b), "C": bool(c)}
        usable = [n for n in lengths if per_length[n]]
        out[stat]["minimal_window"] = min(usable) if usable else None
    mono = {"fgn30": 0.3, "p50": 0.5, "fgn70": 0.7}
    cells = res["cells"]
    if all(f"{MONO_LENGTH}/{k}" in cells for k in mono):
        gaps = {k: cells[f"{MONO_LENGTH}/{k}"]["mfdfa_h2"]["mean"] - h for k, h in mono.items()}
        out["D"] = {"gaps": gaps, "holds": bool(all(abs(g) <= MONO_TOL for g in gaps.values()))}
    return out


def compact(res: dict[str, Any]) -> str:
    lines = ["length/process: mean (2.5%..97.5%) of " + ", ".join(STATS)]
    for key, cell in res["results"]["cells"].items():
        parts = [f"{cell[s]['mean']:.3f} ({cell[s]['q025']:.3f}..{cell[s]['q975']:.3f})" for s in STATS]
        lines.append(f"  {key}: " + "; ".join(parts))
    lines.append("shares: golden above the null's 97.5%; p55 and p70 inside the golden band; mean vs theory")
    for key, s in res["results"]["shares"].items():
        lines.append(
            f"  {key}: {s['detects']:.2f}; {s['p55_inside']:.2f}, {s['p70_inside']:.2f}; "
            f"{s['golden_mean']:.3f} vs {s['golden_theory']:.3f}"
        )
    lines.append("decision: " + json.dumps(res["decision"]))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MF-DFA on binomial cascades: the passport.")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--per-class", type=int, default=PER_CLASS)
    p.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    p.add_argument("--out")
    a = p.parse_args(argv)
    config = {"seed": a.seed, "per_class": a.per_class, "lengths": a.lengths, "shares": SHARES, "fgn": FGN,
              "theory": {k: theory(v) for k, v in SHARES.items()}}  # fmt: skip
    results = run(a.seed, a.per_class, a.lengths)
    res = {"config": config, "results": results, "decision": decide(results, a.lengths)}
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    print(compact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
