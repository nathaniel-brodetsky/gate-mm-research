"""The step of docs/activity-plan.md: is the width of a contract's own part one activity shared by the
market?

Per calendar window of the factor step, each contract's own part is divided by the mean absolute own part
of the other contracts, averaged over an hour; Delta alpha of the Gaussianised ranks before and after. A
planted check on synthetic markets (shared volatility, own cascades, none) runs with the step.

Usage:
    python -m mmlab.mftda.activity data/processed/B001_5m --workers 24 --out results/mftda/activity.json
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
from mmlab.mftda import factor as fa
from mmlab.mftda import sources as so

F = NDArray[np.float64]

BARS = 12
SEED = 20261223
BOOTS = 2000
PLANTED_WINDOWS = 30
CASES = ("S", "B", "N")
GONE_MAX = 0.10
SAME = 0.02


def moving_mean(x: F, bars: int) -> F:
    """Mean over the `bars` values centred on each position; near the ends, over those that exist."""
    if bars <= 1:
        return np.asarray(x, dtype=np.float64)
    left = bars // 2
    right = bars - left - 1
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    lo = np.maximum(i - left, 0)
    hi = np.minimum(i + right + 1, len(x))
    return np.asarray((c[hi] - c[lo]) / (hi - lo), dtype=np.float64)


def divided(own: F, bars: int = BARS) -> F:
    """Each row divided by the mean absolute value of the other rows, averaged over `bars` positions. A
    divisor of zero becomes the smallest positive value of that divisor."""
    m = len(own)
    if m < 2:
        raise ValueError("the activity of the others needs at least two series")
    size = np.abs(own)
    total = np.sum(size, axis=0)
    out = np.empty_like(own)
    for i in range(m):
        act = moving_mean((total - size[i]) / (m - 1), bars)
        positive = act[act > 0]
        if len(positive) == 0:
            raise ValueError("the other series are all zero")
        out[i] = own[i] / np.where(act > 0, act, np.min(positive))
    return out


def window_rows(task: fa.Task) -> dict[str, Any]:
    """Gaussianised widths of each contract's own part before and after the division."""
    period, k, names, x = task
    _, own, _ = fa.decompose(fa.standardise(x))
    after = divided(own)
    rows = [
        {
            "contract": name,
            "own": so.width(so.gaussianise(own[i])),
            "after": so.width(so.gaussianise(after[i])),
        }
        for i, name in enumerate(names)
    ]
    return {"period": period, "window": k, "contracts": len(names), "rows": rows}


def shared_market(rng: np.random.Generator, window: int, share: float) -> F:
    """Noise series with a common return factor, all scaled by one cascade's volatility."""
    levels = int(np.log2(window))
    if 2**levels != window:
        raise ValueError(f"a cascade needs a power of two, got {window}")
    sigma = np.sqrt(ca.measure(rng, levels, share))
    c = rng.standard_normal(window)
    u = rng.standard_normal((fa.PLANTED_CONTRACTS, window))
    mix = np.sqrt(fa.PLANTED_RHO) * c[None, :] + np.sqrt(1.0 - fa.PLANTED_RHO) * u
    return np.asarray(sigma[None, :] * mix, dtype=np.float64)


def planted_tasks(seed: int, window: int, windows: int) -> list[fa.Task]:
    names = tuple(f"S{i}" for i in range(fa.PLANTED_CONTRACTS))
    out: list[fa.Task] = []
    for j, case in enumerate(CASES):
        for k in range(windows):
            rng = np.random.default_rng([seed, 4, j, k])
            if case == "S":
                x = shared_market(rng, window, float(ca.GOLDEN))
            elif case == "B":
                x = fa.planted_market(rng, window, 0.5, float(ca.GOLDEN))
            else:
                x = shared_market(rng, window, 0.5)
            out.append((f"planted_{case}", k, names, x))
    return out


def compute(todo: list[fa.Task], workers: int) -> list[dict[str, Any]]:
    if workers <= 1:
        return [window_rows(t) for t in todo]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(window_rows, todo))


def analyse(
    wins: list[dict[str, Any]], period: str, top: float, noise: float, boots: int, seed: int
) -> dict[str, Any]:
    sel = [w for w in wins if w["period"] == period]
    if not sel:
        raise ValueError(f"no calendar window in {period}")
    rows = [(w["window"], r) for w in sel for r in w["rows"]]
    cl = np.array([k for k, _ in rows], dtype=np.int64)
    own = np.array([r["own"] for _, r in rows])
    after = np.array([r["after"] for _, r in rows])
    rng = np.random.default_rng([seed, 13, sum(map(ord, period))])
    m_own, m_after = float(np.median(own)), float(np.median(after))
    return {
        "calendar_windows": len(sel),
        "rows": len(rows),
        "median_own": m_own,
        "median_after": m_after,
        "A1_own_minus_after": so.clustered_median(own - after, cl, boots, rng),
        "own_above_noise": float(np.mean(own > top)),
        "A2_after_above_noise": float(np.mean(after > top)),
        "removed_fraction": float((m_own - m_after) / (m_own - noise)) if m_own > noise else None,
    }


def planted_check(res: dict[str, Any]) -> dict[str, Any]:
    s, b, n = (res[f"planted_{c}"] for c in CASES)
    out = {
        "S": bool(s["own_above_noise"] >= 0.5 and s["A2_after_above_noise"] <= GONE_MAX),
        "B": bool(abs(b["A1_own_minus_after"]["median"]) <= SAME),
        "N": bool(n["A2_after_above_noise"] <= GONE_MAX),
    }
    return {**out, "holds": all(out.values())}


def verdict(a: dict[str, Any]) -> str:
    if a["A1_own_minus_after"]["lo"] <= 0:
        return "the width is the contract's own"
    return "the width is the shared activity" if a["A2_after_above_noise"] <= GONE_MAX else "partly"


def decide(res: dict[str, Any], planted: dict[str, Any]) -> dict[str, Any]:
    per = {p: verdict(res[p]) for p in so.PERIODS}
    same = len(set(per.values())) == 1
    return {
        "planted_check_holds": planted["holds"],
        "per_period": per,
        "verdict": next(iter(per.values())) if same else "not settled",
        "interpreted": bool(planted["holds"]),
    }


def compact(res: dict[str, Any]) -> str:
    lines = []
    for name, a in res["results"].items():
        d = a["A1_own_minus_after"]
        removed = "n/a" if a["removed_fraction"] is None else f"{a['removed_fraction']:.2f}"
        lines += [
            f"{name}: {a['calendar_windows']} calendar windows, {a['rows']} rows",
            f"  medians: own {a['median_own']:.3f}, after {a['median_after']:.3f}; removed {removed}",
            f"  A1 own - after: {d['median']:+.3f} ({d['lo']:+.3f}..{d['hi']:+.3f})",
            f"  above noise: own {a['own_above_noise']:.2f}, after (A2) {a['A2_after_above_noise']:.2f}",
        ]
    lines.append("planted: " + json.dumps(res["planted_check"]))
    lines.append("decision: " + json.dumps(res["decision"]))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Is the width of the own parts one shared activity?")
    p.add_argument("data", help="directory of 5-minute parquet files, one per contract")
    p.add_argument("--calibration", default="results/mftda/calibration.json")
    p.add_argument("--window", type=int, default=so.WINDOW)
    p.add_argument("--planted-windows", type=int, default=PLANTED_WINDOWS)
    p.add_argument("--boots", type=int, default=BOOTS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out")
    a = p.parse_args(argv)
    files = sorted(Path(a.data).glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet file in {a.data}")
    cal = json.loads(Path(a.calibration).read_text())
    if cal["config"]["window"] != a.window:
        raise SystemExit(f"the calibration is for windows of {cal['config']['window']} steps, not {a.window}")
    cell = cal["table"]["binomial/0.50"]["gauss"]
    top, noise = float(cell["q975"]), float(cell["median"])
    todo = fa.real_tasks(files, a.window) + planted_tasks(a.seed, a.window, a.planted_windows)
    wins = compute(todo, a.workers)
    names = [*so.PERIODS, *(f"planted_{c}" for c in CASES)]
    results = {n: analyse(wins, n, top, noise, a.boots, a.seed) for n in names}
    planted = planted_check(results)
    res = {
        "config": {"window": a.window, "bars": BARS, "boots": a.boots, "seed": a.seed, "noise_top": top,
                   "noise_median": noise, "contracts": [f.stem for f in files],
                   "planted_windows": a.planted_windows, "calibration": a.calibration},
        "results": results,
        "planted_check": planted,
        "decision": decide(results, planted),
        "windows": [w for w in wins if not w["period"].startswith("planted_")],
    }  # fmt: skip
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    print(compact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
