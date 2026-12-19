"""The step of docs/factor-plan.md: the market's part and a contract's own part of the spectrum's width.

Per calendar window of 16,384 five-minute returns: each contract standardised, the factor their mean, the
own part of a contract its residual on the mean of the others. Delta alpha (Gaussianised and as it is) of
contract, own part and factor; a planted check on synthetic markets runs with the step.

Usage:
    python -m mmlab.mftda.factor data/processed/B001_5m --workers 24 --out results/mftda/factor.json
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

from mmlab.mftda import calibration as cb
from mmlab.mftda import cascades as ca
from mmlab.mftda import intraday as it
from mmlab.mftda import sources as so

F = NDArray[np.float64]

MIN_CONTRACTS = 6
SEED = 20261222
BOOTS = 2000
PLANTED_CONTRACTS = 10
PLANTED_WINDOWS = 30
PLANTED_RHO = 0.5
PLANTED: dict[str, tuple[float, float]] = {
    "A": (float(ca.GOLDEN), 0.5),
    "B": (0.5, float(ca.GOLDEN)),
    "C": (float(ca.GOLDEN), float(ca.GOLDEN)),
}
Task = tuple[str, int, tuple[str, ...], F]


def standardise(x: F) -> F:
    """Rows to mean 0 and variance 1."""
    sd = np.std(x, axis=1, keepdims=True)
    if np.any(sd == 0):
        raise ValueError("a constant series cannot be standardised")
    return np.asarray((x - np.mean(x, axis=1, keepdims=True)) / sd, dtype=np.float64)


def decompose(z: F) -> tuple[F, F, F]:
    """Factor (mean of the rows), own parts (each row's residual on the mean of the other rows) and the
    share of variance that regression explains, for standardised rows."""
    m = len(z)
    if m < 2:
        raise ValueError("a factor needs at least two series")
    total = np.sum(z, axis=0)
    own = np.empty_like(z)
    r2 = np.empty(m)
    for i in range(m):
        f = (total - z[i]) / (m - 1)
        f = f - np.mean(f)
        b = float(np.dot(z[i], f) / np.dot(f, f))
        own[i] = z[i] - b * f
        r2[i] = 1.0 - float(np.var(own[i]) / np.var(z[i]))
    return np.asarray(total / m, dtype=np.float64), own, r2


def abs_correlation(own: F) -> float:
    """Mean correlation between the absolute values of different rows."""
    c = np.asarray(np.corrcoef(np.abs(own)), dtype=np.float64)
    m = c.shape[0]
    return float((np.sum(c) - np.trace(c)) / (m * (m - 1)))


def both(x: F) -> tuple[float, float]:
    return so.width(so.gaussianise(x)), so.width(x)


def window_rows(task: Task) -> dict[str, Any]:
    """Widths of one calendar window: per contract (series and own part) and of the factor."""
    period, k, names, x = task
    z = standardise(x)
    factor, own, r2 = decompose(z)
    fg, fr = both(factor)
    rows = []
    for i, name in enumerate(names):
        zg, zr = both(z[i])
        eg, er = both(own[i])
        rows.append({"contract": name, "series_gauss": zg, "series_raw": zr, "own_gauss": eg, "own_raw": er,
                     "r2": float(r2[i])})  # fmt: skip
    return {"period": period, "window": k, "contracts": len(names), "factor_gauss": fg, "factor_raw": fr,
            "abs_correlation": abs_correlation(own), "rows": rows}  # fmt: skip


def real_tasks(files: Sequence[Path], window: int) -> list[Task]:
    """One task per calendar window that at least MIN_CONTRACTS contracts have whole."""
    series: dict[str, F] = {}
    starts: dict[str, dict[str, dict[int, int]]] = {}
    for path in files:
        t, logc = it.bars(path, 5)
        r, ok = it.returns(t, logc, so.STEP_MS)
        scale = so.rhythm(t, r, ok, so.PERIODS["explore"][1])
        series[path.stem] = r / scale[so.week_slot(t)]
        starts[path.stem] = {
            name: so.window_starts(t, ok, r, period, window) for name, period in so.PERIODS.items()
        }
    out: list[Task] = []
    for period in so.PERIODS:
        ks = sorted({k for per in starts.values() for k in per[period]})
        for k in ks:
            names = tuple(name for name in series if k in starts[name][period])
            if len(names) >= MIN_CONTRACTS:
                x = np.stack([series[n][starts[n][period][k] : starts[n][period][k] + window] for n in names])
                out.append((period, k, names, x))
    return out


def planted_market(rng: np.random.Generator, window: int, common: float, own: float) -> F:
    """PLANTED_CONTRACTS series sqrt(rho) c + sqrt(1 - rho) u_i, c and the u_i independent cascades with
    the shares `common` and `own` (0.5 is noise)."""
    c = ca.returns(rng, window, common)
    u = np.stack([ca.returns(rng, window, own) for _ in range(PLANTED_CONTRACTS)])
    return np.asarray(np.sqrt(PLANTED_RHO) * c[None, :] + np.sqrt(1.0 - PLANTED_RHO) * u, dtype=np.float64)


def planted_tasks(seed: int, window: int, windows: int) -> list[Task]:
    names = tuple(f"S{i}" for i in range(PLANTED_CONTRACTS))
    out: list[Task] = []
    for j, (case, (common, own)) in enumerate(PLANTED.items()):
        for k in range(windows):
            rng = np.random.default_rng([seed, 3, j, k])
            out.append((f"planted_{case}", k, names, planted_market(rng, window, common, own)))
    return out


def compute(todo: list[Task], workers: int) -> list[dict[str, Any]]:
    if workers <= 1:
        return [window_rows(t) for t in todo]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(window_rows, todo))


def median_interval(values: F, boots: int, rng: np.random.Generator) -> dict[str, float]:
    draws = np.median(values[rng.integers(0, len(values), (boots, len(values)))], axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"median": float(np.median(values)), "lo": float(lo), "hi": float(hi)}


def analyse(
    wins: list[dict[str, Any]],
    period: str,
    top: float,
    grid: Sequence[float],
    medians: F,
    boots: int,
    seed: int,
) -> dict[str, Any]:
    """The medians, the three differences of the rule and the reported extras of one period or case."""
    sel = [w for w in wins if w["period"] == period]
    if not sel:
        raise ValueError(f"no calendar window with {MIN_CONTRACTS} whole contracts in {period}")
    rng = np.random.default_rng([seed, 11, sum(map(ord, period))])
    factor = np.array([w["factor_gauss"] for w in sel])
    own_by_window = np.array([np.median([r["own_gauss"] for r in w["rows"]]) for w in sel])
    rows = [(w["window"], r) for w in sel for r in w["rows"]]
    cl = np.array([k for k, _ in rows], dtype=np.int64)
    series = np.array([r["series_gauss"] for _, r in rows])
    own = np.array([r["own_gauss"] for _, r in rows])
    med = {
        "series": float(np.median(series)),
        "own": float(np.median(own)),
        "factor": float(np.median(factor)),
    }
    return {
        "calendar_windows": len(sel),
        "rows": len(rows),
        "median_gauss": med,
        "median_raw": {
            "series": float(np.median([r["series_raw"] for _, r in rows])),
            "own": float(np.median([r["own_raw"] for _, r in rows])),
            "factor": float(np.median([w["factor_raw"] for w in sel])),
        },
        "as_share": {name: float(cb.invert(v, grid, medians)[0]) for name, v in med.items()},
        "F1_factor_minus_own": median_interval(factor - own_by_window, boots, rng),
        "F2_own_above_noise": float(np.mean(own > top)),
        "F3_series_minus_own": so.clustered_median(series - own, cl, boots, rng),
        "factor_above_noise": float(np.mean(factor > top)),
        "median_r2": float(np.median([r["r2"] for _, r in rows])),
        "median_abs_correlation": float(np.median([w["abs_correlation"] for w in sel])),
    }


def planted_check(res: dict[str, Any], top: float) -> dict[str, Any]:
    """Whether the decomposition finds what was planted in A, B and C."""
    want = {"A": (True, False), "B": (False, True), "C": (True, True)}
    out: dict[str, Any] = {}
    for case, (factor_wide, own_wide) in want.items():
        med = res[f"planted_{case}"]["median_gauss"]
        out[case] = bool((med["factor"] > top) == factor_wide and (med["own"] > top) == own_wide)
    out["holds"] = all(out.values())
    return out


def decide(res: dict[str, Any], planted: dict[str, Any]) -> dict[str, Any]:
    """The registered rule."""
    periods = list(so.PERIODS)
    f1 = [res[p]["F1_factor_minus_own"] for p in periods]
    if all(d["lo"] > 0 for d in f1):
        wider = "factor"
    elif all(d["hi"] < 0 for d in f1):
        wider = "own part"
    else:
        wider = None
    return {
        "planted_check_holds": planted["holds"],
        "F1_wider": wider,
        "F2_own_part_multifractal": all(res[p]["F2_own_above_noise"] >= 0.5 for p in periods),
        "F3_market_out_narrows": all(res[p]["F3_series_minus_own"]["lo"] > 0 for p in periods),
        "interpreted": bool(planted["holds"]),
    }


def compact(res: dict[str, Any]) -> str:
    lines = []
    for name, a in res["results"].items():
        g, s = a["median_gauss"], a["as_share"]
        lines.append(f"{name}: {a['calendar_windows']} calendar windows, {a['rows']} rows")
        lines.append(
            f"  gauss medians: series {g['series']:.3f}, own {g['own']:.3f}, factor {g['factor']:.3f}"
            f" (as shares {s['series']:.3f}, {s['own']:.3f}, {s['factor']:.3f})"
        )
        f1, f3 = a["F1_factor_minus_own"], a["F3_series_minus_own"]
        above = f"{a['F2_own_above_noise']:.2f}; factor above noise: {a['factor_above_noise']:.2f}"
        lines += [
            f"  F1 factor - own: {f1['median']:+.3f} ({f1['lo']:+.3f}..{f1['hi']:+.3f})",
            "  F2 own above noise: " + above,
            f"  F3 series - own: {f3['median']:+.3f} ({f3['lo']:+.3f}..{f3['hi']:+.3f})",
            f"  median R^2 {a['median_r2']:.3f}; correlation of |own| {a['median_abs_correlation']:.3f}",
        ]
    lines.append("planted: " + json.dumps(res["planted_check"]))
    lines.append("decision: " + json.dumps(res["decision"]))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="The market's part and a contract's own part of the width.")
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
    top = float(cal["table"]["binomial/0.50"]["gauss"]["q975"])
    grid = [float(v) for v in cal["config"]["shares"]]
    medians = np.asarray(cal["curve"]["binomial"], dtype=np.float64)
    todo = real_tasks(files, a.window) + planted_tasks(a.seed, a.window, a.planted_windows)
    wins = compute(todo, a.workers)
    names = [*so.PERIODS, *(f"planted_{c}" for c in PLANTED)]
    results = {n: analyse(wins, n, top, grid, medians, a.boots, a.seed) for n in names}
    planted = planted_check(results, top)
    res = {
        "config": {"window": a.window, "boots": a.boots, "seed": a.seed, "min_contracts": MIN_CONTRACTS,
                   "contracts": [f.stem for f in files], "noise_top": top, "calibration": a.calibration,
                   "planted_windows": a.planted_windows},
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
