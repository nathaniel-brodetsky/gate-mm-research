"""The spot confirmation of docs/spot-plan.md.

- `windows` (step 2) reads the open times of the 5-minute spot bars of universe S-001 and nothing else:
  for each symbol the bars present, the breaks in the grid, and the calendar windows of 16,384 returns
  that have every bar. No price enters.
- `confirm` (step 3) scores the eleven registered predictions on the whole calendar windows. The windows,
  the statistics and the planted checks are those of `sources`, `factor` and `activity`, unchanged; the
  weekly rhythm is estimated on the spot period itself.

Usage:
    python -m mmlab.mftda.spot windows data/processed/S001_5m --out results/binance/S001_5m_windows.csv
    python -m mmlab.mftda.spot confirm data/processed/S001_5m --workers 24 \\
        --out results/mftda/spot_confirm.json
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from mmlab.mftda import activity as ac
from mmlab.mftda import factor as fa
from mmlab.mftda import intraday as it
from mmlab.mftda import sources as so

F = NDArray[np.float64]
Ints = NDArray[np.int64]

PERIOD: tuple[int, int] = (1527811200000, 1577836800000)  # 2018-06-01 to 2020-01-01
MIN_CONTRACTS = 6
MIN_CALENDAR = 4
SEED = 20261224
BOOTS = 2000
PLANTED_WINDOWS = 30
NAME = "spot"
P1_BAND = (0.16, 0.23)
P7_NEAR = 0.04
P8_MIN = 0.10
P11_BAND = (0.20, 0.60)
CORE = ("P1", "P2", "P3", "P4", "P5", "P6", "P8", "P9", "P10")
SourceTask = tuple[str, int, F, tuple[int, int, int]]


def whole_windows(t: Ints, period: tuple[int, int] = PERIOD, window: int = so.WINDOW) -> list[int]:
    """Numbers of the calendar windows (the grid of `sources.window_starts`: it starts one bar after the
    period) whose `window` bars, and the bar before them, are all present."""
    start, end = period
    out: list[int] = []
    k = 0
    while True:
        first = start + so.STEP_MS * (1 + k * window)
        last = first + so.STEP_MS * (window - 1)
        if last >= end:
            return out
        i = int(np.searchsorted(t, first - so.STEP_MS))
        j = i + window
        if j < len(t) and t[i] == first - so.STEP_MS and t[j] == last:
            out.append(k)
        k += 1


def breaks(t: Ints) -> list[tuple[int, int]]:
    """(open time of the last bar before a break, bars missing) for each break in the grid."""
    d = np.diff(t)
    at = np.flatnonzero(d != so.STEP_MS)
    return [(int(t[i]), int(d[i] // so.STEP_MS - 1)) for i in at]


def report(
    files: Sequence[Path], period: tuple[int, int] = PERIOD, window: int = so.WINDOW
) -> list[dict[str, Any]]:
    rows = []
    for path in files:
        t = pl.read_parquet(path, columns=["open_time"])["open_time"].to_numpy().astype(np.int64)
        t = t[(t >= period[0]) & (t < period[1])]
        if np.any(np.diff(t) <= 0):
            raise ValueError(f"{path.name}: open times are not strictly increasing")
        b = breaks(t)
        rows.append({
            "symbol": path.stem,
            "bars": len(t),
            "breaks": len(b),
            "missing_bars": sum(n for _, n in b),
            "whole_windows": " ".join(map(str, whole_windows(t, period, window))),
        })  # fmt: skip
    return rows


def load(path: Path, period: tuple[int, int], window: int) -> tuple[F, dict[int, int]]:
    """The returns of the period divided by the symbol's weekly rhythm over the period, and the index of
    the first return of each whole calendar window (`sources.window_starts`, unchanged)."""
    t, logc = it.bars(path, 5)
    keep = (t >= period[0]) & (t < period[1])
    t, logc = t[keep], logc[keep]
    r, ok = it.returns(t, logc, so.STEP_MS)
    scale = so.rhythm(t, r, ok, period[1])
    return r / scale[so.week_slot(t)], so.window_starts(t, ok, r, period, window)


def source_row(task: SourceTask) -> dict[str, Any]:
    name, key, x, seed = task
    return {"contract": name, "window": key, **so.widths(x, np.random.default_rng(seed))}


def tasks(
    files: Sequence[Path], period: tuple[int, int], window: int, seed: int
) -> tuple[list[SourceTask], list[fa.Task]]:
    """One source task per symbol and whole calendar window; one market task per calendar window that at
    least MIN_CONTRACTS symbols have whole."""
    series: dict[str, F] = {}
    starts: dict[str, dict[int, int]] = {}
    for path in files:
        series[path.stem], starts[path.stem] = load(path, period, window)
    single: list[SourceTask] = []
    for i, (name, own) in enumerate(starts.items()):
        for n, (key, a) in enumerate(sorted(own.items())):
            single.append((name, key, series[name][a : a + window], (seed, i, n)))
    market: list[fa.Task] = []
    for key in sorted({k for own in starts.values() for k in own}):
        names = tuple(n for n in series if key in starts[n])
        if len(names) >= MIN_CONTRACTS:
            x = np.stack([series[n][starts[n][key] : starts[n][key] + window] for n in names])
            market.append((NAME, key, names, x))
    return single, market


def run_all(fn: Any, todo: Sequence[Any], workers: int) -> list[dict[str, Any]]:
    if workers <= 1:
        return [fn(t) for t in todo]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(fn, todo))


def sources_summary(
    rows: list[dict[str, Any]], noise_mean: float, top: float, boots: int, seed: int
) -> dict[str, Any]:
    """The statistics of `sources.analyse` for one period, with the calibration's noise cell."""
    if not rows:
        raise ValueError("no whole window")
    cl = np.array([row["window"] for row in rows], dtype=np.int64)
    col = {kind: np.array([row[kind] for row in rows]) for kind in so.KINDS}
    rng = np.random.default_rng([seed, 7])
    diffs = {
        "temporal": col["real"] - col["shuffle"],
        "nonlinear": col["real"] - col["iaaft"],
        "tails": col["real"] - col["gauss"],
        "order_minus_distribution": (col["real"] - col["shuffle"]) - (col["shuffle"] - noise_mean),
    }
    return {
        "windows": len(rows),
        "calendar_windows": len(np.unique(cl)),
        "contracts": len({row["contract"] for row in rows}),
        "medians": {kind: float(np.median(v)) for kind, v in col.items()},
        "differences": {key: so.clustered_median(v, cl, boots, rng) for key, v in diffs.items()},
        "distribution_part": float(np.median(col["shuffle"]) - noise_mean),
        "shuffle_above_noise": float(np.mean(col["shuffle"] > top)),
    }


def score(
    src: dict[str, Any],
    fac: dict[str, Any] | None,
    act: dict[str, Any] | None,
    planted_f: bool,
    planted_a: bool,
) -> dict[str, Any]:
    """Pass (True), fail (False) or not scored (None, with the reason) for each prediction."""
    d = src["differences"]
    out: dict[str, Any] = {
        "P1": bool(P1_BAND[0] <= src["medians"]["gauss"] <= P1_BAND[1]),
        "P2": bool(d["temporal"]["lo"] > 0),
        "P3": bool(d["nonlinear"]["lo"] > 0),
        "P4": bool(d["tails"]["lo"] > 0),
        "P5": bool(d["order_minus_distribution"]["hi"] < 0),
    }
    why: dict[str, str] = {}
    if fac is None or not planted_f:
        reason = "not testable: too few calendar windows" if fac is None else "not interpreted: planted check"
        for p in ("P6", "P7", "P8"):
            out[p] = None
            why[p] = reason
    else:
        out["P6"] = bool(fac["F2_own_above_noise"] >= 0.5)
        out["P7"] = bool(abs(fac["F1_factor_minus_own"]["median"]) <= P7_NEAR)
        out["P8"] = bool(fac["median_abs_correlation"] >= P8_MIN)
    if act is None or not planted_a:
        reason = "not testable: too few calendar windows" if act is None else "not interpreted: planted check"
        for p in ("P9", "P10", "P11"):
            out[p] = None
            why[p] = reason
    else:
        out["P9"] = bool(act["A1_own_minus_after"]["lo"] > 0)
        out["P10"] = bool(act["A2_after_above_noise"] > ac.GONE_MAX)
        frac = act["removed_fraction"]
        out["P11"] = bool(frac is not None and P11_BAND[0] <= frac <= P11_BAND[1])
    core = [out[p] for p in CORE]
    if all(v is True for v in core):
        verdict = "confirmed on spot"
    elif any(v is False for v in core):
        verdict = "not confirmed: " + ", ".join(p for p in CORE if out[p] is False) + " failed"
    else:
        verdict = "not settled: " + ", ".join(p for p in CORE if out[p] is None) + " not scored"
    return {"predictions": out, "not_scored": why, "verdict": verdict}


def confirm(a: argparse.Namespace) -> dict[str, Any]:
    files = sorted(Path(a.data).glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet file in {a.data}")
    cal = json.loads(Path(a.calibration).read_text())
    if cal["config"]["window"] != a.window:
        raise SystemExit(f"the calibration is for windows of {cal['config']['window']} steps, not {a.window}")
    cell = cal["table"]["binomial/0.50"]["gauss"]
    top, noise_mean, noise_median = float(cell["q975"]), float(cell["mean"]), float(cell["median"])
    grid = [float(v) for v in cal["config"]["shares"]]
    curve = np.asarray(cal["curve"]["binomial"], dtype=np.float64)
    single, market = tasks(files, PERIOD, a.window, a.seed)
    rows = run_all(source_row, single, a.workers)
    src = sources_summary(rows, noise_mean, top, a.boots, a.seed)
    f_wins = run_all(
        fa.window_rows, market + fa.planted_tasks(a.seed, a.window, a.planted_windows), a.workers
    )
    a_wins = run_all(
        ac.window_rows, market + ac.planted_tasks(a.seed, a.window, a.planted_windows), a.workers
    )
    f_planted = {
        f"planted_{c}": fa.analyse(f_wins, f"planted_{c}", top, grid, curve, a.boots, a.seed)
        for c in fa.PLANTED
    }
    a_planted = {
        f"planted_{c}": ac.analyse(a_wins, f"planted_{c}", top, noise_median, a.boots, a.seed)
        for c in ac.CASES
    }
    f_check, a_check = fa.planted_check(f_planted, top), ac.planted_check(a_planted)
    enough = len(market) >= MIN_CALENDAR
    fac = fa.analyse(f_wins, NAME, top, grid, curve, a.boots, a.seed) if enough else None
    act = ac.analyse(a_wins, NAME, top, noise_median, a.boots, a.seed) if enough else None
    return {
        "config": {"window": a.window, "boots": a.boots, "seed": a.seed, "period": list(PERIOD),
                   "contracts": [f.stem for f in files], "noise_top": top, "noise_mean": noise_mean,
                   "noise_median": noise_median, "calibration": a.calibration,
                   "planted_windows": a.planted_windows, "market_windows": len(market)},
        "sources": src,
        "factor": fac,
        "activity": act,
        "planted": {"factor": {**f_planted, "check": f_check}, "activity": {**a_planted, "check": a_check}},
        "score": score(src, fac, act, f_check["holds"], a_check["holds"]),
        "rows": rows,
        "factor_windows": [w for w in f_wins if w["period"] == NAME],
        "activity_windows": [w for w in a_wins if w["period"] == NAME],
    }  # fmt: skip


def compact(res: dict[str, Any]) -> str:
    s = res["sources"]
    lines = [
        f"sources: {s['windows']} windows, {s['calendar_windows']} calendar, {s['contracts']} symbols",
        "  medians: " + ", ".join(f"{k} {v:.3f}" for k, v in s["medians"].items()),
    ]
    for key, d in s["differences"].items():
        lines.append(f"  {key}: {d['median']:+.3f} ({d['lo']:+.3f}..{d['hi']:+.3f})")
    lines.append(
        f"  distribution part {s['distribution_part']:+.3f};"
        f" shuffles above noise {s['shuffle_above_noise']:.2f}"
    )
    f, a = res["factor"], res["activity"]
    if f is not None and a is not None:
        g, f1 = f["median_gauss"], f["F1_factor_minus_own"]
        lines += [
            f"factor: {f['calendar_windows']} calendar windows, {f['rows']} rows",
            f"  gauss medians: series {g['series']:.3f}, own {g['own']:.3f}, factor {g['factor']:.3f}",
            f"  F1 factor - own: {f1['median']:+.3f} ({f1['lo']:+.3f}..{f1['hi']:+.3f})",
            f"  own above noise {f['F2_own_above_noise']:.2f}; R^2 {f['median_r2']:.3f};"
            f" correlation of |own| {f['median_abs_correlation']:.3f}",
        ]
        d = a["A1_own_minus_after"]
        removed = "n/a" if a["removed_fraction"] is None else f"{a['removed_fraction']:.2f}"
        lines += [
            f"activity: medians own {a['median_own']:.3f}, after {a['median_after']:.3f}; removed {removed}",
            f"  A1 own - after: {d['median']:+.3f} ({d['lo']:+.3f}..{d['hi']:+.3f})",
            f"  after above noise (A2) {a['A2_after_above_noise']:.2f}",
        ]
    p = res["planted"]
    lines.append(
        "planted: factor "
        + json.dumps(p["factor"]["check"])
        + "; activity "
        + json.dumps(p["activity"]["check"])
    )
    lines.append("predictions: " + json.dumps(res["score"]["predictions"]))
    if res["score"]["not_scored"]:
        lines.append("not scored: " + json.dumps(res["score"]["not_scored"]))
    lines.append("verdict: " + res["score"]["verdict"])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="The spot confirmation of docs/spot-plan.md.")
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("windows", help="which calendar windows are whole (timestamps only)")
    w.add_argument("data", help="directory of 5-minute parquet files, one per symbol")
    w.add_argument("--window", type=int, default=so.WINDOW)
    w.add_argument("--out", required=True)
    c = sub.add_parser("confirm", help="score the registered predictions")
    c.add_argument("data", help="directory of 5-minute parquet files, one per symbol")
    c.add_argument("--calibration", default="results/mftda/calibration.json")
    c.add_argument("--window", type=int, default=so.WINDOW)
    c.add_argument("--planted-windows", type=int, default=PLANTED_WINDOWS)
    c.add_argument("--boots", type=int, default=BOOTS)
    c.add_argument("--seed", type=int, default=SEED)
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--out")
    a = p.parse_args(argv)
    if a.cmd == "confirm":
        res = confirm(a)
        if a.out:
            path = Path(a.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=1) + "\n")
        print(compact(res))
        return 0
    files = sorted(Path(a.data).glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet file in {a.data}")
    rows = report(files, PERIOD, a.window)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(f"{r['symbol']:<10} bars {r['bars']}  breaks {r['breaks']}  missing {r['missing_bars']}"
              f"  whole windows: {r['whole_windows'] or '-'}")  # fmt: skip
    counts: dict[int, int] = {}
    for r in rows:
        for k in map(int, r["whole_windows"].split()):
            counts[k] = counts.get(k, 0) + 1
    grid = whole_windows(
        np.arange(PERIOD[0] - so.STEP_MS, PERIOD[1], so.STEP_MS, dtype=np.int64), PERIOD, a.window
    )
    print("symbols whole per calendar window: " + ", ".join(f"{k}: {counts.get(k, 0)}" for k in grid))
    usable = [k for k in grid if counts.get(k, 0) >= MIN_CONTRACTS]
    print(f"calendar windows with at least {MIN_CONTRACTS} whole symbols: {len(usable)} of {len(grid)}")
    print(f"whole windows in all: {sum(counts.values())}")
    one = pl.read_parquet(files[0], columns=["open_time"])["open_time"].to_numpy().astype(np.int64)
    for at, n in breaks(one[(one >= PERIOD[0]) & (one < PERIOD[1])]):
        print(f"  {files[0].stem} break after {np.datetime64(at, 'ms')}: {n} bars")
    return 0


if __name__ == "__main__":
    sys.exit(main())
