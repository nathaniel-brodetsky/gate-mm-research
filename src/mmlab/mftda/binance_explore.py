"""Target 2 of docs/mftda-plan.md, exploration on the development months (2020-01 to 2025-12).

Does the framework vector of the trailing window see a coming drawdown better than simple statistics?

- `features` (slow, cached): for every symbol of universe B-001 and every day at 00:00 UTC, the trailing
  window of 256 log returns of 4h bars (43 days) and of 1d bars (256 days), built from the hourly
  klines; only windows of 257 consecutive complete bars are used. Per window: the 11 statistics of
  target 1, two more risk statistics (EWMA volatility, lambda 0.94; the gap of the log close to the
  window's mean log close), and the 16 framework features. The labels: the deepest fall of the hourly
  lows below the decision close over the next 1 and 7 days (only with every hour present).
- `explore` (fast): for each bar size and cell (horizon, fall), a logistic model on the 13 statistics
  against the 13 statistics plus the framework, fitted walk-forward by calendar year (fit on every
  earlier decision whose label window ends before the year, test on the year, 2021-2025), pooled over
  symbols. AUC, Brier score, log loss; the gain in log loss with a bootstrap over calendar months (all
  symbols of a month together, since falls come market-wide), a null control with noise columns.

Nothing here opens 2026: the cached features stop at the last development decision.

Usage:
    python -m mmlab.mftda.binance_explore features configs/universe_B001.json data/processed/B001_1h \
        data/interim/mftda_B001_features.parquet --workers 6
    python -m mmlab.mftda.binance_explore explore data/interim/mftda_B001_features.parquet \
        --out results/mftda/binance_explore.json
    python -m mmlab.mftda.binance_explore detail data/interim/mftda_B001_features.parquet \
        --out results/mftda/binance_detail.json

`detail` asks where the framework stands: alone against the 13 statistics, both against a constant
forecast (the training event share), and the combination over a grid of ridge penalties.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from mmlab.mftda import features as ft
from mmlab.mftda import lab
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
Ints = NDArray[np.int64]

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
BARS: dict[str, int] = {"4h": 4, "1d": 24}  # hours per bar
WINDOW = 256
EWMA_LAMBDA = 0.94
HORIZONS_DAYS = (1, 7)
CELLS: tuple[tuple[int, float], ...] = ((1, 0.05), (7, 0.10), (7, 0.20))
TEST_YEARS = (2021, 2022, 2023, 2024, 2025)
DEV_END_MS = 1767225600000  # 2026-01-01T00:00Z: no decision, and no label hour, from here on
EXTRA = ("ewma_vol", "ma_gap")
BASE_COLS = tuple(f"b_{c}" for c in (*ft.BASELINE, *EXTRA))
FRAME_COLS = tuple(f"f_{c}" for c in ft.FRAMEWORK)
LEVEL = 1.0 - 0.05 / 7
BOOTS = 2000
L2 = 1e-3
L2_GRID = (1e-3, 1e-1, 1.0, 10.0)  # detail: the registered ridge first
SEED = 20261206


def hourly(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path, columns=["open_time", "open", "high", "low", "close"]).sort("open_time")


def bars(h: pl.DataFrame, hours: int) -> pl.DataFrame:
    """Bars of `hours` hours aligned to 00:00 UTC; `complete` when every hour is present."""
    span = hours * HOUR_MS
    return (
        h.with_columns((pl.col("open_time") // span * span).alias("start"))
        .group_by("start")
        .agg(
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.len().alias("n"),
        )
        .sort("start")
        .with_columns((pl.col("n") == hours).alias("complete"), (pl.col("start") + span).alias("end"))
    )


def ewma_vol(r: F, lam: float = EWMA_LAMBDA) -> float:
    """sqrt of the EWMA of squared returns, started at the mean square of the first 20."""
    v = float(np.mean(r[:20] ** 2))
    for x in r:
        v = lam * v + (1.0 - lam) * float(x) * float(x)
    return math.sqrt(v)


def windows(b: pl.DataFrame, window: int = WINDOW, end_ms: int = DEV_END_MS) -> tuple[Ints, F]:
    """Decision times (bar ends at 00:00 UTC, before end_ms) and their windows of `window` + 1 log closes."""
    start = b["start"].to_numpy()
    end = b["end"].to_numpy()
    close = np.log(b["close"].to_numpy())
    ok = b["complete"].to_numpy()
    span = int(end[0] - start[0]) if len(b) else 0
    times, rows = [], []
    for i in range(window, len(b)):
        if end[i] % DAY_MS or end[i] >= end_ms:
            continue
        j = i - window
        if not ok[j : i + 1].all() or end[i] - end[j] != window * span:
            continue  # a missing or incomplete bar inside the window
        times.append(int(end[i]))
        rows.append(close[j : i + 1])
    return np.asarray(times, dtype=np.int64), np.asarray(rows, dtype=np.float64).reshape(
        len(rows), window + 1
    )


def drawdowns(h: pl.DataFrame, times: Ints, days: int, end_ms: int = DEV_END_MS) -> F:
    """min(low over the next `days` days) / decision close - 1; NaN without every hour or past end_ms."""
    t = h["open_time"].to_numpy()
    low = h["low"].to_numpy()
    close = h["close"].to_numpy()
    out = np.full(len(times), np.nan)
    n = days * 24
    for k, d in enumerate(times):
        i = int(np.searchsorted(t, d))  # first hour of the horizon
        if i == 0 or t[i - 1] != d - HOUR_MS or i + n > len(t) or d + days * DAY_MS > end_ms:
            continue
        if t[i] != d or t[i + n - 1] != d + (n - 1) * HOUR_MS:
            continue
        out[k] = float(np.min(low[i : i + n]) / close[i - 1] - 1.0)
    return out


def _window_row(logc: F) -> list[float]:
    """The 13 statistics and the 16 framework features; NaN for a window with a flat stretch."""
    r = np.diff(logc)
    if np.sum(r == 0) > len(r) // 10:  # stale prices (a halted or dying contract): MF-DFA breaks on them
        return [math.nan] * (len(BASE_COLS) + len(FRAME_COLS))
    with np.errstate(divide="ignore", invalid="ignore"):
        row = [*ft.baseline(r), ewma_vol(r), float(logc[-1] - np.mean(logc)), *ft.framework(r)]
    return row


def symbol_features(task: tuple[str, Path, str, int]) -> pl.DataFrame:
    symbol, path, bar, window = task
    h = hourly(path)
    times, logc = windows(bars(h, BARS[bar]), window)
    rows = [_window_row(w) for w in logc]
    x = np.asarray(rows, dtype=np.float64).reshape(len(rows), len(BASE_COLS) + len(FRAME_COLS))
    data: dict[str, Any] = {"symbol": [symbol] * len(times), "bar": [bar] * len(times), "t_ms": times}
    for c, col in enumerate((*BASE_COLS, *FRAME_COLS)):
        data[col] = x[:, c]
    for days in HORIZONS_DAYS:
        data[f"dd_{days}d"] = drawdowns(h, times, days)
    return pl.DataFrame(data)


def build_features(
    symbols: Sequence[str], processed: Path, workers: int, window: int = WINDOW
) -> pl.DataFrame:
    tasks = [(s, processed / f"{s}.parquet", bar, window) for s in symbols for bar in BARS]
    if workers <= 1:
        parts = [symbol_features(t) for t in tasks]
    else:
        # spawn, not fork: polars runs its own threads, and a forked child can deadlock on their locks
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            parts = list(ex.map(symbol_features, tasks))
    full = [p for p in parts if p.height]
    return pl.concat(full, how="vertical") if full else empty_features()


def empty_features() -> pl.DataFrame:
    schema: dict[str, Any] = {"symbol": pl.String, "bar": pl.String, "t_ms": pl.Int64}
    schema |= {c: pl.Float64 for c in (*BASE_COLS, *FRAME_COLS)}
    schema |= {f"dd_{d}d": pl.Float64 for d in HORIZONS_DAYS}
    return pl.DataFrame(schema=schema)


def year_start_ms(year: int) -> int:
    return int(np.datetime64(f"{year}-01-01", "ms").astype(np.int64))


def walk_forward(
    t: Ints, x: F, y: Ints, days: int, years: Sequence[int] = TEST_YEARS, l2: float = L2
) -> tuple[F, NDArray[np.bool_]]:
    """Out-of-sample probability of y = 1 for every decision in the test years; mask of those decisions."""
    p = np.full(len(t), np.nan)
    for year in years:
        lo, hi = year_start_ms(year), year_start_ms(year + 1)
        test = (t >= lo) & (t < hi)
        train = t + days * DAY_MS <= lo  # the label window ends before the test year
        if not test.any() or len(np.unique(y[train])) < 2:
            continue
        model = lab.fit_softmax(x[train], y[train], 2, l2)
        p[test] = lab.predict(model, x[test])[:, 1]
    return p, ~np.isnan(p)


def month_of(t: Ints) -> Ints:
    """Calendar month (UTC) of each time, as months since 1970-01."""
    return np.asarray(np.asarray(t, dtype="datetime64[ms]").astype("datetime64[M]").astype(np.int64))


def year_of(t: Ints) -> Ints:
    return np.asarray(np.asarray(t, dtype="datetime64[ms]").astype("datetime64[Y]").astype(np.int64) + 1970)


def month_bootstrap(d: F, months: Ints, boots: int, seed: int, level: float = LEVEL) -> dict[str, float]:
    """Mean of d with a percentile interval from resampling whole months (all symbols of a month)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(months, return_inverse=True)
    sums = np.bincount(inv, weights=d, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    draws = np.empty(boots)
    for b in range(boots):
        k = rng.integers(0, len(uniq), len(uniq))
        draws[b] = float(np.sum(sums[k]) / np.sum(counts[k]))
    lo, hi = np.quantile(draws, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {
        "gain": float(np.mean(d)),
        "lo": float(lo),
        "hi": float(hi),
        "p_not_positive": float(np.mean(draws <= 0)),
    }


def _losses(p: F, y: Ints) -> tuple[F, F]:
    q = np.clip(p, 1e-12, 1 - 1e-12)
    yf = y.astype(np.float64)
    return -(yf * np.log(q) + (1 - yf) * np.log(1 - q)), (p - yf) ** 2


def cell_data(df: pl.DataFrame, bar: str, days: int, fall: float) -> tuple[Ints, Ints, F, F, int]:
    """Decision times, events, statistics, framework features, and the count of non-finite rows dropped."""
    sub = df.filter((pl.col("bar") == bar) & pl.col(f"dd_{days}d").is_not_nan()).sort(["t_ms", "symbol"])
    xb = sub.select(BASE_COLS).to_numpy()
    xf = sub.select(FRAME_COLS).to_numpy()
    finite = np.isfinite(xb).all(axis=1) & np.isfinite(xf).all(axis=1)
    sub, xb, xf = sub.filter(pl.Series(finite)), xb[finite], xf[finite]
    t = sub["t_ms"].to_numpy().astype(np.int64)
    y = (sub[f"dd_{days}d"].to_numpy() <= -fall).astype(np.int64)
    return t, y, xb, xf, int((~finite).sum())


def explore_cell(df: pl.DataFrame, bar: str, days: int, fall: float, boots: int, seed: int) -> dict[str, Any]:
    t, y, xb, xf, dropped = cell_data(df, bar, days, fall)
    noise = np.random.default_rng([seed, 99]).standard_normal(xf.shape)
    designs = {"baselines": xb, "framework": xf, "both": np.hstack([xb, xf]), "null": np.hstack([xb, noise])}
    probs: dict[str, F] = {}
    keep = np.ones(len(t), dtype=bool)
    for m, x in designs.items():
        probs[m], mask = walk_forward(t, x, y, days)
        keep &= mask
    yk, mk = y[keep], month_of(t[keep])
    if not keep.any():
        return {"decisions": 0, "dropped_not_finite": dropped, "events": 0, "base_rate": math.nan}
    out: dict[str, Any] = {
        "decisions": int(keep.sum()),
        "dropped_not_finite": dropped,
        "events": int(yk.sum()),
        "base_rate": float(yk.mean()) if len(yk) else math.nan,
    }
    ll = {}
    for m, p in probs.items():
        ll[m], brier = _losses(p[keep], yk)
        out[m] = {"auc": auc(p[keep], yk), "log_loss": float(np.mean(ll[m])), "brier": float(np.mean(brier))}
    out["gain"] = month_bootstrap(ll["baselines"] - ll["both"], mk, boots, seed + 1)
    out["null_gain"] = month_bootstrap(ll["baselines"] - ll["null"], mk, boots, seed + 2)
    years = year_of(t[keep])
    out["gain_by_year"] = {
        str(yr): float(np.mean((ll["baselines"] - ll["both"])[years == yr])) for yr in np.unique(years)
    }
    return out


def _scores(p: F, y: Ints) -> dict[str, float]:
    ll, brier = _losses(p, y)
    return {"log_loss": float(np.mean(ll)), "brier": float(np.mean(brier)), "auc": auc(p, y)}


def detail_cell(df: pl.DataFrame, bar: str, days: int, fall: float, boots: int, seed: int) -> dict[str, Any]:
    """Where does the framework stand? Against the statistics alone, a constant forecast, and over ridges.

    The constant forecast is the event share of the training decisions of each walk-forward year (a
    model with an intercept only). Every model is scored on the same decisions.
    """
    t, y, xb, xf, dropped = cell_data(df, bar, days, fall)
    sets = {"baselines": xb, "framework": xf, "both": np.hstack([xb, xf])}
    probs: dict[tuple[str, float], F] = {}
    keep = np.ones(len(t), dtype=bool)
    for l2 in L2_GRID:
        for m, x in sets.items():
            probs[m, l2], mask = walk_forward(t, x, y, days, l2=l2)
            keep &= mask
    clim, mask = walk_forward(t, np.empty((len(t), 0)), y, days)
    keep &= mask
    out: dict[str, Any] = {"decisions": int(keep.sum()), "dropped_not_finite": dropped}
    if not keep.any():
        return out
    yk, mk = y[keep], month_of(t[keep])
    out |= {"events": int(yk.sum()), "base_rate": float(yk.mean()), "climatology": _scores(clim[keep], yk)}
    out["ridge"] = {str(l2): {m: _scores(probs[m, l2][keep], yk) for m in sets} for l2 in L2_GRID}
    ll = {key: _losses(p[keep], yk)[0] for key, p in probs.items()}
    llc = _losses(clim[keep], yk)[0]
    reg = L2_GRID[0]
    out["framework_vs_baselines"] = month_bootstrap(
        ll["baselines", reg] - ll["framework", reg], mk, boots, seed + 1
    )
    out["baselines_vs_climatology"] = month_bootstrap(llc - ll["baselines", reg], mk, boots, seed + 2)
    out["framework_vs_climatology"] = month_bootstrap(llc - ll["framework", reg], mk, boots, seed + 3)
    out["both_vs_baselines_by_ridge"] = {
        str(l2): month_bootstrap(ll["baselines", l2] - ll["both", l2], mk, boots, seed + 4 + i)
        for i, l2 in enumerate(L2_GRID)
    }
    return out


def detail(df: pl.DataFrame, boots: int = BOOTS, seed: int = SEED) -> dict[str, Any]:
    if df.height and int(df["t_ms"].to_numpy().max()) >= DEV_END_MS:
        raise ValueError("the features reach into the holdout")
    res: dict[str, Any] = {"symbols": int(df["symbol"].n_unique()), "l2_grid": list(L2_GRID), "cells": {}}
    for bar in BARS:
        for days, fall in CELLS:
            res["cells"][f"{bar} {days}d {fall:.0%}"] = detail_cell(df, bar, days, fall, boots, seed)
    return res


def compact_detail(res: dict[str, Any]) -> str:
    def iv(g: dict[str, float]) -> str:
        return f"{g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]"

    lines = [
        f"{res['symbols']} symbols; log loss (lower is better); intervals {LEVEL:.4f}, over calendar months"
    ]
    for key, c in res["cells"].items():
        if not c["decisions"]:
            lines.append(f"{key}: no out-of-sample decisions")
            continue
        const = c["climatology"]["log_loss"]
        lines.append(f"{key}: n {c['decisions']}, events {c['base_rate']:.1%}, constant {const:.4f}")
        for l2, r in c["ridge"].items():
            cells = "  ".join(f"{m} {r[m]['log_loss']:.4f} (AUC {r[m]['auc']:.3f})" for m in r)
            lines.append(f"  L2 {float(l2):<6g} {cells}")
        lines.append(f"  framework - statistics      {iv(c['framework_vs_baselines'])}")
        lines.append(f"  statistics - constant       {iv(c['baselines_vs_climatology'])}")
        lines.append(f"  framework - constant        {iv(c['framework_vs_climatology'])}")
        best = max(c["both_vs_baselines_by_ridge"].items(), key=lambda kv: kv[1]["gain"])
        lines.append(f"  both - statistics, best L2 {float(best[0]):g}: {iv(best[1])}")
    return "\n".join(lines)


def explore(df: pl.DataFrame, boots: int = BOOTS, seed: int = SEED) -> dict[str, Any]:
    if df.height and int(df["t_ms"].to_numpy().max()) >= DEV_END_MS:
        raise ValueError("the features reach into the holdout")
    res: dict[str, Any] = {"symbols": int(df["symbol"].n_unique()), "cells": {}}
    for bar in BARS:
        for days, fall in CELLS:
            key = f"{bar} {days}d {fall:.0%}"
            res["cells"][key] = explore_cell(df, bar, days, fall, boots, seed)
    return res


def compact(res: dict[str, Any]) -> str:
    lines = [f"{res['symbols']} symbols; walk-forward {TEST_YEARS[0]}-{TEST_YEARS[-1]}; interval {LEVEL:.4f}"]
    lines.append(
        "cell            n      events  AUC base  AUC fw   AUC both  gain (log loss)               null"
    )
    for key, c in res["cells"].items():
        if not c["decisions"]:
            lines.append(f"{key:<14} no out-of-sample decisions")
            continue
        g, nl = c["gain"], c["null_gain"]
        aucs = f"{c['baselines']['auc']:.3f}     {c['framework']['auc']:.3f}  {c['both']['auc']:.3f}"
        gain = f"{g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]"
        lines.append(
            f"{key:<14} {c['decisions']:>6} {c['base_rate']:>7.1%}   {aucs}     {gain}  {nl['gain']:+.4f}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MF-TDA target 2 exploration on Binance B-001 (2020-2025).")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("universe")
    f.add_argument("processed")
    f.add_argument("out")
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--window", type=int, default=WINDOW)
    for name in ("explore", "detail"):
        e = sub.add_parser(name)
        e.add_argument("features")
        e.add_argument("--boots", type=int, default=BOOTS)
        e.add_argument("--out")
    a = p.parse_args(argv)
    if a.cmd == "features":
        symbols = json.loads(Path(a.universe).read_text())["symbols"]
        df = build_features(symbols, Path(a.processed), a.workers, a.window)
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part")
        df.write_parquet(tmp)
        tmp.replace(out)  # a killed run leaves no half-written cache behind
        print(f"{df.height} windows of {df['symbol'].n_unique()} symbols -> {out}")
        return 0
    df = pl.read_parquet(a.features)
    res = explore(df, a.boots) if a.cmd == "explore" else detail(df, a.boots)
    if a.out:
        path = Path(a.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=1) + "\n")
    print(compact(res) if a.cmd == "explore" else compact_detail(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
