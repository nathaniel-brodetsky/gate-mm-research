"""The shape of the order book against market falls (docs/orderbook-plan.md, step 3).

For each of the 10 contracts and each good day (not in the bad-day list of step 2), the book of every
fifth minute is a point in band space: the share of the side's depth (out to 5%) that sits in each band,
1% wide, on the bid and on the ask, ten coordinates, each standardised over the day. The day's 288 points
form a cloud, and its Vietoris-Rips filtration gives H0 (the minimum spanning tree: how far apart the
book's states are) and H1 (loops: a book that cycles through its states and comes back).

Topology (7): H0 total, longest and entropy; H1 total, longest, count and entropy.
Baselines (7): the log notional within 1% of the price, and its change from its mean over the 7 days
before; the imbalance (bid - ask) / (bid + ask) within 1% and within 5%; the slope, log of the notional
within 5% over that within 1%; the volatility of 5-minute returns over the day and over 7 days.

Market (deciding): every decision at 00:00 UTC uses the day before; each feature is averaged over the
contracts with a good day (at least 8 of 10). Target: the equal-weight index of the 10 contracts (5-minute
closes, rebalanced every bar) falls X below its level within H days, (H, X) = (1 day, 5%), (7 days, 10%),
(7 days, 20%). Walk-forward over 2024 and 2025, ridge logistic regression with its penalty chosen on the
last fifth of the training decisions, as in the network study; gain = mean log-loss gain of baselines plus
topology over baselines, interval from resampling whole months at 1 - 0.05/3. A cell is a candidate if the
gain is at least 0.005 nats and its interval lies above zero.

Contracts (reported, not deciding): the same cells for each contract's own fall, from its own features,
pooled over the 10 contracts.

Version 2 (step 4, `--version 2`), after the faults of step 3 were seen: the bad days come from the
quality check's bar-range rule, which does not drop fast falls; the baselines hold no level that drifts
over the years (log notional within 1% against its mean over 7 and over 30 days, imbalances, the slope
against its 30-day mean, volatilities); the market and the contracts both decide, at 1 - 0.05/6; a
candidate must also beat a constant forecast of the training base rate; and each test reports the
smallest gain it could detect with 80% power.

Usage:
    python -m mmlab.mftda.orderbook data/processed/B001_bookdepth_1m data/processed/B001_5m \
        --bad-days results/binance/B001_bookdepth_bad_days.csv --out results/orderbook/dev.json \
        --features data/interim/orderbook_B001.parquet --workers 10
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
from statistics import NormalDist
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

from mmlab.mftda import binance_explore as be
from mmlab.mftda import lab
from mmlab.mftda import networks as nw
from mmlab.topology import persistence as ph
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]

DAY_MS = be.DAY_MS
FIVE_MS = 300_000
NODES = nw.NODES
BID = ("m1", "m2", "m3", "m4", "m5")
ASK = ("p1", "p2", "p3", "p4", "p5")
STEP_MIN = 5  # one book in every five minutes: 288 points a day
MIN_POINTS = 240
MIN_CONTRACTS = 8
CELLS = nw.CELLS
TEST_YEARS = (2024, 2025)
MIN_GAIN = 0.005
LEVEL = 1.0 - 0.05 / len(CELLS)
BOOTS = 2000
SEED = 20261221
BASE = ("depth1", "depth1_change", "imb1", "imb5", "slope", "vol_day", "vol_7d")
# Version 2 (step 4): no level that drifts over the years; the market and the contracts both decide.
BASE_V2 = ("depth1_change", "depth1_change30", "imb1", "imb5", "slope_change30", "vol_day", "vol_7d")
LEVEL_V2 = 1.0 - 0.05 / (2 * len(CELLS))
POWER_Z = 0.8416  # the normal quantile of 80% power, for the smallest gain each test could detect
TOPO = ("h0_total", "h0_max", "h0_entropy", "h1_total", "h1_max", "h1_count", "h1_entropy")
MODELS = ("base", "topo", "both")


# ---------------------------------------------------------------- features of one contract


def profile(book: pl.DataFrame) -> F:
    """Each row's share of the side's depth (out to 5%) in each 1% band: bid m1..m5, then ask p1..p5."""
    out = []
    for side in (BID, ASK):
        cum = book.select([f"d_{b}" for b in side]).to_numpy().astype(np.float64)
        inc = np.diff(np.hstack([np.zeros((len(cum), 1)), cum]), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out.append(inc / cum[:, -1:])
    return np.hstack(out)


def standardise(x: F) -> F:
    sd = x.std(axis=0)
    return np.asarray(
        np.where(sd > 0, (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0), 0.0), dtype=np.float64
    )


def topology(points: F) -> list[float]:
    """H0 (minimum spanning tree) and H1 (Rips, after edge collapse) of a cloud."""
    mst = minimum_spanning_tree(squareform(pdist(points))).tocoo()
    h0 = np.column_stack([np.zeros(len(mst.data)), mst.data]) if len(mst.data) else np.empty((0, 2))
    h1 = ph.rips_h1(points)
    return [
        ph.total(h0),
        ph.longest(h0),
        ph.entropy(h0),
        ph.total(h1),
        ph.longest(h1),
        float(len(h1)),
        ph.entropy(h1),
    ]


def day_rows(book: pl.DataFrame, closes: pl.DataFrame, bad: set[str]) -> pl.DataFrame:
    """One row per good day with at least MIN_POINTS books: the decision time (the next 00:00 UTC), the
    baselines (without the 7-day depth change) and the topology."""
    d_cols = [f"d_{b}" for b in BID + ASK]
    n_cols = [f"n_{b}" for b in BID + ASK]
    ok = pl.all_horizontal([pl.col(c).is_not_null() & (pl.col(c) > 0) for c in d_cols + n_cols])
    book = book.filter(ok).with_columns((pl.col("minute") // DAY_MS).alias("day_n"))
    c = closes.sort("open_time")
    ct = c["open_time"].to_numpy().astype(np.int64)
    lc = np.log(c["close"].to_numpy().astype(np.float64))
    r = np.r_[np.nan, np.diff(lc)]
    r[np.r_[False, np.diff(ct) != FIVE_MS]] = np.nan
    rows = []
    for (day_n,), g in book.group_by("day_n", maintain_order=True):
        day = int(day_n)
        name = np.datetime64(day, "D").astype(str)
        if name in bad:
            continue
        pts = g.filter(pl.col("minute") % (STEP_MIN * 60_000) == 0)
        if pts.height < MIN_POINTS:
            continue
        prof = profile(pts)
        if not np.isfinite(prof).all():
            continue
        n1 = (g["n_m1"] + g["n_p1"]).to_numpy()
        n5 = (g["n_m5"] + g["n_p5"]).to_numpy()
        lo, hi = day * DAY_MS, (day + 1) * DAY_MS
        in_day = r[(ct >= lo) & (ct < hi)]
        in_week = r[(ct >= lo - 6 * DAY_MS) & (ct < hi)]
        base = [
            float(np.mean(np.log(n1))),
            float(np.mean(((g["n_m1"] - g["n_p1"]) / (g["n_m1"] + g["n_p1"])).to_numpy())),
            float(np.mean(((g["n_m5"] - g["n_p5"]) / (g["n_m5"] + g["n_p5"])).to_numpy())),
            float(np.mean(np.log(n5 / n1))),
            float(np.nanstd(in_day)) if np.isfinite(in_day).sum() > 100 else math.nan,
            float(np.nanstd(in_week)) if np.isfinite(in_week).sum() > 700 else math.nan,
        ]
        rows.append([hi, day, *base, *topology(standardise(prof))])
    names = ["t_ms", "day_n", "depth1", "imb1", "imb5", "slope", "vol_day", "vol_7d", *TOPO]
    df = (
        pl.DataFrame(rows, schema=names, orient="row")
        if rows
        else pl.DataFrame(schema=dict.fromkeys(names, pl.Float64))
    )
    df = df.with_columns(pl.col("t_ms").cast(pl.Int64), pl.col("day_n").cast(pl.Int64))
    return depth_change(df)


def change(df: pl.DataFrame, col: str, days: int, name: str) -> pl.DataFrame:
    """col minus its mean over the good days among the `days` before (NaN if none)."""
    day = df["day_n"].to_numpy()
    val = df[col].to_numpy()
    pos = {int(d): i for i, d in enumerate(day)}
    out = np.full(len(day), np.nan)
    for i, d in enumerate(day):
        prev = [val[pos[k]] for k in range(int(d) - days, int(d)) if k in pos]
        if prev:
            out[i] = val[i] - float(np.mean(prev))
    return df.with_columns(pl.Series(name, out))


def depth_change(df: pl.DataFrame) -> pl.DataFrame:
    """depth1 against the 7 days before; for version 2 also depth1 and slope against the 30 days before."""
    df = change(df, "depth1", 7, "depth1_change")
    df = change(df, "depth1", 30, "depth1_change30")
    return change(df, "slope", 30, "slope_change30")


def contract_task(task: tuple[str, str, str, list[str]]) -> pl.DataFrame:
    symbol, books, fives, bad = task
    book = pl.read_parquet(Path(books) / f"{symbol}.parquet")
    closes = pl.read_parquet(Path(fives) / f"{symbol}.parquet", columns=["open_time", "close"])
    return day_rows(book, closes, set(bad)).with_columns(pl.lit(symbol).alias("symbol"))


# ---------------------------------------------------------------- labels


def index_returns(fives: Path, nodes: Sequence[str]) -> tuple[NDArray[np.int64], F, F]:
    """A 5-minute grid, every contract's log returns on it, and the equal-weight index's (NaN unless every
    contract has the bar)."""
    frames = [pl.read_parquet(fives / f"{s}.parquet", columns=["open_time", "close"]) for s in nodes]
    t0 = min(int(f["open_time"].to_numpy().min()) for f in frames)
    t1 = max(int(f["open_time"].to_numpy().max()) for f in frames)
    t = np.arange(t0, t1 + FIVE_MS, FIVE_MS, dtype=np.int64)
    c = np.full((len(t), len(nodes)), np.nan)
    for j, f in enumerate(frames):
        ft_ = f["open_time"].to_numpy().astype(np.int64)
        c[(ft_ - t0) // FIVE_MS, j] = np.log(f["close"].to_numpy())
    r = np.vstack([np.full((1, len(nodes)), np.nan), np.diff(c, axis=0)])
    full = np.isfinite(r).all(axis=1)
    idx = np.full(len(t), np.nan)
    idx[full] = np.log(np.mean(np.exp(r[full]), axis=1))
    return t, r, idx


def fall(series: F, t: NDArray[np.int64], at: int, days: int, x: float) -> float:
    """1 if the cumulative log return from bar `at` falls to log(1 - x) within `days` days, 0 if not, NaN
    if a bar is missing or the horizon runs past the data."""
    k = int((at - t[0]) // FIVE_MS)
    h = series[k : k + days * 288]
    if k < 0 or len(h) < days * 288 or not np.isfinite(h).all():
        return math.nan
    return float(np.min(np.cumsum(h)) <= math.log(1.0 - x))


# ---------------------------------------------------------------- models


def label_name(days: int, x: float) -> str:
    return nw.label_name(days, x)


def columns(model: str, version: int = 1) -> list[str]:
    base = list(BASE if version == 1 else BASE_V2)
    return {"base": base, "topo": list(TOPO), "both": [*base, *TOPO]}[model]


def detectable(gain: dict[str, float], level: float) -> float:
    """The smallest gain the test would find with 80% power: its standard error, read off the bootstrap
    interval, times the two normal quantiles."""
    z = NormalDist().inv_cdf(1 - (1 - level) / 2)
    return float((gain["hi"] - gain["lo"]) / (2 * z) * (z + POWER_Z))


def walk(
    df: pl.DataFrame, y_col: str, days: int, boots: int, seed: int, version: int = 1, level: float = LEVEL
) -> dict[str, Any]:
    sub = df.select("t_ms", *columns("both", version), y_col).drop_nulls().drop_nans().sort("t_ms")
    t = sub["t_ms"].to_numpy().astype(np.int64)
    y = sub[y_col].to_numpy().astype(np.int64)
    probs = {m: np.full(len(t), np.nan) for m in (*MODELS, "constant")}
    for year in TEST_YEARS:
        lo, hi = be.year_start_ms(year), be.year_start_ms(year + 1)
        test, train = (t >= lo) & (t < hi), t + days * DAY_MS <= lo
        if not test.any() or len(np.unique(y[train])) < 2:
            continue
        for m in MODELS:
            x = sub.select(columns(m, version)).to_numpy()
            probs[m][test] = nw.fit_predict(x[train], y[train], t[train], x[test], days)[0]
        probs["constant"][test] = float(y[train].mean())
    keep = np.isfinite(probs["base"])
    tk, yk = t[keep], y[keep]
    if not keep.any():
        return {"decisions": 0, "events": 0, "candidate": False}
    names = (*MODELS, "constant")
    losses = {m: lab.log_losses(np.column_stack([1 - probs[m][keep], probs[m][keep]]), yk) for m in names}
    d = losses["base"] - losses["both"]
    months = be.month_of(tk)
    gain = be.month_bootstrap(d, months, boots, seed, level)
    years = be.year_of(tk)
    beats_constant = bool(losses["both"].mean() < losses["constant"].mean())
    candidate = gain["gain"] >= MIN_GAIN and gain["lo"] > 0 and (version == 1 or beats_constant)
    return {
        "decisions": len(tk),
        "events": int(yk.sum()),
        "base_rate": float(yk.mean()),
        "models": {
            m: {
                "log_loss": float(losses[m].mean()),
                "auc": auc(probs[m][keep], yk) if m != "constant" else 0.5,
            }
            for m in names
        },
        "gain": gain,
        "detectable_gain": detectable(gain, level),
        "beats_constant": beats_constant,
        "topo_vs_base": be.month_bootstrap(losses["base"] - losses["topo"], months, boots, seed + 1, level),
        "gain_by_year": {int(yr): float(d[years == yr].mean()) for yr in np.unique(years)},
        "candidate": bool(candidate),
    }


# ---------------------------------------------------------------- run


def run(
    books: Path,
    fives: Path,
    bad_days: Path,
    workers: int,
    boots: int = BOOTS,
    nodes: Sequence[str] = NODES,
    version: int = 1,
) -> tuple[dict[str, Any], pl.DataFrame, pl.DataFrame]:
    bad = pl.read_csv(bad_days, schema_overrides={"day": pl.String})
    tasks = [(s, str(books), str(fives), bad.filter(pl.col("symbol") == s)["day"].to_list()) for s in nodes]
    if workers <= 1:
        parts = [contract_task(tk) for tk in tasks]
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            parts = list(ex.map(contract_task, tasks))
    per = pl.concat(parts, how="vertical")
    t, r, idx = index_returns(fives, nodes)
    col = {s: j for j, s in enumerate(nodes)}
    for days, x in CELLS:
        per = per.with_columns(
            pl.Series(
                label_name(days, x),
                [
                    fall(r[:, col[s]], t, int(at), days, x)
                    for s, at in zip(per["symbol"], per["t_ms"], strict=True)
                ],
            )
        )
    feats = list(dict.fromkeys([*BASE, *BASE_V2, *TOPO]))
    market = (
        per.group_by("t_ms")
        .agg(pl.len().alias("contracts"), *[pl.col(f).mean() for f in feats])
        .filter(pl.col("contracts") >= MIN_CONTRACTS)
        .sort("t_ms")
    )
    for days, x in CELLS:
        market = market.with_columns(
            pl.Series(label_name(days, x), [fall(idx, t, int(at), days, x) for at in market["t_ms"]])
        )
    level = LEVEL if version == 1 else LEVEL_V2
    res: dict[str, Any] = {
        "config": {
            "version": version,
            "nodes": list(nodes),
            "baselines": list(BASE if version == 1 else BASE_V2),
            "cells": [list(c) for c in CELLS],
            "test_years": list(TEST_YEARS),
            "level": level,
            "min_gain": MIN_GAIN,
            "seed": SEED,
        },
        "contract_days": per.height,
        "bad_days_listed": bad.height,
        "market_days": market.height,
        "market": {},
        "contracts": {},
    }
    for k, (days, x) in enumerate(CELLS):
        name = label_name(days, x)
        res["market"][name] = walk(market, name, days, boots, SEED + k, version, level)
        res["contracts"][name] = walk(per, name, days, boots, SEED + 100 + k, version, level)
    res["candidates"] = [f"market {n}" for n, v in res["market"].items() if v["candidate"]]
    if version == 2:  # in version 2 the contracts decide too
        res["candidates"] += [f"contracts {n}" for n, v in res["contracts"].items() if v["candidate"]]
    return res, per, market


def compact(res: dict[str, Any]) -> str:
    lines = [f"contract-days {res['contract_days']}, market days {res['market_days']}"]
    for part in ("market", "contracts"):
        for name, v in res[part].items():
            if not v["decisions"]:
                lines.append(f"{part:<9} {name}: no decisions")
                continue
            m, g, tg = v["models"], v["gain"], v["topo_vs_base"]
            lines.append(
                f"{part:<9} {name:<9} n {v['decisions']:>5} events {v['events']:>4} ({v['base_rate']:.3f})  "
                f"auc base {m['base']['auc']:.3f} both {m['both']['auc']:.3f} topo {m['topo']['auc']:.3f}  "
                f"gain {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]  topo-base {tg['gain']:+.4f}"
            )
            lines.append(
                "    by year: "
                + ", ".join(f"{y} {d:+.4f}" for y, d in v["gain_by_year"].items())
                + f"  | constant {m['constant']['log_loss']:.4f} both {m['both']['log_loss']:.4f}"
                + f"  | detectable {v['detectable_gain']:.4f}"
            )
    lines.append(f"candidates: {', '.join(res['candidates']) or 'none'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="The order book's shape against market falls.")
    p.add_argument("books", help="data/processed/B001_bookdepth_1m")
    p.add_argument("fives", help="data/processed/B001_5m")
    p.add_argument("--bad-days", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--features", help="parquet of the per-contract daily rows")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--boots", type=int, default=BOOTS)
    p.add_argument("--nodes", default=",".join(NODES))
    p.add_argument("--version", type=int, default=1, choices=[1, 2])
    a = p.parse_args(argv)
    res, per, _ = run(
        Path(a.books),
        Path(a.fives),
        Path(a.bad_days),
        a.workers,
        a.boots,
        tuple(a.nodes.split(",")),
        a.version,
    )
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    if a.features:
        fp = Path(a.features)
        fp.parent.mkdir(parents=True, exist_ok=True)
        per.write_parquet(fp)
    print(compact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
