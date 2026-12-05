"""Topology of the correlation network of B-001 contracts against market falls (docs/network-plan.md).

Every day at 00:00 UTC, the hourly returns of the 10 contracts over the trailing window (7 or 30 days) give
a correlation matrix, and the distances d = sqrt(2 (1 - rho)) a Vietoris-Rips filtration on the 10
contracts as vertices. H0 is the minimum spanning tree of the market (its total length falls as the
contracts move together); H1 are loops of contracts that are close in pairs but not as a group.

Topology (11): H0 total, longest and entropy; H1 total, longest, count, entropy and landscape L1 norm; the
Betti-1 peak (most H1 bars alive at one distance); and how far the H0 and H1 diagrams moved in 7 days
(Wasserstein-1 distance, GUDHI's hera).

Baselines (7), from the same window: the equal-weight index's volatility over the window and over the last
24 hours, its return over the window, the mean correlation, the largest eigenvalue's share, the
cross-sectional dispersion of the contracts' window returns, and the mean absolute change of the
correlations in 7 days (the plain-statistics twin of the diagram distances).

Target: the equal-weight index (hourly-rebalanced) falls X below its level at the decision within H days:
(H, X) = (1, 5%), (7, 10%), (7, 20%). Walk-forward by year, 2021-2025, ridge logistic regression with its
penalty chosen on the last fifth of the training decisions; gain = mean log-loss gain of baselines plus
topology over baselines; interval from resampling whole months at 1 - 0.05/6. A cell is a candidate if the
gain is at least 0.005 nats with its interval above zero. No data from 2026 is read.

Usage:
    python -m mmlab.mftda.networks data/processed/B001_1h --out results/networks/dev.json \
        --features data/interim/networks_B001.parquet
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import gudhi
import numpy as np
import polars as pl
from gudhi.hera import wasserstein_distance
from numpy.typing import NDArray

from mmlab.mftda import binance_explore as be
from mmlab.mftda import lab
from mmlab.topology import persistence as ph
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
Ints = NDArray[np.int64]

HOUR_MS = be.HOUR_MS
DAY_MS = be.DAY_MS
DEV_END_MS = be.DEV_END_MS
# B-001 without EOSUSDT, whose archive ends on 2025-05-21: one fixed set of vertices for every window.
NODES = (
    "ADAUSDT",
    "BCHUSDT",
    "BTCUSDT",
    "ETCUSDT",
    "ETHUSDT",
    "LINKUSDT",
    "LTCUSDT",
    "TRXUSDT",
    "XLMUSDT",
    "XRPUSDT",
)
WINDOWS = (7, 30)  # days of hourly returns
MIN_COVER = 0.9  # share of the window's hours with every contract present
CHANGE_DAYS = 7
CELLS: tuple[tuple[int, float], ...] = ((1, 0.05), (7, 0.10), (7, 0.20))
TEST_YEARS = (2021, 2022, 2023, 2024, 2025)
L2_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
INNER = 0.2  # the last fifth of the training decisions choose the penalty
MIN_GAIN = 0.005
LEVEL = 1.0 - 0.05 / (len(WINDOWS) * len(CELLS))
BOOTS = 2000
SEED = 20261220
BASE = ("vol_window", "vol_24h", "ret_window", "mean_corr", "eig_share", "dispersion", "corr_change")
TOPO = (
    "h0_total",
    "h0_max",
    "h0_entropy",
    "h1_total",
    "h1_max",
    "h1_count",
    "h1_entropy",
    "h1_landscape",
    "betti1_peak",
    "w_h0",
    "w_h1",
)
MODELS = ("base", "topo", "both")


# ---------------------------------------------------------------- data


def grid(processed: Path, nodes: Sequence[str] = NODES, end_ms: int = DEV_END_MS) -> tuple[Ints, F]:
    """An hourly grid (open times) and the log closes of every node on it (NaN where missing)."""
    frames = [be.hourly(processed / f"{s}.parquet").select("open_time", "close") for s in nodes]
    t0 = min(int(f["open_time"].to_numpy().min()) for f in frames)
    t1 = max(int(f["open_time"].to_numpy().max()) for f in frames)
    t = np.arange(t0, min(t1 + HOUR_MS, end_ms), HOUR_MS, dtype=np.int64)
    c = np.full((len(t), len(nodes)), np.nan)
    for j, f in enumerate(frames):
        ft_ = f["open_time"].to_numpy().astype(np.int64)
        keep = (ft_ >= t0) & (ft_ < t[-1] + HOUR_MS) & (ft_ % HOUR_MS == 0)
        c[(ft_[keep] - t0) // HOUR_MS, j] = np.log(f["close"].to_numpy()[keep])
    return t, c


def hourly_returns(c: F) -> tuple[F, F]:
    """Returns of every node (NaN unless both hours are there) and of the equal-weight index (NaN unless
    every node is there)."""
    r = np.vstack([np.full((1, c.shape[1]), np.nan), np.diff(c, axis=0)])
    full = np.isfinite(r).all(axis=1)
    idx = np.full(len(r), np.nan)
    idx[full] = np.log(np.mean(np.exp(r[full]), axis=1))
    return r, idx


def labels(idx: F, k: int, days: int, fall: float) -> float:
    """1 if the index falls `fall` below its level at hour k's open within `days` days, 0 if not; NaN if
    an hour of the horizon is missing."""
    h = idx[k : k + days * 24]
    if len(h) < days * 24 or not np.isfinite(h).all():
        return math.nan
    return float(np.min(np.cumsum(h)) <= math.log(1.0 - fall))


# ---------------------------------------------------------------- features


def distances(rho: F) -> F:
    return np.asarray(np.sqrt(np.maximum(0.0, 2.0 * (1.0 - rho))), dtype=np.float64)


def diagrams(d: F) -> tuple[F, F]:
    """Finite H0 and H1 bars of the Vietoris-Rips filtration of a distance matrix."""
    st = gudhi.RipsComplex(distance_matrix=d).create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    h0 = np.asarray(st.persistence_intervals_in_dimension(0), dtype=np.float64).reshape(-1, 2)
    h1 = np.asarray(st.persistence_intervals_in_dimension(1), dtype=np.float64).reshape(-1, 2)
    return h0[np.isfinite(h0[:, 1])], h1[np.isfinite(h1[:, 1])]


def betti_peak(bars: F) -> int:
    """The most bars alive at one filtration value."""
    if not len(bars):
        return 0
    events = sorted([(float(b), 1) for b in bars[:, 0]] + [(float(d), -1) for d in bars[:, 1]])
    alive = peak = 0
    for _, e in events:  # at a tie a death sorts first: (x, -1) < (x, 1)
        alive += e
        peak = max(peak, alive)
    return peak


def topo_row(h0: F, h1: F) -> list[float]:
    return [
        ph.total(h0),
        ph.longest(h0),
        ph.entropy(h0),
        ph.total(h1),
        ph.longest(h1),
        float(len(h1)),
        ph.entropy(h1),
        ph.landscape_l1(h1),
        float(betti_peak(h1)),
    ]


def window_features(
    t: Ints, r: F, idx: F, window: int, nodes: int, start_ms: int | None = None
) -> tuple[Ints, F, list[F], list[tuple[F, F]]]:
    """Decision times (00:00 UTC), the baselines and topology rows without the 7-day changes, the
    correlation matrices and the diagrams, for every day whose window is covered."""
    hours = window * 24
    times, rows, rhos, dgms = [], [], [], []
    first = int(np.ceil((t[0] + hours * HOUR_MS) / DAY_MS) * DAY_MS)
    for day in range(max(first, start_ms or first), int(t[-1]) + 1, DAY_MS):
        k = (day - int(t[0])) // HOUR_MS
        w = r[k - hours : k]
        ok = np.isfinite(w).all(axis=1)
        if ok.sum() < MIN_COVER * hours:
            continue
        w = w[ok]
        rho = np.asarray(np.corrcoef(w, rowvar=False), dtype=np.float64)
        if not np.isfinite(rho).all():
            continue
        iw = idx[k - hours : k][ok]
        last = idx[k - 24 : k]
        last = last[np.isfinite(last)]
        h0, h1 = diagrams(distances(rho))
        off = rho[~np.eye(nodes, dtype=bool)]
        eig = np.linalg.eigvalsh(rho)
        base = [
            float(np.std(iw)),
            float(np.std(last)) if len(last) > 1 else math.nan,
            float(np.sum(iw)),
            float(np.mean(off)),
            float(eig[-1] / nodes),
            float(np.std(w.sum(axis=0))),
        ]
        times.append(day)
        rows.append(np.array([*base, *topo_row(h0, h1)], dtype=np.float64))
        rhos.append(rho)
        dgms.append((h0, h1))
    return np.asarray(times, dtype=np.int64), np.asarray(rows, dtype=np.float64), rhos, dgms


def frame(t: Ints, c: F, window: int, nodes: int) -> pl.DataFrame:
    """One row per decision day: baselines, topology and the labels of every cell."""
    r, idx = hourly_returns(c)
    times, rows, rhos, dgms = window_features(t, r, idx, window, nodes)
    pos = {int(x): i for i, x in enumerate(times)}
    change = np.full((len(times), 3), np.nan)  # corr_change, w_h0, w_h1
    off = ~np.eye(nodes, dtype=bool)
    for i, day in enumerate(times):
        j = pos.get(int(day) - CHANGE_DAYS * DAY_MS)
        if j is None:
            continue
        change[i, 0] = float(np.mean(np.abs(rhos[i][off] - rhos[j][off])))
        change[i, 1] = float(wasserstein_distance(dgms[i][0], dgms[j][0], order=1))
        change[i, 2] = float(wasserstein_distance(dgms[i][1], dgms[j][1], order=1))
    data: dict[str, Any] = {"t_ms": times, "window": [window] * len(times)}
    for n, col in zip(BASE[:6], rows.T[:6], strict=True):
        data[f"b_{n}"] = col
    data["b_corr_change"] = change[:, 0]
    for n, col in zip(TOPO[:9], rows.T[6:], strict=True):
        data[f"t_{n}"] = col
    data["t_w_h0"], data["t_w_h1"] = change[:, 1], change[:, 2]
    for days, fall in CELLS:
        data[label_name(days, fall)] = [
            labels(idx, (int(d) - int(t[0])) // HOUR_MS, days, fall) for d in times
        ]
    return pl.DataFrame(data)


def label_name(days: int, fall: float) -> str:
    return f"y_{days}d_{round(fall * 100)}"


# ---------------------------------------------------------------- models


def columns(model: str) -> list[str]:
    b, tp = [f"b_{n}" for n in BASE], [f"t_{n}" for n in TOPO]
    return {"base": b, "topo": tp, "both": b + tp}[model]


def fit_predict(xtr: F, ytr: Ints, ttr: Ints, xte: F, days: int) -> tuple[F, float]:
    """Probability of y = 1 for the test rows; the penalty is the one with the lowest log loss on the
    last INNER of the training decisions, fitted on the decisions whose labels end before them."""
    cut = np.quantile(ttr, 1.0 - INNER)
    inner_tr, inner_va = ttr + days * DAY_MS <= cut, ttr >= cut
    best = 1.0
    if len(np.unique(ytr[inner_tr])) == 2 and inner_va.any():
        losses = []
        for l2 in L2_GRID:
            m = lab.fit_softmax(xtr[inner_tr], ytr[inner_tr], 2, l2)
            losses.append(float(np.mean(lab.log_losses(lab.predict(m, xtr[inner_va]), ytr[inner_va]))))
        best = L2_GRID[int(np.argmin(losses))]
    return lab.predict(lab.fit_softmax(xtr, ytr, 2, best), xte)[:, 1], best


def cell(df: pl.DataFrame, window: int, days: int, fall: float, boots: int, seed: int) -> dict[str, Any]:
    y_col = label_name(days, fall)
    sub = (
        df.filter(pl.col("window") == window)
        .select("t_ms", *columns("both"), y_col)
        .drop_nulls()
        .drop_nans()
        .sort("t_ms")
    )
    t = sub["t_ms"].to_numpy().astype(np.int64)
    y = sub[y_col].to_numpy().astype(np.int64)
    probs: dict[str, F] = {m: np.full(len(t), np.nan) for m in MODELS}
    penalties: dict[str, list[float]] = {m: [] for m in MODELS}
    for year in TEST_YEARS:
        lo, hi = be.year_start_ms(year), be.year_start_ms(year + 1)
        test = (t >= lo) & (t < hi)
        train = t + days * DAY_MS <= lo
        if not test.any() or len(np.unique(y[train])) < 2:
            continue
        for m in MODELS:
            x = sub.select(columns(m)).to_numpy()
            p, l2 = fit_predict(x[train], y[train], t[train], x[test], days)
            probs[m][test] = p
            penalties[m].append(l2)
    keep = np.isfinite(probs["base"])
    tk, yk = t[keep], y[keep]
    losses = {m: lab.log_losses(np.column_stack([1 - probs[m][keep], probs[m][keep]]), yk) for m in MODELS}
    d = losses["base"] - losses["both"]
    months = be.month_of(tk)
    gain = be.month_bootstrap(d, months, boots, seed, LEVEL)
    years = be.year_of(tk)
    return {
        "decisions": len(tk),
        "events": int(yk.sum()),
        "base_rate": float(yk.mean()) if len(yk) else math.nan,
        "models": {
            m: {"log_loss": float(losses[m].mean()), "auc": auc(probs[m][keep], yk), "l2": penalties[m]}
            for m in MODELS
        },
        "gain": gain,
        "topo_vs_base": be.month_bootstrap(losses["base"] - losses["topo"], months, boots, seed + 1, LEVEL),
        "gain_by_year": {int(yr): float(d[years == yr].mean()) for yr in np.unique(years)},
        "candidate": bool(gain["gain"] >= MIN_GAIN and gain["lo"] > 0),
    }


# ---------------------------------------------------------------- run


def run(
    processed: Path, boots: int = BOOTS, seed: int = SEED, nodes: Sequence[str] = NODES
) -> tuple[dict[str, Any], pl.DataFrame]:
    t, c = grid(processed, nodes)
    df = pl.concat([frame(t, c, w, len(nodes)) for w in WINDOWS], how="vertical")
    res: dict[str, Any] = {
        "config": {
            "nodes": list(nodes),
            "windows": list(WINDOWS),
            "cells": [list(x) for x in CELLS],
            "test_years": list(TEST_YEARS),
            "seed": seed,
            "level": LEVEL,
            "min_gain": MIN_GAIN,
        },
        "first_hour": int(t[0]),
        "last_hour": int(t[-1]),
        "cells": {},
    }
    for k, w in enumerate(WINDOWS):
        for days, fall in CELLS:
            key = f"{w}d window, {label_name(days, fall)}"
            res["cells"][key] = cell(df, w, days, fall, boots, seed + 10 * k + days)
    res["candidates"] = [k for k, v in res["cells"].items() if v["candidate"]]
    return res, df


def compact(res: dict[str, Any]) -> str:
    lines = []
    for key, v in res["cells"].items():
        m, g, tg = v["models"], v["gain"], v["topo_vs_base"]
        lines.append(
            f"{key:<24} n {v['decisions']:>5} events {v['events']:>4} ({v['base_rate']:.3f})  "
            f"auc base {m['base']['auc']:.3f} both {m['both']['auc']:.3f} topo {m['topo']['auc']:.3f}  "
            f"gain {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]  topo-base {tg['gain']:+.4f}"
        )
        lines.append("    by year: " + ", ".join(f"{y} {d:+.4f}" for y, d in v["gain_by_year"].items()))
    lines.append(f"candidates: {', '.join(res['candidates']) or 'none'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Topology of the B-001 correlation network against market falls.")
    p.add_argument("processed", help="data/processed/B001_1h (2020-2025)")
    p.add_argument("--out", required=True)
    p.add_argument("--features", help="parquet of the daily features and labels")
    p.add_argument("--boots", type=int, default=BOOTS)
    p.add_argument("--nodes", default=",".join(NODES), help="contracts, comma-separated")
    a = p.parse_args(argv)
    res, df = run(Path(a.processed), a.boots, nodes=tuple(a.nodes.split(",")))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    if a.features:
        fp = Path(a.features)
        fp.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(fp)
    print(compact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
