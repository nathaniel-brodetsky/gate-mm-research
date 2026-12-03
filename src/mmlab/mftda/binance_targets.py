"""Targets 3 and 5 of docs/mftda-plan.md on Binance B-001, development years only (test years 2021-2025).

Both read the feature cache of `mmlab.mftda.binance_explore` (decisions at 00:00 UTC, windows of 256
bars of 4h or 1d) and the hourly klines.

- `vol` (target 3): the realized variance of the next 7 days (sum of squared hourly log returns),
  forecast in logs by HAR-RV (Corsi 2009: the last day, week and month of daily realized variance) and
  by HAR plus the 13 statistics, the 16 framework features, or both; ridge regression on standardised
  columns over a grid of penalties, walk-forward by calendar year as in target 2. QLIKE, with a
  bootstrap over calendar months for the gains.
- `filter` (target 5): the chaos filter of the 2025 description, cash while Delta alpha is above a
  threshold, on an equal-weight portfolio of B-001: inside buy-and-hold and inside a trend rule (long
  while the close is above its 200-day mean, else cash). Thresholds: 0.85 as in the description, and
  each contract's 80% and 90% quantile of Delta alpha over the earlier years. Against it: a volatility
  filter (EWMA volatility above its own threshold) set to the same share of cash in the earlier years,
  and random filters with the chaos filter's realised share of cash in each year. Costs 0.05% per unit
  of turnover; funding is ignored (it weighs the same on filters with the same exposure).
- `filter` also reports Delta alpha itself on the real windows: its quantiles, how often it exceeds
  0.85, and its rank correlation with volatility. Its random filters come in two kinds: daily coin
  flips at the chaos filter's cash share, and the chaos filter's own cash spells shifted in time
  (same lengths, same share, other days), which is the fair one: it pays the same turnover.
- `direction` (target 7, the 2025 description's own task): three classes of the next 1- or 7-day
  return, down / middle / up, cut at each contract's terciles over the earlier years (chance 33.3%),
  predicted by multinomial logistic regression on the statistics, the framework, or both, each at its
  best ridge; walk-forward by year; accuracy over chance and the differences, month bootstrap.

Usage:
    python -m mmlab.mftda.binance_targets vol data/interim/mftda_B001_features.parquet \
        data/processed/B001_1h --out results/mftda/binance_vol.json
    python -m mmlab.mftda.binance_targets filter data/interim/mftda_B001_features.parquet \
        data/processed/B001_1h --out results/mftda/binance_filter.json
    python -m mmlab.mftda.binance_targets direction data/interim/mftda_B001_features.parquet \
        data/processed/B001_1h --out results/mftda/binance_direction.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import spearmanr

from mmlab.mftda import binance_explore as be
from mmlab.mftda import lab

F = NDArray[np.float64]
Ints = NDArray[np.int64]

HOUR_MS = be.HOUR_MS
DAY_MS = be.DAY_MS
HORIZON_DAYS = 7
RIDGES = (0.0, 0.01, 0.1, 1.0)
VOL_MODELS = ("har", "har+stats", "har+framework", "har+both")
GAINS = (
    ("stats_over_har", "har", "har+stats"),
    ("framework_over_har", "har", "har+framework"),
    ("framework_over_har_stats", "har+stats", "har+both"),
)
COST = 0.0005  # per unit of turnover: the VIP 0 taker fee of USD-M futures (my pick)
SMA_DAYS = 200
PDF_THRESHOLD = 0.85
QUANTILES = (0.8, 0.9)
RANDOM_DRAWS = 200
LEVEL = be.LEVEL
BOOTS = be.BOOTS
SEED = 20261207
DA = "f_delta_alpha"
VOL = "b_ewma_vol"


# ---------------------------------------------------------------- daily panel from hourly klines


def daily(h: pl.DataFrame) -> dict[str, F]:
    """Per UTC day (keyed by its start): realized variance of its 24 hourly log returns and its last
    close; NaN unless all 24 returns (each between consecutive hours) are there."""
    t = h["open_time"].to_numpy().astype(np.int64)
    c = np.log(h["close"].to_numpy())
    if len(t) < 2:
        return {"day": np.empty(0, dtype=np.int64), "rv": np.empty(0), "close": np.empty(0)}
    r = np.diff(c)
    ok = np.diff(t) == HOUR_MS
    tr = t[1:]
    first, last = int(t[0] // DAY_MS * DAY_MS), int(t[-1] // DAY_MS * DAY_MS)
    days = np.arange(first, last + DAY_MS, DAY_MS, dtype=np.int64)
    k = ((tr - first) // DAY_MS).astype(np.int64)
    rv = np.bincount(k, weights=np.where(ok, r * r, 0.0), minlength=len(days))
    n = np.bincount(k, weights=ok.astype(np.float64), minlength=len(days))
    rv = np.where(n == 24, rv, np.nan)
    close = np.full(len(days), np.nan)
    end = t % DAY_MS == DAY_MS - HOUR_MS  # the last hour of a day
    close[((t[end] - first) // DAY_MS).astype(np.int64)] = np.exp(c[end])
    return {"day": days, "rv": rv, "close": close}


def _index(days: Ints, d_ms: int) -> int:
    """Index of the day that starts at d_ms, or -1."""
    i = int((d_ms - int(days[0])) // DAY_MS) if len(days) else -1
    return i if 0 <= i < len(days) and int(days[i]) == d_ms else -1


def har_rows(panel: dict[str, F], times: Ints, end_ms: int = be.DEV_END_MS) -> tuple[F, F]:
    """For decisions at times (00:00 UTC): log RV of the last day, log mean RV of the last 5 and 22 days,
    and the next 7 days' realized variance; NaN rows when a day is missing or the horizon reaches end_ms."""
    days = panel["day"].astype(np.int64)
    rv = panel["rv"]
    x = np.full((len(times), 3), np.nan)
    y = np.full(len(times), np.nan)
    for j, d in enumerate(times):
        i = _index(days, int(d) - DAY_MS)  # the day just before the decision
        if i < 21 or i + HORIZON_DAYS >= len(days) or int(d) + HORIZON_DAYS * DAY_MS > end_ms:
            continue
        past, nxt = rv[i - 21 : i + 1], rv[i + 1 : i + 1 + HORIZON_DAYS]
        if np.isnan(past).any() or np.isnan(nxt).any() or np.min(past) <= 0:
            continue
        x[j] = [math.log(past[-1]), math.log(np.mean(past[-5:])), math.log(np.mean(past))]
        y[j] = float(np.sum(nxt))
    return x, y


# ---------------------------------------------------------------- target 3


def fit_ridge(x: F, y: F, lam: float) -> tuple[F, F, F, float]:
    """Ridge on standardised columns (intercept free); returns (mean, sd, coefficients, residual var).

    Solved as least squares on rows augmented by sqrt(lam n) times the identity (the penalised
    columns), so a constant or duplicated column, or lam = 0, gives the minimum-norm solution
    instead of a singular system."""
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    z = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    p = z.shape[1] - 1
    a = np.vstack([z, np.column_stack([np.zeros(p), math.sqrt(lam * len(x)) * np.eye(p)])])
    b = np.concatenate([y, np.zeros(p)])
    beta = np.linalg.lstsq(a, b, rcond=None)[0]
    res = y - z @ beta
    return mu, sd, beta, float(np.mean(res * res))


def predict_ridge(model: tuple[F, F, F, float], x: F) -> F:
    mu, sd, beta, _ = model
    return np.asarray(np.column_stack([np.ones(len(x)), (x - mu) / sd]) @ beta, dtype=np.float64)


def walk_forward_var(t: Ints, x: F, logy: F, lam: float, years: Sequence[int] = be.TEST_YEARS) -> F:
    """Out-of-sample variance forecasts exp(prediction + s2 / 2) for the test years (NaN elsewhere)."""
    out = np.full(len(t), np.nan)
    for year in years:
        lo, hi = be.year_start_ms(year), be.year_start_ms(year + 1)
        test = (t >= lo) & (t < hi)
        train = t + HORIZON_DAYS * DAY_MS <= lo
        if not test.any() or train.sum() < x.shape[1] + 2:
            continue
        model = fit_ridge(x[train], logy[train], lam)
        out[test] = np.exp(predict_ridge(model, x[test]) + model[3] / 2.0)
    return out


def qlike(rv: F, f: F) -> F:
    q = rv / f
    return np.asarray(q - np.log(q) - 1.0, dtype=np.float64)


def vol_rows(df: pl.DataFrame, processed: Path, bar: str) -> tuple[Ints, F, F, F, F]:
    """Times, HAR columns, the 13 statistics, the 16 framework features and the next-7-day RV, rows with
    everything finite, sorted by time."""
    parts = []
    for s in sorted(df["symbol"].unique().to_list()):
        sub = df.filter((pl.col("symbol") == s) & (pl.col("bar") == bar)).sort("t_ms")
        if not sub.height:
            continue
        panel = daily(be.hourly(processed / f"{s}.parquet"))
        t = sub["t_ms"].to_numpy().astype(np.int64)
        xh, y = har_rows(panel, t)
        parts.append((t, xh, sub.select(be.BASE_COLS).to_numpy(), sub.select(be.FRAME_COLS).to_numpy(), y))
    if not parts:
        e = np.empty((0, 0))
        return np.empty(0, dtype=np.int64), e, e, e, np.empty(0)
    t, xh, xb, xf, y = (np.concatenate([p[i] for p in parts]) for i in range(5))
    ok = np.isfinite(xh).all(1) & np.isfinite(xb).all(1) & np.isfinite(xf).all(1) & np.isfinite(y) & (y > 0)
    order = np.argsort(t[ok], kind="stable")
    return (t[ok][order].astype(np.int64), xh[ok][order], xb[ok][order], xf[ok][order], y[ok][order])


def _best_ridge(loss: dict[tuple[str, float], F], model: str) -> float:
    return min(RIDGES, key=lambda lam: float(np.mean(loss[model, lam])))


def vol_target(df: pl.DataFrame, processed: Path, boots: int = BOOTS, seed: int = SEED) -> dict[str, Any]:
    res: dict[str, Any] = {"ridges": list(RIDGES), "bars": {}}
    for bar in be.BARS:
        t, xh, xb, xf, y = vol_rows(df, processed, bar)
        if not len(t):
            res["bars"][bar] = {"decisions": 0}
            continue
        designs = {"har": xh, "har+stats": np.hstack([xh, xb]), "har+framework": np.hstack([xh, xf])}
        designs["har+both"] = np.hstack([xh, xb, xf])
        logy = np.log(y)
        fc = {(m, lam): walk_forward_var(t, x, logy, lam) for m, x in designs.items() for lam in RIDGES}
        keep = np.ones(len(t), dtype=bool)
        for v in fc.values():
            keep &= np.isfinite(v)
        loss = {k: qlike(y[keep], v[keep]) for k, v in fc.items()}
        months = be.month_of(t[keep])
        out: dict[str, Any] = {"decisions": int(keep.sum())}
        out["qlike"] = {str(lam): {m: float(np.mean(loss[m, lam])) for m in designs} for lam in RIDGES}
        best = {m: _best_ridge(loss, m) for m in designs}
        out["best_ridge"] = best
        for k, (name, a_, b_) in enumerate(GAINS):
            d = loss[a_, best[a_]] - loss[b_, best[b_]]
            out[name] = be.month_bootstrap(d, months, boots, seed + k + 1)
        res["bars"][bar] = out
    return res


# ---------------------------------------------------------------- target 5


def max_drawdown(r: F) -> float:
    """Deepest fall of the cumulative wealth of simple returns r (a negative number, 0 for none)."""
    w = np.cumprod(1.0 + r)
    return float(np.min(w / np.maximum.accumulate(np.concatenate([[1.0], w]))[1:] - 1.0)) if len(r) else 0.0


def performance(r: F, exposure: F) -> dict[str, float]:
    sd = float(np.std(r))
    return {
        "annual_return": float(np.mean(r) * 365),
        "annual_vol": float(sd * math.sqrt(365)),
        "sharpe": float(np.mean(r) / sd * math.sqrt(365)) if sd > 0 else math.nan,
        "max_drawdown": max_drawdown(r),
        "exposure": float(np.mean(exposure)),
    }


def portfolio(pos: F, ret: F, cost: float = COST) -> tuple[F, F]:
    """Daily returns (net of cost per unit of turnover) and exposure of an equal-weight portfolio.

    pos and ret are (days, symbols); NaN marks a symbol not available that day. Each available symbol
    weighs 1 / n_available; pos in [0, 1] scales its weight; ret is the simple return over the day."""
    avail = np.isfinite(pos) & np.isfinite(ret)
    n = avail.sum(axis=1)
    w = np.where(avail, np.nan_to_num(pos) / np.maximum(n, 1)[:, None], 0.0)
    gross = np.sum(w * np.nan_to_num(ret), axis=1)
    turnover = np.sum(np.abs(np.diff(np.vstack([np.zeros((1, w.shape[1])), w]), axis=0)), axis=1)
    return gross - cost * turnover, w.sum(axis=1)


def train_quantile(t: Ints, v: F, year: int, q: float) -> float:
    m = (t < be.year_start_ms(year)) & np.isfinite(v)
    return float(np.quantile(v[m], q)) if m.any() else math.nan


def filter_grids(df: pl.DataFrame, processed: Path, bar: str) -> dict[str, Any]:
    """Day-by-symbol grids over the test years: next-day simple return, trend state, Delta alpha, EWMA vol."""
    symbols = sorted(df["symbol"].unique().to_list())
    lo, hi = be.year_start_ms(be.TEST_YEARS[0]), be.year_start_ms(be.TEST_YEARS[-1] + 1)
    first = int(df["t_ms"].to_numpy().min()) // DAY_MS * DAY_MS if df.height else lo
    days = np.arange(first, hi, DAY_MS, dtype=np.int64)
    shape = (len(days), len(symbols))
    g = {k: np.full(shape, np.nan) for k in ("ret", "trend", "da", "vol")}
    for j, s in enumerate(symbols):
        panel = daily(be.hourly(processed / f"{s}.parquet"))
        pd_, close = panel["day"].astype(np.int64), panel["close"]
        for i, d in enumerate(days):
            k = _index(pd_, int(d) - DAY_MS)  # the day that ends at the decision
            if k < 0 or k + 1 >= len(pd_) or int(d) + DAY_MS > be.DEV_END_MS:
                continue
            c0, c1 = close[k], close[k + 1]
            if np.isfinite(c0) and np.isfinite(c1):
                g["ret"][i, j] = c1 / c0 - 1.0
            if k >= SMA_DAYS - 1:
                window = close[k - SMA_DAYS + 1 : k + 1]
                if np.isfinite(window).all():
                    g["trend"][i, j] = float(c0 > np.mean(window))
        sub = df.filter((pl.col("symbol") == s) & (pl.col("bar") == bar))
        idx = ((sub["t_ms"].to_numpy() - first) // DAY_MS).astype(np.int64)
        ok = (idx >= 0) & (idx < len(days))
        g["da"][idx[ok], j] = sub[DA].to_numpy()[ok]
        g["vol"][idx[ok], j] = sub[VOL].to_numpy()[ok]
    return {"days": days, "symbols": symbols, **g}


def flat_masks(g: dict[str, Any], rule: str) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Cash masks of the chaos filter and of the volatility filter matched to its earlier cash share.

    rule: 'pdf' (Delta alpha > 0.85) or 'q80' / 'q90' (above the symbol's earlier-years quantile)."""
    days, da, vol = g["days"], g["da"], g["vol"]
    chaos = np.zeros(da.shape, dtype=bool)
    volf = np.zeros(da.shape, dtype=bool)
    for year in be.TEST_YEARS:
        rows = (days >= be.year_start_ms(year)) & (days < be.year_start_ms(year + 1))
        for j in range(da.shape[1]):
            if rule == "pdf":
                thr = PDF_THRESHOLD
                past = (days < be.year_start_ms(year)) & np.isfinite(da[:, j])
                share = float(np.mean(da[past, j] > thr)) if past.any() else 0.0
            else:
                share = 1.0 - float(rule[1:]) / 100.0
                thr = train_quantile(days, da[:, j], year, 1.0 - share)
            chaos[rows, j] = da[rows, j] > thr
            vthr = train_quantile(days, vol[:, j], year, 1.0 - share) if share > 0 else math.inf
            volf[rows, j] = vol[rows, j] > vthr
    return chaos, volf


def filter_target(
    df: pl.DataFrame, processed: Path, draws: int = RANDOM_DRAWS, boots: int = BOOTS, seed: int = SEED
) -> dict[str, Any]:
    res: dict[str, Any] = {"cost": COST, "bars": {}}
    for bar in be.BARS:
        g = filter_grids(df, processed, bar)
        days = g["days"]
        test = (days >= be.year_start_ms(be.TEST_YEARS[0])) & np.isfinite(g["ret"]).any(axis=1)
        ret = g["ret"][test]
        months = be.month_of(days[test])
        base_pos = {"hold": np.where(np.isfinite(ret), 1.0, np.nan), "trend": g["trend"][test]}
        out: dict[str, Any] = {
            "days": int(test.sum()),
            "symbols": g["symbols"],
            "diagnostics": diagnostics(g),
        }
        for base, pos in base_pos.items():
            r0, e0 = portfolio(pos, ret)
            cell: dict[str, Any] = {"none": performance(r0, e0)}
            for n_rule, rule in enumerate(("pdf", "q80", "q90")):
                chaos, volf = flat_masks(g, rule)
                pc = np.where(chaos[test], 0.0, pos)
                pv = np.where(volf[test], 0.0, pos)
                rc, ec = portfolio(pc, ret)
                rv, ev = portfolio(pv, ret)
                rng = np.random.default_rng([seed, n_rule, len(base)])
                rand = []
                share = _cash_share(chaos[test], pos)
                for _ in range(draws):
                    cash = rng.random(pos.shape) < share[None, :]
                    rand.append(performance(*portfolio(np.where(cash, 0.0, pos), ret)))
                rot = []
                for _ in range(draws):
                    cash = rotate(chaos[test], rng)
                    rot.append(performance(*portfolio(np.where(cash, 0.0, pos), ret)))
                keys = ("sharpe", "max_drawdown", "annual_return")
                pr = {k: np.array([x[k] for x in rand]) for k in keys}
                po = {k: np.array([x[k] for x in rot]) for k in keys}
                chaos_perf = performance(rc, ec)
                cell[rule] = {
                    "chaos": chaos_perf,
                    "vol": performance(rv, ev),
                    "random_median": {k: float(np.median(v)) for k, v in pr.items()},
                    "chaos_sharpe_rank_among_random": float(np.mean(pr["sharpe"] < chaos_perf["sharpe"])),
                    "chaos_drawdown_rank_among_random": float(
                        np.mean(pr["max_drawdown"] < chaos_perf["max_drawdown"])
                    ),
                    "rotated_median": {k: float(np.median(v)) for k, v in po.items()},
                    "chaos_sharpe_rank_among_rotated": float(np.mean(po["sharpe"] < chaos_perf["sharpe"])),
                    "chaos_drawdown_rank_among_rotated": float(
                        np.mean(po["max_drawdown"] < chaos_perf["max_drawdown"])
                    ),
                    "chaos_minus_vol": block_bootstrap(rc, rv, months, boots, seed + 10 * n_rule + len(base)),
                }
            out[base] = cell
        res["bars"][bar] = out
    return res


def rotate(cash: NDArray[np.bool_], rng: np.random.Generator) -> NDArray[np.bool_]:
    """Each symbol's cash mask shifted in time by its own random offset (circularly): the spells keep
    their lengths and the share of cash is kept, but they fall on other days."""
    out = np.empty_like(cash)
    for j in range(cash.shape[1]):
        out[:, j] = np.roll(cash[:, j], int(rng.integers(0, cash.shape[0])))
    return out


def _cash_share(cash: NDArray[np.bool_], pos: F) -> F:
    """Per symbol, the share of days in the market (pos > 0) that the filter puts in cash."""
    inside = np.isfinite(pos) & (np.nan_to_num(pos) > 0)
    num = (cash & inside).sum(axis=0)
    den = np.maximum(inside.sum(axis=0), 1)
    return np.asarray(num / den, dtype=np.float64)


def block_bootstrap(a: F, b: F, months: Ints, boots: int, seed: int, level: float = LEVEL) -> dict[str, Any]:
    """Sharpe and max-drawdown differences a - b, with intervals from resampling calendar months."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(months)
    idx = [np.flatnonzero(months == m) for m in uniq]

    def stats(x: F, y: F) -> tuple[float, float]:
        px, py = performance(x, x), performance(y, y)
        return px["sharpe"] - py["sharpe"], px["max_drawdown"] - py["max_drawdown"]

    point = stats(a, b)
    draws = np.empty((boots, 2))
    for k in range(boots):
        sel = np.concatenate([idx[i] for i in rng.integers(0, len(uniq), len(uniq))])
        draws[k] = stats(a[sel], b[sel])
    q = [(1 - level) / 2, 1 - (1 - level) / 2]
    out: dict[str, Any] = {}
    for c, name in enumerate(("sharpe", "max_drawdown")):
        lo, hi = np.quantile(draws[:, c], q)
        out[name] = {"diff": point[c], "lo": float(lo), "hi": float(hi)}
    return out


def diagnostics(g: dict[str, Any]) -> dict[str, Any]:
    da, vol, days = g["da"], g["vol"], g["days"]
    ok = np.isfinite(da) & np.isfinite(vol)
    years = be.year_of(days)
    per_symbol = [
        float(spearmanr(da[ok[:, j], j], vol[ok[:, j], j])[0])
        for j in range(da.shape[1])
        if ok[:, j].sum() > 10
    ]
    return {
        "windows": int(ok.sum()),
        "quantiles": {str(q): float(np.quantile(da[ok], q)) for q in (0.1, 0.5, 0.9, 0.99)}
        if ok.any()
        else {},
        "share_above_0.85": float(np.mean(da[ok] > PDF_THRESHOLD)) if ok.any() else math.nan,
        "spearman_with_vol_pooled": float(spearmanr(da[ok], vol[ok])[0]) if ok.sum() > 10 else math.nan,
        "spearman_with_vol_median_symbol": float(np.median(per_symbol)) if per_symbol else math.nan,
        "mean_by_year": _by_year(da, ok, years),
    }


def _by_year(da: F, ok: NDArray[np.bool_], years: Ints) -> dict[str, float]:
    out = {}
    for y in np.unique(years):
        m = ok & (years == y)[:, None]
        if m.any():
            out[str(y)] = float(np.mean(da[m]))
    return out


# ---------------------------------------------------------------- target 7: three-class direction

DIRECTION_DAYS = (1, 7)
DIRECTION_MODELS = ("stats", "framework", "both")
MIN_TRAIN_PER_SYMBOL = 60


def direction_rows(df: pl.DataFrame, processed: Path, bar: str, days: int) -> tuple[Ints, Ints, F, F, F]:
    """Times, symbol index, statistics, framework features and the log return over the next `days` days
    (from the decision close to the close `days` days later), rows with everything finite, by time."""
    parts = []
    for k, s in enumerate(sorted(df["symbol"].unique().to_list())):
        sub = df.filter((pl.col("symbol") == s) & (pl.col("bar") == bar)).sort("t_ms")
        if not sub.height:
            continue
        panel = daily(be.hourly(processed / f"{s}.parquet"))
        pd_, close = panel["day"].astype(np.int64), panel["close"]
        t = sub["t_ms"].to_numpy().astype(np.int64)
        r = np.full(len(t), np.nan)
        for j, d in enumerate(t):
            i = _index(pd_, int(d) - DAY_MS)
            if i < 0 or i + days >= len(pd_) or int(d) + days * DAY_MS > be.DEV_END_MS:
                continue
            r[j] = math.log(close[i + days] / close[i]) if close[i] > 0 and close[i + days] > 0 else math.nan
        parts.append(
            (
                t,
                np.full(len(t), k),
                sub.select(be.BASE_COLS).to_numpy(),
                sub.select(be.FRAME_COLS).to_numpy(),
                r,
            )
        )
    if not parts:
        e = np.empty((0, 0))
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), e, e, np.empty(0)
    t, sym, xb, xf, r = (np.concatenate([p[i] for p in parts]) for i in range(5))
    ok = np.isfinite(xb).all(1) & np.isfinite(xf).all(1) & np.isfinite(r)
    order = np.argsort(t[ok], kind="stable")
    return t[ok][order], sym[ok][order].astype(np.int64), xb[ok][order], xf[ok][order], r[ok][order]


def terciles(r: F, sym: Ints, train: NDArray[np.bool_]) -> Ints:
    """Class 0 (down), 1 (middle), 2 (up) by each symbol's training terciles of r; -1 where a symbol has
    fewer than MIN_TRAIN_PER_SYMBOL training rows."""
    y = np.full(len(r), -1, dtype=np.int64)
    for k in np.unique(sym):
        m = sym == k
        tr = m & train
        if tr.sum() < MIN_TRAIN_PER_SYMBOL:
            continue
        lo, hi = np.quantile(r[tr], [1 / 3, 2 / 3])
        y[m] = np.where(r[m] <= lo, 0, np.where(r[m] <= hi, 1, 2))
    return y


def walk_forward_direction(
    t: Ints, sym: Ints, x: F, r: F, days: int, l2: float, years: Sequence[int] = be.TEST_YEARS
) -> tuple[F, Ints]:
    """Out-of-sample class probabilities (n, 3) for the test years and the labels they are scored on
    (terciles from each year's training rows); NaN and -1 elsewhere. x with no columns: class shares."""
    p = np.full((len(t), 3), np.nan)
    labels = np.full(len(t), -1, dtype=np.int64)
    for year in years:
        lo, hi = be.year_start_ms(year), be.year_start_ms(year + 1)
        train = t + days * DAY_MS <= lo
        y = terciles(r, sym, train)
        fit = train & (y >= 0)
        test = (t >= lo) & (t < hi) & (y >= 0)
        if not test.any() or len(np.unique(y[fit])) < 3:
            continue
        model = lab.fit_softmax(x[fit], y[fit], 3, l2)
        p[test] = lab.predict(model, x[test])
        labels[test] = y[test]
    return p, labels


def _direction_scores(p: F, y: Ints) -> tuple[F, F]:
    """Per decision: 1 if the most likely class is right, and -log p(true class)."""
    hit = (np.argmax(p, axis=1) == y).astype(np.float64)
    return hit, -np.log(np.maximum(p[np.arange(len(y)), y], 1e-12))


def _best_l2(by: dict[tuple[str, float], tuple[F, F]], model: str) -> float:
    return min(be.L2_GRID, key=lambda l2: float(np.mean(by[model, l2][1])))


def direction_target(
    df: pl.DataFrame, processed: Path, boots: int = BOOTS, seed: int = SEED
) -> dict[str, Any]:
    res: dict[str, Any] = {"ridges": list(be.L2_GRID), "cells": {}}
    for bar in be.BARS:
        for days in DIRECTION_DAYS:
            key = f"{bar} {days}d"
            t, sym, xb, xf, r = direction_rows(df, processed, bar, days)
            if not len(t):
                res["cells"][key] = {"decisions": 0}
                continue
            sets = {"stats": xb, "framework": xf, "both": np.hstack([xb, xf])}
            probs: dict[tuple[str, float], F] = {}
            labels = np.empty(0, dtype=np.int64)
            for m, x in sets.items():
                for l2 in be.L2_GRID:
                    probs[m, l2], labels = walk_forward_direction(t, sym, x, r, days, l2)
            const, _ = walk_forward_direction(t, sym, np.empty((len(t), 0)), r, days, be.L2)
            keep = (labels >= 0) & np.isfinite(const).all(1)
            for v in probs.values():
                keep &= np.isfinite(v).all(1)
            y = labels[keep]
            months = be.month_of(t[keep])
            cell: dict[str, Any] = {
                "decisions": int(keep.sum()),
                "class_shares": np.bincount(y, minlength=3).tolist(),
            }
            if not keep.any():
                res["cells"][key] = cell
                continue
            c_acc, c_ll = _direction_scores(const[keep], y)
            cell["constant"] = {"accuracy": float(np.mean(c_acc)), "log_loss": float(np.mean(c_ll))}
            by = {(m, l2): _direction_scores(probs[m, l2][keep], y) for m in sets for l2 in be.L2_GRID}
            cell["ridge"] = {
                str(l2): {
                    m: {"accuracy": float(np.mean(by[m, l2][0])), "log_loss": float(np.mean(by[m, l2][1]))}
                    for m in sets
                }
                for l2 in be.L2_GRID
            }
            best = {m: _best_l2(by, m) for m in sets}
            cell["best_ridge"] = best
            acc = {m: by[m, best[m]][0] for m in sets}
            ll = {m: by[m, best[m]][1] for m in sets}
            k = 0
            for m in sets:
                cell[f"{m}_accuracy_over_chance"] = be.month_bootstrap(
                    acc[m] - 1 / 3, months, boots, seed + k
                )
                k += 1
            for a, b in (("framework", "stats"), ("both", "stats")):
                cell[f"{a}_minus_{b}_accuracy"] = be.month_bootstrap(acc[a] - acc[b], months, boots, seed + k)
                cell[f"{b}_minus_{a}_log_loss"] = be.month_bootstrap(
                    ll[b] - ll[a], months, boots, seed + k + 1
                )
                k += 2
            res["cells"][key] = cell
    return res


def compact_direction(res: dict[str, Any]) -> str:
    def iv(g: dict[str, float], pct: bool = True) -> str:
        f = "{:+.2%}" if pct else "{:+.4f}"
        return f"{f.format(g['gain'])} [{f.format(g['lo'])}, {f.format(g['hi'])}]"

    lines = ["target 7: three classes by each symbol's training terciles of the next return (chance 33.3%,"]
    lines.append(f"log loss of a uniform guess {math.log(3):.4f}); each model at its best ridge")
    for key, c in res["cells"].items():
        if not c.get("decisions"):
            lines.append(f"{key}: no decisions")
            continue
        sh = np.array(c["class_shares"]) / c["decisions"]
        lines.append(f"{key}: n {c['decisions']}, classes {sh[0]:.1%} / {sh[1]:.1%} / {sh[2]:.1%}")
        lines.append(
            f"  constant   accuracy {c['constant']['accuracy']:.2%}  log loss {c['constant']['log_loss']:.4f}"
        )
        for m in DIRECTION_MODELS:
            r = c["ridge"][str(c["best_ridge"][m])][m]
            over = iv(c[f"{m}_accuracy_over_chance"])
            lines.append(
                f"  {m:<10} accuracy {r['accuracy']:.2%}  log loss {r['log_loss']:.4f}  over chance {over}"
            )
        lines.append(f"  framework - stats accuracy {iv(c['framework_minus_stats_accuracy'])}")
        lines.append(f"  both - stats accuracy      {iv(c['both_minus_stats_accuracy'])}")
        ll = iv(c["stats_minus_both_log_loss"], False)
        lines.append(f"  both vs stats log loss     {ll} (positive: both better)")
    return "\n".join(lines)


# ---------------------------------------------------------------- output


def compact_vol(res: dict[str, Any]) -> str:
    lines = [
        f"target 3: QLIKE of the next-{HORIZON_DAYS}-day variance (lower is better); ridges {res['ridges']}"
    ]
    for bar, c in res["bars"].items():
        if not c["decisions"]:
            lines.append(f"{bar}: no decisions")
            continue
        lines.append(f"{bar} windows: {c['decisions']} decisions")
        for lam, q in c["qlike"].items():
            lines.append(f"  ridge {float(lam):<5g} " + "  ".join(f"{m} {v:.4f}" for m, v in q.items()))
        for key in ("stats_over_har", "framework_over_har", "framework_over_har_stats"):
            g = c[key]
            lines.append(f"  {key:<26} {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]")
    return "\n".join(lines)


def compact_filter(res: dict[str, Any]) -> str:
    def p(x: dict[str, float]) -> str:
        sh, dd, ret, ex = x["sharpe"], x["max_drawdown"], x["annual_return"], x["exposure"]
        return f"Sharpe {sh:+.2f} DD {dd:+.1%} ret {ret:+.1%} in {ex:.0%}"

    def iv(b: dict[str, float], pct: bool) -> str:
        f = "{:+.1%}" if pct else "{:+.2f}"
        return f"{f.format(b['diff'])} [{f.format(b['lo'])}, {f.format(b['hi'])}]"

    lines = [f"target 5: equal-weight B-001, 2021-2025, cost {res['cost']:.2%} per turnover"]
    for bar, c in res["bars"].items():
        d = c["diagnostics"]
        qs = " ".join(f"q{float(k) * 100:g} {v:.2f}" for k, v in d["quantiles"].items())
        rho, rho_s = d["spearman_with_vol_pooled"], d["spearman_with_vol_median_symbol"]
        lines.append(f"{bar} windows: Delta alpha {qs}; above 0.85 {d['share_above_0.85']:.1%}")
        lines.append(f"  rank correlation with EWMA volatility {rho:+.2f} (median symbol {rho_s:+.2f})")
        for base in ("hold", "trend"):
            lines.append(f"  {base}: none   {p(c[base]['none'])}")
            for rule in ("pdf", "q80", "q90"):
                r = c[base][rule]
                b = r["chaos_minus_vol"]
                lines.append(f"    {rule:<4} chaos  {p(r['chaos'])}")
                lines.append(f"         vol    {p(r['vol'])}")
                rm = r["random_median"]
                rs, rd = r["chaos_sharpe_rank_among_random"], r["chaos_drawdown_rank_among_random"]
                lines.append(
                    f"         random median Sharpe {rm['sharpe']:+.2f} DD {rm['max_drawdown']:+.1%}"
                )
                lines.append(
                    f"         chaos above random: Sharpe in {rs:.0%} of draws, drawdown in {rd:.0%}"
                )
                ro = r["rotated_median"]
                os_, od = r["chaos_sharpe_rank_among_rotated"], r["chaos_drawdown_rank_among_rotated"]
                lines.append(
                    f"         rotated median Sharpe {ro['sharpe']:+.2f} DD {ro['max_drawdown']:+.1%}"
                )
                lines.append(
                    f"         chaos above rotated: Sharpe in {os_:.0%} of draws, drawdown in {od:.0%}"
                )
                lines.append(
                    f"         chaos - vol: Sharpe {iv(b['sharpe'], False)}, DD {iv(b['max_drawdown'], True)}"
                )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MF-TDA targets 3 and 5 on Binance B-001 (2020-2025).")
    p.add_argument("target", choices=("vol", "filter", "direction"))
    p.add_argument("features")
    p.add_argument("processed")
    p.add_argument("--boots", type=int, default=BOOTS)
    p.add_argument("--draws", type=int, default=RANDOM_DRAWS)
    p.add_argument("--out")
    a = p.parse_args(argv)
    df = pl.read_parquet(a.features)
    if df.height and int(df["t_ms"].to_numpy().max()) >= be.DEV_END_MS:
        raise SystemExit("the features reach into the holdout")
    if a.target == "vol":
        res = vol_target(df, Path(a.processed), a.boots)
        text = compact_vol(res)
    elif a.target == "direction":
        res = direction_target(df, Path(a.processed), a.boots)
        text = compact_direction(res)
    else:
        res = filter_target(df, Path(a.processed), a.draws, a.boots)
        text = compact_filter(res)
    if a.out:
        path = Path(a.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=1) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
