"""Takens embeddings of six hourly series of the B-001 contracts (docs/takens-plan.md).

Step 1 (`select`): the delay and the dimension of the embedding of each series, chosen once from the
windows of 2020-2023, before any label is read.

Series, one value an hour, from the hourly klines: the log return of the close; its absolute value; the
range log(high / low); the log quote volume; the log trade count; the taker-buy share of the volume. A
window is the 256 hours before a decision at 00:00 UTC, with every hour present and every value finite.
Each series is standardised within the window, so its embedding sees the shape, not the level or scale.

Delay: the average mutual information of x[t] and x[t + lag] (8 equal-count bins) in excess of the same
with the lagged copy shuffled (the estimator's bias), averaged over the windows. If the excess at lag 1 is
below 0.01 nats the series has no dependence to tune for, and the delay is 1. Otherwise it is the first
local minimum of the excess over lags 1-24 (Fraser and Swinney), else the first lag at which the excess
falls below 1/e of its value at lag 1, else 24.

Dimension: the share of false nearest neighbours (Kennel, Brown and Abarbanel: R_tol 10, A_tol 2,
neighbours at least 24 hours apart), averaged over the windows; the smallest m from 2 to 7 with at most 5%
false, else the m with the fewest false neighbours: with 256 points a noisy series never gets to 5%, and
beyond a few coordinates its cloud is so sparse that the share rises again.

Step 2 (`forecast`): the forecast test. Each window gives, for each series embedded at its step-1 delay and
dimension, H0 (total, longest, entropy) and H1 (total, longest, count, entropy), the correlation dimension
(Grassberger and Procaccia: the slope of log C(r) over log r where C runs from 1% to 20% of the pairs at
least 24 hours apart) and the error of a 5-nearest-neighbour forecast of the next hour (Sugihara and May);
and the same topology and correlation dimension for the joint cloud of the six standardised series, hour by
hour: 62 Takens features. Baselines, from the raw window: each series' mean, standard deviation, last 24
hours against the window mean and autocorrelations at lags 1 and 24; for returns also EWMA volatility
(lambda 0.94), realised volatility over 24 and 168 hours, the return over 24 and 168 hours, skewness and
excess kurtosis: 37. Target: the contract's own fall of 5% within a day, 10% and 20% within 7 days, from
its hourly closes; pooled over the 10 contracts, walk-forward by year 2021-2025, ridge logistic regression
with its penalty chosen on the last fifth of the training decisions. Gain = mean log-loss gain of
baselines plus Takens features over baselines, interval from resampling whole months at 1 - 0.05/3. A cell
is a candidate if its gain is at least 0.005 nats with the interval above zero and the model with Takens
features beats a constant forecast of the training base rate. Reported, not deciding: Takens features
alone, the gain of each series' features alone over the baselines, the gain by year, and the smallest gain
each cell could detect with 80% power.

Usage:
    python -m mmlab.mftda.takens select data/processed/B001_1h --out results/takens/embedding.json \
        --workers 10
    python -m mmlab.mftda.takens forecast data/processed/B001_1h --embedding results/takens/embedding.json \
        --out results/takens/forecast.json --features data/interim/takens_B001.parquet --workers 24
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
from scipy import stats

from mmlab.mftda import binance_explore as be
from mmlab.mftda import lab
from mmlab.mftda import networks as nw
from mmlab.mftda import orderbook as ob
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
Ints = NDArray[np.int64]

HOUR_MS = be.HOUR_MS
DAY_MS = be.DAY_MS
NODES = nw.NODES
SERIES = ("ret", "absret", "range", "logvol", "logcount", "taker")
WINDOW = 256
SELECT_END_MS = 1704067200000  # 2024-01-01T00:00Z: step 1 reads no decision from here on
MAX_LAG = 24
BINS = 8
NO_DEPENDENCE = 0.01  # nats of excess mutual information at lag 1
DIMS = (2, 3, 4, 5, 6, 7)
R_TOL = 10.0
A_TOL = 2.0
FNN_MAX = 0.05
THEILER = 24  # hours
SEED = 20261222


# ---------------------------------------------------------------- data


def hourly(path: Path, end_ms: int) -> tuple[Ints, F]:
    """Open times of a dense hourly grid and the six series on it (NaN where an hour or a value is
    missing); no hour from end_ms on."""
    h = (
        pl.read_parquet(
            path,
            columns=[
                "open_time",
                "high",
                "low",
                "close",
                "volume",
                "quote_volume",
                "count",
                "taker_buy_volume",
            ],
        )
        .filter((pl.col("open_time") % HOUR_MS == 0) & (pl.col("open_time") < end_ms))
        .unique("open_time", keep="first")
        .sort("open_time")
    )
    ot = h["open_time"].to_numpy().astype(np.int64)
    if len(ot) == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, len(SERIES)))
    t = np.arange(int(ot[0]), int(ot[-1]) + HOUR_MS, HOUR_MS, dtype=np.int64)
    pos = (ot - t[0]) // HOUR_MS

    def col(name: str) -> F:
        out = np.full(len(t), np.nan)
        out[pos] = h[name].to_numpy().astype(np.float64)
        return out

    with np.errstate(divide="ignore", invalid="ignore"):
        logc = np.log(col("close"))
        ret = np.concatenate([[np.nan], np.diff(logc)])
        hi, lo = col("high"), col("low")
        qv, cnt, vol, tb = col("quote_volume"), col("count"), col("volume"), col("taker_buy_volume")
        x = np.column_stack(
            [
                ret,
                np.abs(ret),
                np.where((hi > 0) & (lo > 0), np.log(hi / lo), np.nan),
                np.where(qv > 0, np.log(qv), np.nan),
                np.where(cnt > 0, np.log(cnt), np.nan),
                np.where(vol > 0, tb / vol, np.nan),
            ]
        )
    x[~np.isfinite(x)] = np.nan
    return t, x


def decisions(t: Ints, x: F, end_ms: int, window: int = WINDOW) -> Ints:
    """Grid positions k of the decisions at 00:00 UTC before end_ms whose window, hours k - window to
    k - 1, holds every series."""
    if len(t) <= window:
        return np.empty(0, dtype=np.int64)
    ok = np.isfinite(x).all(axis=1).astype(np.int64)
    run = np.concatenate([[0], np.cumsum(ok)])
    k = np.arange(window, len(t), dtype=np.int64)
    tk = t[k]
    full = (run[k] - run[k - window]) == window
    keep = full & (tk % DAY_MS == 0) & (tk < end_ms)
    return np.asarray(k[keep], dtype=np.int64)


def standardise(v: F) -> F | None:
    sd, mean = float(np.std(v)), float(np.mean(v))
    if not math.isfinite(sd) or sd <= 1e-9 * max(1.0, abs(mean)):  # constant up to rounding
        return None
    return np.asarray((v - mean) / sd, dtype=np.float64)


# ---------------------------------------------------------------- delay


def _mi(a: Ints, b: Ints, bins: int) -> float:
    joint = np.bincount(a * bins + b, minlength=bins * bins).reshape(bins, bins).astype(np.float64)
    p = joint / joint.sum()
    pa, pb = p.sum(axis=1), p.sum(axis=0)
    nz = p > 0
    return float(np.sum(p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz])))


def ami_excess(x: F, rng: np.random.Generator, max_lag: int = MAX_LAG, bins: int = BINS) -> F:
    """Mutual information of x[t] and x[t + lag], lags 1..max_lag, over equal-count bins of the window,
    minus the same with the lagged copy shuffled."""
    ranks = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    b = (ranks * bins // len(x)).astype(np.int64)
    out = np.empty(max_lag)
    for lag in range(1, max_lag + 1):
        a, c = b[:-lag], b[lag:]
        out[lag - 1] = _mi(a, c, bins) - _mi(a, rng.permutation(c), bins)
    return out


def choose_delay(excess: F) -> tuple[int, str]:
    """The delay from the mean excess curve (index 0 = lag 1) and the rule that gave it."""
    e = np.asarray(excess, dtype=np.float64)
    if not np.isfinite(e[0]) or e[0] < NO_DEPENDENCE:
        return 1, "no dependence"
    for i in range(len(e) - 1):
        left = e[i - 1] if i > 0 else math.inf
        if e[i] < left and e[i] <= e[i + 1]:
            return i + 1, "first minimum"
    below = np.flatnonzero(e < e[0] / math.e)
    if len(below):
        return int(below[0]) + 1, "1/e"
    return len(e), "cap"


# ---------------------------------------------------------------- dimension


def fnn(x: F, dims: Sequence[int], delay: int, theiler: int = THEILER) -> F:
    """Share of false nearest neighbours for each m in dims (going from m to m + 1 coordinates)."""
    ra = float(np.std(x))
    out = np.full(len(dims), np.nan)
    for j, m in enumerate(dims):
        n = len(x) - m * delay
        if n < 2 * theiler + 2 or ra <= 0:
            continue
        pts = np.column_stack([x[i * delay : i * delay + n] for i in range(m)])
        nxt = x[m * delay : m * delay + n]
        d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
        idx = np.arange(n)
        d2[np.abs(idx[:, None] - idx[None, :]) < theiler] = np.inf
        nn = np.argmin(d2, axis=1)
        rm2 = d2[idx, nn]
        valid = np.isfinite(rm2)
        if not valid.any():
            continue
        diff = np.abs(nxt - nxt[nn])
        rm = np.sqrt(rm2)
        with np.errstate(divide="ignore", invalid="ignore"):
            first = np.where(rm > 0, diff / rm > R_TOL, diff > 0)
        second = np.sqrt(rm2 + diff**2) / ra > A_TOL
        out[j] = float(np.mean((first | second)[valid]))
    return out


def choose_dim(share: F) -> tuple[int, str]:
    """The dimension from the mean share of false neighbours (aligned with DIMS): the smallest m with at
    most FNN_MAX false, else the m with the lowest share (the smallest on a tie)."""
    seen = [(float(s), m) for m, s in zip(DIMS, share, strict=True) if math.isfinite(float(s))]
    if not seen:
        return DIMS[-1], "no windows"
    for s, m in seen:
        if s <= FNN_MAX:
            return m, f"false neighbours <= {FNN_MAX:.0%}"
    return min(seen)[1], "lowest share"


# ---------------------------------------------------------------- select


def _windows(path: Path, end_ms: int) -> tuple[Ints, F, Ints]:
    t, x = hourly(path, end_ms)
    return t, x, decisions(t, x, end_ms)


def _delay_pass(task: tuple[str, str, int, int]) -> dict[str, Any]:
    path, symbol, end_ms, seed = task
    t, x, ks = _windows(Path(path), end_ms)
    sums = np.zeros((len(SERIES), MAX_LAG))
    counts = np.zeros(len(SERIES), dtype=np.int64)
    rng = np.random.default_rng([seed, sum(symbol.encode())])
    for k in ks:
        w = x[k - WINDOW : k]
        for j in range(len(SERIES)):
            z = standardise(w[:, j])
            if z is None:
                continue
            sums[j] += ami_excess(z, rng)
            counts[j] += 1
    first = int(t[ks[0]]) if len(ks) else None
    last = int(t[ks[-1]]) if len(ks) else None
    return {
        "symbol": symbol,
        "sums": sums,
        "counts": counts,
        "decisions": len(ks),
        "first": first,
        "last": last,
    }


def _dim_pass(task: tuple[str, str, int, tuple[int, ...]]) -> dict[str, Any]:
    path, symbol, end_ms, delays = task
    _, x, ks = _windows(Path(path), end_ms)
    sums = np.zeros((len(SERIES), len(DIMS)))
    counts = np.zeros((len(SERIES), len(DIMS)), dtype=np.int64)
    for k in ks:
        w = x[k - WINDOW : k]
        for j in range(len(SERIES)):
            z = standardise(w[:, j])
            if z is None:
                continue
            s = fnn(z, DIMS, delays[j])
            ok = np.isfinite(s)
            sums[j, ok] += s[ok]
            counts[j, ok] += 1
    return {"symbol": symbol, "sums": sums, "counts": counts}


def _map(fn: Any, tasks: list[Any], workers: int) -> list[Any]:
    if workers <= 1:
        return [fn(task) for task in tasks]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(fn, tasks))


def select(
    processed: Path,
    nodes: Sequence[str] = NODES,
    end_ms: int = SELECT_END_MS,
    workers: int = 1,
    seed: int = SEED,
) -> dict[str, Any]:
    paths = [(str(processed / f"{s}.parquet"), s) for s in nodes]
    first = _map(_delay_pass, [(p, s, end_ms, seed) for p, s in paths], workers)
    ami_sum = sum((r["sums"] for r in first), np.zeros((len(SERIES), MAX_LAG)))
    ami_n = sum((r["counts"] for r in first), np.zeros(len(SERIES), dtype=np.int64))
    ami = ami_sum / np.maximum(ami_n, 1)[:, None]
    delays = [choose_delay(ami[j]) for j in range(len(SERIES))]
    tau = tuple(d for d, _ in delays)
    second = _map(_dim_pass, [(p, s, end_ms, tau) for p, s in paths], workers)
    f_sum = sum((r["sums"] for r in second), np.zeros((len(SERIES), len(DIMS))))
    f_n = sum((r["counts"] for r in second), np.zeros((len(SERIES), len(DIMS)), dtype=np.int64))
    share = np.where(f_n > 0, f_sum / np.maximum(f_n, 1), np.nan)
    out: dict[str, Any] = {
        "config": {
            "nodes": list(nodes),
            "series": list(SERIES),
            "window_hours": WINDOW,
            "decisions_before_ms": end_ms,
            "max_lag": MAX_LAG,
            "bins": BINS,
            "no_dependence_nats": NO_DEPENDENCE,
            "dims": list(DIMS),
            "r_tol": R_TOL,
            "a_tol": A_TOL,
            "fnn_max": FNN_MAX,
            "theiler_hours": THEILER,
            "seed": seed,
        },
        "contracts": {
            r["symbol"]: {"decisions": r["decisions"], "first_ms": r["first"], "last_ms": r["last"]}
            for r in first
        },
        "series": {},
    }
    for j, name in enumerate(SERIES):
        m, m_rule = choose_dim(share[j])
        out["series"][name] = {
            "windows": int(ami_n[j]),
            "delay": tau[j],
            "delay_rule": delays[j][1],
            "dim": m,
            "dim_rule": m_rule,
            "ami_excess": [round(float(v), 6) for v in ami[j]],
            "false_neighbours": {str(d): round(float(v), 6) for d, v in zip(DIMS, share[j], strict=True)},
        }
    return out


def compact(res: dict[str, Any]) -> str:
    lines = [f"{'series':<9} {'windows':>7} {'delay':>5}  {'rule':<14} {'dim':>3}  rule; excess lag 1; fnn"]
    for name, s in res["series"].items():
        fn = " ".join(f"{v:.3f}" for v in s["false_neighbours"].values())
        lines.append(
            f"{name:<9} {s['windows']:>7} {s['delay']:>5}  {s['delay_rule']:<14} {s['dim']:>3}  "
            f"{s['dim_rule']}; {s['ami_excess'][0]:.4f}; {fn}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------- step 2: features


TEST_END_MS = 1767225600000  # 2026-01-01T00:00Z: step 2 reads no hour from here on
FIRST_YEAR = 2020
CELLS = nw.CELLS
TEST_YEARS = nw.TEST_YEARS
MIN_GAIN = 0.005
LEVEL = 1.0 - 0.05 / len(CELLS)
BOOTS = 2000
TEST_SEED = 20261223
NN_K = 5
CD_SHARES = (0.01, 0.02, 0.05, 0.10, 0.20)
LAMBDA = 0.94
TOPO = ob.TOPO
PER = (*TOPO, "corr_dim", "nn_error")
JOINT = (*TOPO, "corr_dim")
BASE_PER = ("mean", "sd", "last24", "acf1", "acf24")
BASE_RET = ("ewma_vol", "rv24", "rv168", "ret24", "ret168", "skew", "kurt")
MODELS = ("base", "takens", "both")


def takens_columns(series: Sequence[str] = SERIES) -> list[str]:
    cols = [f"{s}_{f}" for s in series for f in PER]
    return cols + [f"joint_{f}" for f in JOINT] if tuple(series) == SERIES else cols


def base_columns() -> list[str]:
    return [f"b_{s}_{f}" for s in SERIES for f in BASE_PER] + [f"b_ret_{f}" for f in BASE_RET]


def embedding(path: Path) -> dict[str, tuple[int, int]]:
    """Delay and dimension of each series from step 1's output."""
    res = json.loads(Path(path).read_text())
    return {s: (int(res["series"][s]["delay"]), int(res["series"][s]["dim"])) for s in SERIES}


def embed(z: F, dim: int, delay: int) -> F:
    n = len(z) - (dim - 1) * delay
    return np.column_stack([z[i * delay : i * delay + n] for i in range(dim)])


def corr_dim(points: F, theiler: int = THEILER) -> float:
    """Slope of log C(r) over log r between the radii that hold 1% and 20% of the pairs of points at
    least `theiler` rows apart (rows are hours in order)."""
    n = len(points)
    i, j = np.triu_indices(n, k=max(theiler, 1))
    if len(i) < 100:
        return math.nan
    d = np.sqrt(((points[i] - points[j]) ** 2).sum(-1))
    r = np.quantile(d, CD_SHARES)
    ok = r > 0
    if ok.sum() < 3:
        return math.nan
    return float(np.polyfit(np.log(r[ok]), np.log(np.asarray(CD_SHARES)[ok]), 1)[0])


def nn_error(z: F, dim: int, delay: int, k: int = NN_K) -> float:
    """Log of the mean squared error of a k-nearest-neighbour forecast of the hour after each embedded
    point, second half from the first, over the variance: below 0 if the embedding holds determinism,
    near 0 for noise."""
    pts = embed(z[:-1], dim, delay)
    target = z[(dim - 1) * delay + 1 :]
    half = len(pts) // 2
    if half <= k:
        return math.nan
    d = ((pts[half:, None, :] - pts[None, :half, :]) ** 2).sum(-1)
    pred = target[:half][np.argsort(d, axis=1)[:, :k]].mean(axis=1)
    q = target[half:]
    v = float(np.var(q))
    return float(np.log(max(float(np.mean((q - pred) ** 2)), 1e-12) / v)) if v > 0 else math.nan


def _acf(v: F, lag: int) -> float:
    a, b = v[:-lag] - v.mean(), v[lag:] - v.mean()
    den = float(np.sum((v - v.mean()) ** 2))
    return float(np.sum(a * b) / den) if den > 0 else 0.0


def baselines(w: F) -> list[float]:
    """The 37 baselines of a raw window (hours in rows, SERIES in columns)."""
    out: list[float] = []
    for j in range(len(SERIES)):
        v = w[:, j]
        out += [float(v.mean()), float(v.std()), float(v[-24:].mean() - v.mean()), _acf(v, 1), _acf(v, 24)]
    r = w[:, 0]
    s2 = float(np.mean(r[:24] ** 2))
    for x in r:
        s2 = LAMBDA * s2 + (1 - LAMBDA) * float(x) ** 2
    out += [
        math.sqrt(s2),
        float(np.sqrt(np.sum(r[-24:] ** 2))),
        float(np.sqrt(np.sum(r[-168:] ** 2))),
        float(np.sum(r[-24:])),
        float(np.sum(r[-168:])),
        float(stats.skew(r)),
        float(stats.kurtosis(r)),
    ]
    return out


def takens_features(w: F, params: dict[str, tuple[int, int]]) -> list[float]:
    """The 62 Takens features of a raw window."""
    out: list[float] = []
    zs: list[F] = []
    for j, s in enumerate(SERIES):
        z = standardise(w[:, j])
        if z is None:
            out += [math.nan] * len(PER)
            continue
        zs.append(z)
        delay, dim = params[s]
        pts = embed(z, dim, delay)
        out += [*ob.topology(pts), corr_dim(pts), nn_error(z, dim, delay)]
    if len(zs) == len(SERIES):
        joint = np.column_stack(zs)
        out += [*ob.topology(joint), corr_dim(joint)]
    else:
        out += [math.nan] * len(JOINT)
    return out


def _rows(task: tuple[str, str, int, dict[str, tuple[int, int]]]) -> pl.DataFrame:
    path, symbol, year, params = task
    t, x = hourly(Path(path), TEST_END_MS)
    ks = decisions(t, x, TEST_END_MS)
    ks = ks[(t[ks] >= be.year_start_ms(year)) & (t[ks] < be.year_start_ms(year + 1))] if len(ks) else ks
    cols = ["t_ms", *base_columns(), *takens_columns()]
    rows = []
    for k in ks:
        w = x[k - WINDOW : k]
        rows.append([float(t[k]), *baselines(w), *takens_features(w, params)])
    df = pl.DataFrame(
        np.asarray(rows, dtype=np.float64).reshape(len(rows), len(cols)), schema=cols, orient="row"
    )
    df = df.with_columns(pl.col("t_ms").cast(pl.Int64), pl.lit(symbol).alias("symbol"))
    for days, fall in CELLS:
        df = df.with_columns(
            pl.Series(
                nw.label_name(days, fall),
                [nw.labels(x[:, 0], int(k), days, fall) for k in ks],
                dtype=pl.Float64,
            )
        )
    return df


def features(
    processed: Path, params: dict[str, tuple[int, int]], nodes: Sequence[str] = NODES, workers: int = 1
) -> pl.DataFrame:
    tasks = [
        (str(processed / f"{s}.parquet"), s, y, params)
        for s in nodes
        for y in range(FIRST_YEAR, TEST_YEARS[-1] + 1)
    ]
    parts: list[pl.DataFrame] = [p for p in _map(_rows, tasks, workers) if p.height]
    out: pl.DataFrame = pl.concat(parts, how="vertical").sort("t_ms", "symbol")
    return out


# ---------------------------------------------------------------- step 2: test


def walk(df: pl.DataFrame, y_col: str, days: int, boots: int, seed: int) -> dict[str, Any]:
    base, tak = base_columns(), takens_columns()
    sub = df.select("t_ms", *base, *tak, y_col).drop_nulls().drop_nans().sort("t_ms")
    t = sub["t_ms"].to_numpy().astype(np.int64)
    y = sub[y_col].to_numpy().astype(np.int64)
    sets: dict[str, list[str]] = {"base": base, "takens": tak, "both": [*base, *tak]}
    sets.update({f"base+{s}": [*base, *takens_columns((s,))] for s in SERIES})
    sets["base+joint"] = [*base, *[f"joint_{f}" for f in JOINT]]
    probs = {m: np.full(len(t), np.nan) for m in (*sets, "constant")}
    for year in TEST_YEARS:
        lo, hi = be.year_start_ms(year), be.year_start_ms(year + 1)
        test, train = (t >= lo) & (t < hi), t + days * DAY_MS <= lo
        if not test.any() or len(np.unique(y[train])) < 2:
            continue
        for m, cols in sets.items():
            xm = sub.select(cols).to_numpy()
            probs[m][test] = nw.fit_predict(xm[train], y[train], t[train], xm[test], days)[0]
        probs["constant"][test] = float(y[train].mean())
    keep = np.isfinite(probs["base"])
    if not keep.any():
        return {"decisions": 0, "events": 0, "candidate": False}
    tk, yk = t[keep], y[keep]
    losses = {m: lab.log_losses(np.column_stack([1 - p[keep], p[keep]]), yk) for m, p in probs.items()}
    months, years = be.month_of(tk), be.year_of(tk)
    d = losses["base"] - losses["both"]
    gain = be.month_bootstrap(d, months, boots, seed, LEVEL)
    beats_constant = bool(losses["both"].mean() < losses["constant"].mean())
    candidate = gain["gain"] >= MIN_GAIN and gain["lo"] > 0 and beats_constant
    return {
        "decisions": len(tk),
        "dropped": int(len(df.filter(pl.col(y_col).is_not_null() & pl.col(y_col).is_not_nan())) - len(sub)),
        "events": int(yk.sum()),
        "base_rate": float(yk.mean()),
        "models": {
            m: {
                "log_loss": float(losses[m].mean()),
                "auc": auc(probs[m][keep], yk) if m != "constant" else 0.5,
            }
            for m in probs
        },
        "gain": gain,
        "detectable_gain": ob.detectable(gain, LEVEL),
        "beats_constant": beats_constant,
        "takens_vs_base": be.month_bootstrap(
            losses["base"] - losses["takens"], months, boots, seed + 1, LEVEL
        ),
        "gain_by_series": {
            m.split("+", 1)[1]: float((losses["base"] - losses[m]).mean())
            for m in sets
            if m.startswith("base+")
        },
        "gain_by_year": {int(yr): float(d[years == yr].mean()) for yr in np.unique(years)},
        "candidate": bool(candidate),
    }


def forecast(
    processed: Path,
    embedding_path: Path,
    nodes: Sequence[str] = NODES,
    workers: int = 1,
    boots: int = BOOTS,
) -> tuple[dict[str, Any], pl.DataFrame]:
    params = embedding(embedding_path)
    df = features(processed, params, nodes, workers)
    res: dict[str, Any] = {
        "config": {
            "nodes": list(nodes),
            "embedding": {s: {"delay": d, "dim": m} for s, (d, m) in params.items()},
            "baselines": base_columns(),
            "takens": takens_columns(),
            "cells": [list(c) for c in CELLS],
            "test_years": list(TEST_YEARS),
            "hours_before_ms": TEST_END_MS,
            "level": LEVEL,
            "min_gain": MIN_GAIN,
            "seed": TEST_SEED,
        },
        "rows": df.height,
        "rows_by_contract": {s: int(n) for s, n in df.group_by("symbol").len().sort("symbol").iter_rows()},
        "cells": {},
    }
    for k, (days, fall) in enumerate(CELLS):
        name = nw.label_name(days, fall)
        res["cells"][name] = walk(df, name, days, boots, TEST_SEED + k)
    res["candidates"] = [n for n, v in res["cells"].items() if v["candidate"]]
    return res, df


def compact_test(res: dict[str, Any]) -> str:
    lines = [f"rows {res['rows']}: " + ", ".join(f"{s[:-4]} {n}" for s, n in res["rows_by_contract"].items())]
    for name, v in res["cells"].items():
        if not v["decisions"]:
            lines.append(f"{name}: no decisions")
            continue
        m, g, tg = v["models"], v["gain"], v["takens_vs_base"]
        lines.append(
            f"{name:<9} n {v['decisions']:>6} (dropped {v['dropped']}) events {v['events']:>5}"
            f" ({v['base_rate']:.3f})  auc base {m['base']['auc']:.3f} both {m['both']['auc']:.3f}"
            f" takens {m['takens']['auc']:.3f}"
        )
        lines.append(
            f"    gain {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]"
            f"  detectable {v['detectable_gain']:.4f}"
            f"  takens-base {tg['gain']:+.4f}  | constant {m['constant']['log_loss']:.4f}"
            f" base {m['base']['log_loss']:.4f} both {m['both']['log_loss']:.4f}"
        )
        lines.append("    by series: " + ", ".join(f"{s} {d:+.4f}" for s, d in v["gain_by_series"].items()))
        lines.append("    by year: " + ", ".join(f"{y} {d:+.4f}" for y, d in v["gain_by_year"].items()))
    lines.append(f"candidates: {', '.join(res['candidates']) or 'none'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Takens embeddings of six hourly series of B-001.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="step 1: delay and dimension of each series from 2020-2023")
    s.add_argument("processed", help="data/processed/B001_1h")
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--nodes", default=",".join(NODES), help="contracts, comma-separated")
    s2 = sub.add_parser("forecast", help="step 2: Takens features against the contracts' falls")
    s2.add_argument("processed", help="data/processed/B001_1h")
    s2.add_argument("--embedding", required=True, help="results/takens/embedding.json from step 1")
    s2.add_argument("--out", required=True)
    s2.add_argument("--features", help="parquet of the rows, for inspection")
    s2.add_argument("--workers", type=int, default=1)
    s2.add_argument("--boots", type=int, default=BOOTS)
    s2.add_argument("--nodes", default=",".join(NODES), help="contracts, comma-separated")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.cmd == "select":
        res = select(Path(a.processed), tuple(a.nodes.split(",")), workers=a.workers)
        out.write_text(json.dumps(res, indent=1) + "\n")
        print(compact(res))
        return 0
    res, df = forecast(Path(a.processed), Path(a.embedding), tuple(a.nodes.split(",")), a.workers, a.boots)
    if a.features:
        Path(a.features).parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(a.features)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(compact_test(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
