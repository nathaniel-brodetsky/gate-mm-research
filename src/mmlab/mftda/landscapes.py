"""Landscapes of crashes on crypto: a pre-registered test of Gidea and Katz (2018), H-005 and H-006.

Gidea and Katz (Physica A 491, 2018) built point clouds of w = 50 daily log returns of four US indices,
took the Vietoris-Rips H1 persistence landscape of each, and reported that the L1 and L2 norms, and the
low-frequency spectral density of the norms in a 500-day rolling window, rose for 250 days before the
2000 and 2008 crashes (Kendall tau 0.89 and 1.00), with no null distribution and no comparison of
forecasts with volatility. Here the same construction on the four cryptocurrencies of Gidea et al.
(2018/2020): BTC, ETH, LTC and XRP perpetuals of Binance USD-M, daily closes at 00:00 UTC, 2020-2026.

- H-005 (their claim, with a null): the Kendall tau of the 250 days of low-frequency spectral density of
  the L1 norm that end the day before a crash onset is unusually high. Crash onsets are found by a fixed
  rule on the equal-weight index of the four. Statistic: the mean, over onsets, of the share of all
  scored days whose tau is lower; p from every circular shift of the onset dates.
- H-006 (forecast value beyond volatility): a 20% fall of the index within 30 days, daily decisions,
  walk-forward by year 2021-2026; ridge logistic regression on two realized volatilities, against the
  same plus the log L1 and L2 norms. Statistic: the mean log-loss gain; p from resampling whole quarters.

The landscape norms are exact: the layers of a landscape at any t are the tents of the bars, sorted, so
the sum over layers of the integral of lambda_k^p is the sum over bars of the integral of tent^p:
||lambda||_1 = sum of l^2 / 4 and ||lambda||_2 = (sum of l^3 / 12)^(1/2), l the bar lengths.

Usage:
    python -m mmlab.mftda.landscapes data/processed/B001_1h_h004 --out results/landscapes/gk_crypto.json \
        --series results/landscapes/gk_crypto_series.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import signal, stats

from mmlab.data_ingestion.binance_archive import holdout_allowed
from mmlab.mftda import binance_boost as bb
from mmlab.mftda import binance_explore as be
from mmlab.topology.persistence import rips_h1
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
Ints = NDArray[np.int64]
B = NDArray[np.bool_]

DAY_MS = be.DAY_MS
ASSETS = ("BTCUSDT", "ETHUSDT", "LTCUSDT", "XRPUSDT")  # the four of Gidea et al. on cryptocurrencies
CLOUD = 50  # days per point cloud (Gidea and Katz: 50; 100 as a check)
CLOUD_CHECK = 100
EWS_WINDOW = 500  # days of the rolling window for variance, ACF(1) and spectral density
TREND_DAYS = 250  # days over which Kendall tau measures the trend before a crash
LOW_BAND = 1 / 8  # the lowest eighth of the positive frequencies
GK_TAU = 0.89  # the smaller of the two values Gidea and Katz report
CRASH_FALL = 0.25  # an onset: the index closes 25% below its highest close of the 30 days before
CRASH_LOOKBACK = 30
CRASH_GAP = 90  # days after an onset before another can start
VOL_DAYS = 30  # realized volatility whose spectral density stands in for the VIX
HORIZON = 30  # H-006: a fall of FALL within HORIZON days
FALL = 0.20
VOL_SHORT, VOL_LONG = 10, 50
L2 = 0.1
TEST_YEARS = (2021, 2022, 2023, 2024, 2025, 2026)
ALPHA = 0.025  # each of H-005 and H-006
BOOTS = 10_000
SEED = 20261215
HYPOTHESES = ("H-005", "H-006")


def daily(processed: Path, assets: Sequence[str] = ASSETS) -> tuple[Ints, F]:
    """Days (00:00 UTC closes) where every asset has a complete day and the day before; their log returns."""
    frames = []
    for i, a in enumerate(assets):
        d = be.bars(be.hourly(processed / f"{a}.parquet"), 24)
        d = d.filter(pl.col("complete")).select("end", pl.col("close").log().alias(f"c{i}"))
        frames.append(d)
    j = frames[0]
    for f in frames[1:]:
        j = j.join(f, on="end", how="inner")
    j = j.sort("end")
    t = j["end"].to_numpy().astype(np.int64)
    c = np.column_stack([j[f"c{i}"].to_numpy() for i in range(len(assets))])
    keep = np.r_[False, np.diff(t) == DAY_MS]  # a return needs the close of the day before
    r = np.vstack([np.full((1, c.shape[1]), np.nan), np.diff(c, axis=0)])
    return t[keep], np.asarray(r[keep], dtype=np.float64)


def index_returns(r: F) -> F:
    """Log returns of an equal-weight index rebalanced daily."""
    return np.asarray(np.log(np.mean(np.exp(r), axis=1)), dtype=np.float64)


def landscape_norms(bars: F) -> tuple[float, float]:
    """L1 and L2 norms of the persistence landscape of `bars` (all layers), exactly."""
    if not len(bars):
        return 0.0, 0.0
    ell = bars[:, 1] - bars[:, 0]
    return float(np.sum(ell**2) / 4), float(np.sqrt(np.sum(ell**3) / 12))


def cloud_norms(r: F, w: int = CLOUD) -> tuple[F, F]:
    """Norms of the landscape of the cloud of the w rows ending at each day; NaN before the first."""
    l1 = np.full(len(r), np.nan)
    l2 = np.full(len(r), np.nan)
    for i in range(w - 1, len(r)):
        l1[i], l2[i] = landscape_norms(rips_h1(r[i - w + 1 : i + 1]))
    return l1, l2


def low_spectrum(x: F, band: float = LOW_BAND) -> float:
    """Mean periodogram over the lowest `band` of the positive frequencies (after Guttal et al. 2016)."""
    f, p = signal.periodogram(x, detrend="constant")
    pos = f > 0
    k = max(1, int(np.ceil(band * pos.sum())))
    return float(np.mean(p[pos][:k]))


def ews(x: F, window: int = EWS_WINDOW) -> dict[str, F]:
    """Variance, lag-1 autocorrelation and low-frequency spectral density in a rolling window."""
    out = {k: np.full(len(x), np.nan) for k in ("variance", "acf1", "spectrum")}
    for i in range(window - 1, len(x)):
        w = x[i - window + 1 : i + 1]
        if not np.isfinite(w).all():
            continue
        out["variance"][i] = float(np.var(w))
        out["acf1"][i] = float(np.corrcoef(w[:-1], w[1:])[0, 1])
        out["spectrum"][i] = low_spectrum(w)
    return out


def trend_tau(x: F, days: int = TREND_DAYS) -> F:
    """Kendall tau of the `days` values ending at each day against time; NaN if any is missing."""
    tau = np.full(len(x), np.nan)
    time = np.arange(days)
    for i in range(days - 1, len(x)):
        w = x[i - days + 1 : i + 1]
        if np.isfinite(w).all():
            tau[i] = float(stats.kendalltau(time, w).statistic)
    return tau


def realized_vol(r: F, days: int) -> F:
    v = np.full(len(r), np.nan)
    for i in range(days - 1, len(r)):
        v[i] = float(np.std(r[i - days + 1 : i + 1]))
    return v


def crash_onsets(t: Ints, level: F) -> Ints:
    """Indices of days whose close is CRASH_FALL below the highest close of the CRASH_LOOKBACK days before,
    at least CRASH_GAP days after the previous onset."""
    onsets: list[int] = []
    for i in range(len(t)):
        prior = (t >= t[i] - CRASH_LOOKBACK * DAY_MS) & (t < t[i])
        if not prior.any():
            continue
        if level[i] <= np.log(1 - CRASH_FALL) + level[prior].max() and (
            not onsets or t[i] - t[onsets[-1]] >= CRASH_GAP * DAY_MS
        ):
            onsets.append(i)
    return np.asarray(onsets, dtype=np.int64)


def mean_rank(score: F, events: Ints, scored: B) -> float:
    """Mean over events of the share of scored days whose score is lower than the event's."""
    ref = np.sort(score[scored])
    return float(np.mean(np.searchsorted(ref, score[events], side="left") / len(ref)))


def rotation_p(score: F, events: Ints, scored: B) -> dict[str, Any]:
    """The observed mean rank of the events and the share of circular shifts of the scored days that
    reach it (all shifts, the observed one included)."""
    idx = np.flatnonzero(scored)
    pos = np.searchsorted(idx, events)
    obs = mean_rank(score, events, scored)
    ranks = np.array([mean_rank(score, idx[(pos + k) % len(idx)], scored) for k in range(len(idx))])
    return {"mean_rank": obs, "p": float(np.mean(ranks >= obs)), "shifts": len(idx)}


def forward_fall(t: Ints, level: F, days: int = HORIZON, fall: float = FALL) -> F:
    """1 if the index closes `fall` below today's close within `days` days, 0 if not, NaN if the days
    are not all there."""
    y = np.full(len(t), np.nan)
    for i in range(len(t)):
        ahead = (t > t[i]) & (t <= t[i] + days * DAY_MS)
        if ahead.sum() < days:
            continue
        y[i] = float(level[ahead].min() <= level[i] + np.log(1 - fall))
    return y


def quarter_p(d: F, t: Ints, boots: int, seed: int) -> float:
    """One-sided p of mean(d) > 0 from resampling whole calendar quarters."""
    m = be.month_of(t)
    _, inv = np.unique(m // 3, return_inverse=True)
    sums = np.bincount(inv, weights=d)
    counts = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    k = len(sums)
    idx = rng.integers(0, k, (boots, k))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float((1 + np.sum(means <= 0)) / (boots + 1))


def h005(t: Ints, r: F, w: int = CLOUD) -> dict[str, Any]:
    """Gidea and Katz on the four assets: norms, rolling indicators, their trends, crash onsets, nulls."""
    level = np.cumsum(index_returns(r))
    l1, l2 = cloud_norms(r, w)
    vol = realized_vol(index_returns(r), VOL_DAYS)
    onsets = crash_onsets(t, level)
    taus: dict[str, F] = {}
    for name, x in (("L1", l1), ("L2", l2), ("vol", vol)):
        for ind, series in ews(x).items():
            taus[f"{name} {ind}"] = trend_tau(series)
    main = taus["L1 spectrum"]
    before = onsets - 1  # tau over the 250 days ending the day before the onset
    scored = np.isfinite(main)
    ok = before[(before >= 0) & scored[np.clip(before, 0, len(t) - 1)]]
    out: dict[str, Any] = {
        "cloud": w,
        "days": len(t),
        "first_day": str(np.datetime64(int(t[0]), "ms").astype("datetime64[D]")) if len(t) else None,
        "onsets": [str(np.datetime64(int(t[i]), "ms").astype("datetime64[D]")) for i in onsets],
        "scored_onsets": [str(np.datetime64(int(t[i + 1]), "ms").astype("datetime64[D]")) for i in ok],
        "scored_days": int(scored.sum()),
        "tau_before_onsets": {k: [float(v[i]) for i in ok] for k, v in taus.items()},
        "share_of_days_at_or_above_gk_tau": {
            k: float(np.mean(v[np.isfinite(v)] >= GK_TAU)) if np.isfinite(v).any() else None
            for k, v in taus.items()
        },
    }
    if len(ok) and scored.any():
        out["test"] = rotation_p(main, ok, scored)
        out["test"]["accepted"] = bool(out["test"]["p"] <= ALPHA)
        vs = np.isfinite(taus["vol spectrum"])
        okv = ok[vs[ok]]
        if len(okv):
            out["vol_analog"] = rotation_p(taus["vol spectrum"], okv, vs)
    out["series"] = {"L1": l1, "L2": l2, "tau_L1_spectrum": main, "tau_vol_spectrum": taus["vol spectrum"]}
    return out


def h006(t: Ints, r: F, boots: int = BOOTS, seed: int = SEED) -> dict[str, Any]:
    ri = index_returns(r)
    level = np.cumsum(ri)
    l1, l2 = cloud_norms(r, CLOUD)
    y = forward_fall(t, level)
    base = np.column_stack([np.log(realized_vol(ri, VOL_SHORT)), np.log(realized_vol(ri, VOL_LONG))])
    norms = np.column_stack([np.log(np.maximum(l1, 1e-12)), np.log(np.maximum(l2, 1e-12))])
    ok = np.isfinite(y) & np.isfinite(base).all(1) & np.isfinite(norms).all(1)
    tk, yk = t[ok], y[ok].astype(np.int64)
    p_base, m_b = be.walk_forward(tk, base[ok], yk, HORIZON, TEST_YEARS, l2=L2)
    p_both, m_n = be.walk_forward(tk, np.hstack([base, norms])[ok], yk, HORIZON, TEST_YEARS, l2=L2)
    p_norm, m_o = be.walk_forward(tk, norms[ok], yk, HORIZON, TEST_YEARS, l2=L2)
    keep = m_b & m_n & m_o
    out: dict[str, Any] = {"decisions": int(keep.sum())}
    if not keep.any():
        return out | {"accepted": False}
    yt = yk[keep]
    lb = bb.binary_loss(p_base[keep], yt)
    ln = bb.binary_loss(p_both[keep], yt)
    d = lb - ln
    p = quarter_p(d, tk[keep], boots, seed)
    return out | {
        "events": int(yt.sum()),
        "base_rate": float(yt.mean()),
        "log_loss": {
            "volatility": float(lb.mean()),
            "volatility+norms": float(ln.mean()),
            "norms": float(bb.binary_loss(p_norm[keep], yt).mean()),
        },
        "auc": {
            "volatility": auc(p_base[keep], yt),
            "volatility+norms": auc(p_both[keep], yt),
            "norms": auc(p_norm[keep], yt),
        },
        "gain": float(d.mean()),
        "gain_by_year": {
            str(y_): float(d[be.year_of(tk[keep]) == y_].mean()) for y_ in np.unique(be.year_of(tk[keep]))
        },
        "p": p,
        "accepted": bool(p <= ALPHA),
        "boots": boots,
        "seed": seed,
    }


def run(processed: Path, boots: int = BOOTS) -> tuple[dict[str, Any], pl.DataFrame]:
    t, r = daily(processed)
    a = h005(t, r)
    series = a.pop("series")
    check = h005(t, r, CLOUD_CHECK)
    check.pop("series")
    res = {
        "assets": list(ASSETS),
        "last_day": str(np.datetime64(int(t[-1]), "ms").astype("datetime64[D]")) if len(t) else None,
        "H-005": a,
        "H-005 cloud 100 (reported only)": check,
        "H-006": h006(t, r, boots),
    }
    frame = pl.DataFrame({"t_ms": t, "index_log_return": index_returns(r), **series})
    return res, frame


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Gidea and Katz on crypto: H-005 and H-006.")
    p.add_argument("processed")
    p.add_argument("--out", required=True)
    p.add_argument("--series", default=None)
    p.add_argument("--hypotheses", default="hypotheses")
    p.add_argument("--boots", type=int, default=BOOTS)
    a = p.parse_args(argv)
    for h in HYPOTHESES:
        if why := holdout_allowed(h, Path(a.hypotheses)):
            print(f"refused: {why}", file=sys.stderr)
            return 2
    res, frame = run(Path(a.processed), a.boots)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    if a.series:
        Path(a.series).parent.mkdir(parents=True, exist_ok=True)
        frame.write_csv(a.series)
    for key in ("H-005", "H-005 cloud 100 (reported only)"):
        h = res[key]
        print(f"## {key}: {h['days']} days from {h['first_day']}, scored {h['scored_days']}")
        print("onsets", h["onsets"], "scored", h["scored_onsets"])
        print("tau before onsets (L1 spectrum)", [round(v, 2) for v in h["tau_before_onsets"]["L1 spectrum"]])
        print("share of days with tau >= 0.89", h["share_of_days_at_or_above_gk_tau"])
        print("test", h.get("test"), "vol analog", h.get("vol_analog"))
    print("## H-006", json.dumps(res["H-006"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
