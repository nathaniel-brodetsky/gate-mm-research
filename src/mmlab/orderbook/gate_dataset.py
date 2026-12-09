"""The full Gate order book, step 2: the development dataset (docs/gatebook-plan.md).

Six hours a day are drawn for 2021-08-01 to 2023-08-31 (seed 20261226; a day's hours depend on the seed
and the day alone; the same hours for every market). Each drawn hour of each market is replayed once,
checked against its slices by the rule of step 1 (`gate_survey.good`), and, if good, gives a row at each
decision: every whole minute from hh:06 to hh:54, the book taken just before the first update at or after
that time. Nothing of the held-out months (from 2023-09-01) is read: no book of them, and no label whose
horizon reaches into them.

Baselines (per row): the spread in basis points of the mid; the imbalance (bid - ask) / (bid + ask) of the
sizes at the 1, 5 and 10 best levels; the log size within 20 bps of the mid on each side; the order-flow
imbalance at the best level (Cont, Kukanov and Stoikov) over 10, 60 and 300 s, over the mean best size of
the window; the log change of the mid over 10, 60 and 300 s and its realised volatility from 1-second
changes over 60 and 300 s; the hour of day as sine and cosine; and from Binance's 5-minute bars of the
same coin, the log return over 1, 4 and 24 hours and the realised volatility over 1 and 24 hours.

Topology (per row):
- the profile of each side, the share of its size within 20 bps in bins of 0.5 bps: the 0-dimensional
  persistence of its superlevel sets (walls) and of its sublevel sets (holes), each as the total, the
  longest bar, the bars over 0.02 and the entropy (16);
- the cloud of levels within 20 bps, each a point (signed distance from the mid in bps, log10 size), both
  coordinates standardised: H0 and H1 of its alpha complex, as H0 total and longest and H1 total, longest,
  count and entropy (6);
- the cloud of the top of the book over the last 300 seconds, one point a second (1-second mid change,
  spread, imbalance at the best level), each standardised: H0 and H1 as in the order-book track (7).

Labels (per row; none if the horizon is not covered):
- dir_H: the mid at t + H against the mid at t: 0 lower, 1 equal, 2 higher; H = 10, 60, 300 s from the
  replayed book, H = 1, 4, 24 h from Binance's 5-minute closes;
- fill_bid_H, fill_ask_H, H = 10, 60, 300 s: a resting order at the best price at t would have filled,
  meaning the other side reached its price (the best ask fell to the bid, or the best bid rose to the ask),
  which the book allows only once that level is gone;
- vol_H: the range of the mid over (t, t + H] is more than twice its range over (t - H, t]; from the book
  for H up to 300 s and from Binance's 5-minute highs and lows for 1, 4 and 24 h;
- spread_H, H = 10, 60, 300 s: the widest spread over (t, t + H] is more than twice the mean spread of the
  300 s before t.

Usage:
    python -m mmlab.orderbook.gate_dataset --markets BTC_USDT,ETH_USDT --root data/raw/gate_dataset \\
        --binance data/processed/B001_5m --out data/interim/gatebook/dev.parquet \\
        --summary results/gatebook/dataset.json --workers 12
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import random
import shutil
import sys
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import gudhi
import numpy as np
import polars as pl
from numpy.typing import NDArray

from mmlab.data_ingestion.gate_archive import BASE_URL, archive_ref
from mmlab.data_ingestion.gate_download import fetch
from mmlab.data_ingestion.gate_orderbook_file import BookEvent, iter_orderbook_file
from mmlab.mftda import orderbook as ob
from mmlab.orderbook import gate_survey as gs
from mmlab.orderbook.gate_replay import ReplayReport, replay
from mmlab.orderbook.l2 import L2Book

SIDE_BID: Literal["bid"] = "bid"
SIDE_ASK: Literal["ask"] = "ask"

F = NDArray[np.float64]

START = gs.START
DEV_END = gs.DEV_END  # first held-out instant: nothing at or after it is read without --held-out
HOLD_END = datetime(2024, 10, 12, tzinfo=UTC)  # day after the last held-out day (step 1, window amendment)
HOURS_PER_DAY = 6
SEED = 20261226
FIRST_MINUTE, LAST_MINUTE = 6, 54  # 300 s of history and a 300 s horizon inside the hour
SHORT = (10, 60, 300)
LONG = (3600, 14400, 86400)
PROFILE_BPS = 20.0
BIN_BPS = 0.5
BAR_OVER = 0.02
CLOUD_S = 300
FIVE_MS = 300_000
BINANCE = {"BTC_USDT": "BTCUSDT", "ETH_USDT": "ETHUSDT"}
BASE = (
    "spread_bps",
    "imb1",
    "imb5",
    "imb10",
    "depth_bid",
    "depth_ask",
    "ofi10",
    "ofi60",
    "ofi300",
    "ret10",
    "ret60",
    "ret300",
    "rv60",
    "rv300",
    "hour_sin",
    "hour_cos",
)
BASE_LONG = ("ret_1h", "ret_4h", "ret_24h", "rv_1h", "rv_24h")
STATS = ("total", "longest", "count", "entropy")
TOPO = (
    *[f"{side}_{kind}_{s}" for side in ("bid", "ask") for kind in ("walls", "holes") for s in STATS],
    "alpha_h0_total",
    "alpha_h0_longest",
    "alpha_h1_total",
    "alpha_h1_longest",
    "alpha_h1_count",
    "alpha_h1_entropy",
    "top_h0_total",
    "top_h0_longest",
    "top_h0_entropy",
    "top_h1_total",
    "top_h1_longest",
    "top_h1_count",
    "top_h1_entropy",
)
TWIN = (
    "tw_moves",
    "tw_r_absmax",
    "tw_r_ac1",
    "tw_sp_mean",
    "tw_sp_std",
    "tw_sp_max",
    "tw_sp_wide",
    "tw_sp_last",
    "tw_im_mean",
    "tw_im_std",
    "tw_im_ac1",
    "tw_im_flips",
    "tw_quotes",
    "tw_ofi_abs",
)
LABELS_SHORT = tuple(f"{k}_{h}" for h in SHORT for k in ("dir", "fill_bid", "fill_ask", "vol", "spread"))
LABELS_LONG = tuple(f"{k}_{h}" for h in LONG for k in ("dir", "vol"))


# ---------------------------------------------------------------- hours


def draw_hours(
    start: datetime | None = None, end: datetime | None = None, seed: int = SEED, held_out: bool = False
) -> list[datetime]:
    """HOURS_PER_DAY distinct hours a UTC day from start to end (end excluded), within the development
    months, or within the held-out months when held_out (step 5); by default all of them."""
    lo, hi = (DEV_END, HOLD_END) if held_out else (START, DEV_END)
    start = lo if start is None else start
    end = hi if end is None else end
    if start < lo or end > hi or start >= end:
        raise ValueError(f"the dataset reads only [{lo:%Y-%m-%d}, {hi:%Y-%m-%d})")
    out = []
    day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    while day < end:
        hs = sorted(random.Random(f"{seed}-{day:%Y-%m-%d}").sample(range(24), HOURS_PER_DAY))
        out += [day + timedelta(hours=h) for h in hs if start <= day + timedelta(hours=h) < end]
        day += timedelta(days=1)
    return out


# ---------------------------------------------------------------- topology


def level_persistence(f: F) -> F:
    """Bars of the 0-dimensional persistence of the superlevel sets of a sequence (neighbours in order);
    the bar of the global maximum, which never dies, is left out."""
    n = len(f)
    parent = list(range(n))
    birth = [0.0] * n
    seen = [False] * n
    bars: list[float] = []

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in sorted(range(n), key=lambda k: -f[k]):
        seen[i] = True
        birth[i] = float(f[i])
        for j in (i - 1, i + 1):
            if 0 <= j < n and seen[j]:
                a, b = find(i), find(j)
                if a == b:
                    continue
                young, old = (a, b) if birth[a] < birth[b] else (b, a)
                if young != i or birth[young] != float(f[i]):
                    bars.append(birth[young] - float(f[i]))
                parent[young] = old
    return np.asarray([b for b in bars if b > 0], dtype=np.float64)


def bar_stats(bars: F) -> list[float]:
    if len(bars) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    p = bars / bars.sum()
    return [
        float(bars.sum()),
        float(np.max(bars)),
        float((bars > BAR_OVER).sum()),
        float(-(p * np.log(p)).sum()),
    ]


def profile(dist_bps: F, size: F) -> F:
    """Share of a side's size within PROFILE_BPS of the mid in bins of BIN_BPS."""
    nb = int(PROFILE_BPS / BIN_BPS)
    keep = (dist_bps >= 0) & (dist_bps < PROFILE_BPS)
    out = np.bincount(np.floor(dist_bps[keep] / BIN_BPS).astype(np.int64), weights=size[keep], minlength=nb)[
        :nb
    ]
    total = out.sum()
    return out / total if total > 0 else out


def profile_features(dist_bps: F, size: F) -> list[float]:
    f = profile(dist_bps, size)
    return bar_stats(level_persistence(f)) + bar_stats(level_persistence(-f))


def alpha_features(points: F) -> list[float]:
    if len(points) < 4:
        return [math.nan] * 6
    z = (points - points.mean(axis=0)) / np.where(points.std(axis=0) > 0, points.std(axis=0), 1.0)
    st = gudhi.AlphaComplex(points=z).create_simplex_tree()
    st.compute_persistence()
    h0 = np.sqrt(np.asarray(st.persistence_intervals_in_dimension(0)).reshape(-1, 2))
    h1 = np.sqrt(np.asarray(st.persistence_intervals_in_dimension(1)).reshape(-1, 2))
    l0 = h0[np.isfinite(h0[:, 1])]
    l0 = l0[:, 1] - l0[:, 0]
    l1 = h1[:, 1] - h1[:, 0]
    l1 = l1[l1 > 0]
    e1 = bar_stats(l1)
    return [float(l0.sum()), float(l0.max()) if len(l0) else 0.0, e1[0], e1[1], float(len(l1)), e1[3]]


def top_cloud_features(mid: F, spread: F, imb: F) -> list[float]:
    r = np.diff(np.log(mid))
    pts = np.column_stack([r, spread[1:], imb[1:]])
    if len(pts) < 10 or not np.isfinite(pts).all():
        return [math.nan] * 7
    sd = pts.std(axis=0)
    z = (pts - pts.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    return [float(v) for v in ob.topology(z)]


# ---------------------------------------------------------------- one hour


class Tracker:
    """Per-second state of the top of the book and the flow at the best level, from the batches."""

    def __init__(self, hour_us: int) -> None:
        self.hour_us = hour_us
        self.bid = np.full(3600, np.nan)
        self.ask = np.full(3600, np.nan)
        self.bsz = np.full(3600, np.nan)
        self.asz = np.full(3600, np.nan)
        self.min_ask = np.full(3600, np.inf)
        self.max_bid = np.full(3600, -np.inf)
        self.max_spread = np.full(3600, -np.inf)
        self.ofi = np.zeros(3600)
        self.last: tuple[float, float, float, float] | None = None

    def on_batch(self, ts: int, book: L2Book, rep: ReplayReport) -> None:
        s = (ts - self.hour_us) // 1_000_000
        if not 0 <= s < 3600:
            return
        bb, ba = book.best_bid(), book.best_ask()
        if bb is None or ba is None:
            return
        b, a = float(bb), float(ba)
        qb, qa = float(book.qty("bid", bb)), float(book.qty("ask", ba))
        if self.last is not None:
            pb, pqb, pa, pqa = self.last
            e = (
                (qb if b >= pb else 0.0)
                - (pqb if b <= pb else 0.0)
                - (qa if a <= pa else 0.0)
                + (pqa if a >= pa else 0.0)
            )
            self.ofi[s] += e
        self.last = (b, qb, a, qa)
        self.bid[s], self.ask[s], self.bsz[s], self.asz[s] = b, a, qb, qa
        self.min_ask[s] = min(self.min_ask[s], a)
        self.max_bid[s] = max(self.max_bid[s], b)
        self.max_spread[s] = max(self.max_spread[s], a - b)

    def close(self) -> None:
        """Carry the last state over seconds without a batch."""
        for arr in (self.bid, self.ask, self.bsz, self.asz):
            idx = np.where(np.isfinite(arr), np.arange(3600), 0)
            np.maximum.accumulate(idx, out=idx)
            arr[:] = arr[idx]
        quiet = ~np.isfinite(self.min_ask)
        self.min_ask[quiet] = self.ask[quiet]
        self.max_bid[quiet] = self.bid[quiet]
        self.max_spread[quiet] = (self.ask - self.bid)[quiet]


def snapshot(book: L2Book) -> dict[str, Any] | None:
    bb, ba = book.best_bid(), book.best_ask()
    if bb is None or ba is None:
        return None
    b, a = float(bb), float(ba)
    mid = (a + b) / 2
    sides = {}
    for side, sign in ((SIDE_BID, -1.0), (SIDE_ASK, 1.0)):
        lv = book.levels(side, 1500)
        px = np.array([float(p) for p, _ in lv])
        sz = np.array([float(q) for _, q in lv])
        sides[side] = (sign * (px - mid) / mid * 1e4, sz)
    return {"bid": b, "ask": a, "mid": mid, "sides": sides}


def row_features(snap: dict[str, Any], tr: Tracker, s: int, hour_utc: int) -> dict[str, float]:
    """Baselines and topology at second s of the hour (the decision), from the snapshot and the seconds
    before it."""
    (db, sb), (da, sa) = snap["sides"]["bid"], snap["sides"]["ask"]
    mid = snap["mid"]
    out: dict[str, float] = {"spread_bps": (snap["ask"] - snap["bid"]) / mid * 1e4}
    for k in (1, 5, 10):
        b, a = sb[:k].sum(), sa[:k].sum()
        out[f"imb{k}"] = float((b - a) / (b + a)) if b + a > 0 else 0.0
    out["depth_bid"] = float(np.log1p(sb[db < PROFILE_BPS].sum()))
    out["depth_ask"] = float(np.log1p(sa[da < PROFILE_BPS].sum()))
    mids = (tr.bid + tr.ask) / 2
    for w in SHORT:
        lo = s - w
        depth = np.nanmean((tr.bsz[lo:s] + tr.asz[lo:s]) / 2)
        out[f"ofi{w}"] = float(tr.ofi[lo:s].sum() / depth) if depth > 0 else 0.0
        out[f"ret{w}"] = float(np.log(mid / mids[lo - 1])) if lo >= 1 else math.nan
    for w in (60, 300):
        r = np.diff(np.log(mids[max(s - w - 1, 0) : s]))
        out[f"rv{w}"] = float(np.sqrt(np.nansum(r * r)))
    out["hour_sin"], out["hour_cos"] = (
        math.sin(2 * math.pi * hour_utc / 24),
        math.cos(2 * math.pi * hour_utc / 24),
    )
    out.update(zip(TOPO[:8], profile_features(db, sb), strict=True))
    out.update(zip(TOPO[8:16], profile_features(da, sa), strict=True))
    near = np.r_[-db[db < PROFILE_BPS], da[da < PROFILE_BPS]]
    sizes = np.r_[sb[db < PROFILE_BPS], sa[da < PROFILE_BPS]]
    pts = np.column_stack([near, np.log10(np.maximum(sizes, 1e-12))])
    out.update(zip(TOPO[16:22], alpha_features(pts), strict=True))
    lo = s - CLOUD_S
    spread = (tr.ask - tr.bid)[lo:s] / mids[lo:s] * 1e4
    tot = tr.bsz[lo:s] + tr.asz[lo:s]
    imb = np.where(tot > 0, (tr.bsz[lo:s] - tr.asz[lo:s]) / np.where(tot > 0, tot, 1.0), 0.0)
    out.update(zip(TOPO[22:], top_cloud_features(mids[lo:s], spread, imb), strict=True))
    return out


def _ac1(v: F) -> float:
    a = v - v.mean()
    den = float(np.sum(a * a))
    return float(np.sum(a[:-1] * a[1:]) / den) if den > 0 else 0.0


def twin_features(tr: Tracker, s: int) -> dict[str, float]:
    """Plain statistics of the three series of the top-of-book cloud over the CLOUD_S seconds before s
    (step 4): how often and how far the mid moved, how the spread and the imbalance at the best level
    varied, how often the top of the book changed and how large the flow at it was."""
    lo = s - CLOUD_S
    mids = (tr.bid + tr.ask) / 2
    m = mids[lo:s]
    r = np.diff(np.log(m)) * 1e4
    sp = (tr.ask - tr.bid)[lo:s] / m * 1e4
    tot = tr.bsz[lo:s] + tr.asz[lo:s]
    im = np.where(tot > 0, (tr.bsz[lo:s] - tr.asz[lo:s]) / np.where(tot > 0, tot, 1.0), 0.0)
    top = np.column_stack([tr.bid[lo:s], tr.ask[lo:s], tr.bsz[lo:s], tr.asz[lo:s]])
    depth = float(np.mean(tot / 2))
    return {
        "tw_moves": float(np.mean(r != 0)),
        "tw_r_absmax": float(np.max(np.abs(r))),
        "tw_r_ac1": _ac1(r),
        "tw_sp_mean": float(sp.mean()),
        "tw_sp_std": float(sp.std()),
        "tw_sp_max": float(sp.max()),
        "tw_sp_wide": float(np.mean(sp > sp.min() + 1e-12)),
        "tw_sp_last": float(sp[-1] - sp.mean()),
        "tw_im_mean": float(im.mean()),
        "tw_im_std": float(im.std()),
        "tw_im_ac1": _ac1(im),
        "tw_im_flips": float(np.mean(np.sign(im[1:]) != np.sign(im[:-1]))),
        "tw_quotes": float(np.mean(np.any(top[1:] != top[:-1], axis=1))),
        "tw_ofi_abs": float(np.mean(np.abs(tr.ofi[lo:s])) / depth) if depth > 0 else 0.0,
    }


def row_labels(snap: dict[str, Any], tr: Tracker, s: int) -> dict[str, float]:
    """Short-horizon labels for a decision at second s (the book at s, the seconds from s on)."""
    out: dict[str, float] = {}
    mids = (tr.bid + tr.ask) / 2
    spreads = tr.ask - tr.bid
    mid = snap["mid"]
    for h in SHORT:
        if s + h > 3600:
            out.update({f"{k}_{h}": math.nan for k in ("dir", "fill_bid", "fill_ask", "vol", "spread")})
            continue
        future = mids[s + h - 1]
        out[f"dir_{h}"] = float(1 + np.sign(future - mid))
        out[f"fill_bid_{h}"] = float(tr.min_ask[s : s + h].min() <= snap["bid"])
        out[f"fill_ask_{h}"] = float(tr.max_bid[s : s + h].max() >= snap["ask"])
        fut = np.r_[mid, mids[s : s + h]]
        past = mids[s - h : s]
        out[f"vol_{h}"] = float(fut.max() - fut.min() > 2 * (past.max() - past.min()))
        out[f"spread_{h}"] = float(tr.max_spread[s : s + h].max() > 2 * spreads[s - CLOUD_S : s].mean())
    return out


def _hour(task: tuple[Any, ...]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    market, hour_s, root_s, base = task[:4]
    twin = bool(task[4]) if len(task) > 4 else False
    held_out = bool(task[5]) if len(task) > 5 else False
    h = datetime.strptime(hour_s, "%Y-%m-%dT%H").replace(tzinfo=UTC)
    lo, hi = (DEV_END, HOLD_END) if held_out else (START, DEV_END)
    if h < lo or h + timedelta(hours=1) > hi:
        raise ValueError(f"hour outside the {'held-out' if held_out else 'development'} months: {hour_s}")
    root = Path(root_s) / f"{market}-{hour_s}"  # each task has its own files
    q = gs.HourQuality(market, hour_s, "holdout" if held_out else "development", "missing")
    try:
        refs = {
            "book": archive_ref(gs.BIZ, "orderbooks", market, h.strftime("%Y%m"), h.day, h.hour, base),
            "slice": archive_ref(gs.BIZ, "orderbooks_slice", market, h.strftime("%Y%m"), h.day, h.hour, base),
        }
        book_path, slice_path = fetch(refs["book"], root), fetch(refs["slice"], root)
        if book_path is None or slice_path is None:
            return asdict(q), []
        slices, q.slice_bad_lines = gs.read_slices(slice_path)
        hour_us = int(h.timestamp()) * 1_000_000
        tr = Tracker(hour_us)
        check = gs.SliceCheck(slices)
        decisions = [hour_us + m * 60_000_000 for m in range(FIRST_MINUTE, LAST_MINUTE + 1)]
        snaps: dict[int, dict[str, Any] | None] = {}
        live: list[L2Book] = []
        first: list[int] = []

        def events() -> Iterator[BookEvent]:
            k = 0
            for ev in iter_orderbook_file(book_path, "futures"):
                if ev.action == "set":
                    if not first:
                        first.append(ev.update_id)
                elif live:
                    check.upto(live[0], ev.update_id - 1, first[0] if first else -1)
                    while k < len(decisions) and ev.ts_us >= decisions[k]:
                        snaps[decisions[k]] = snapshot(live[0])
                        k += 1
                yield ev

        book, rep = replay(events(), on_snapshot=live.append, on_batch=tr.on_batch)
        check.upto(book, rep.last_covered_id, rep.snapshot_id)
        st = check.state()
        q.status = "clean" if rep.clean else "issues"
        q.snapshot_levels, q.updates = rep.snapshot_rows, rep.updates
        q.last_row_s = round((rep.last_ts_us - rep.snapshot_ts_us) / 1e6, 1)
        q.id_breaks, q.crossed_batches, q.negative_levels = (
            rep.id_breaks,
            rep.crossed_batches,
            rep.negative_levels,
        )
        q.slices, q.compared = len(slices), st["compared"]
        if st["compared"]:
            q.prices_agree = round(st["prices"] / st["compared"], 4)
            q.best_size_agree = round(st["best"] / st["compared"], 4)
            q.levels_agree = round(st["exact"] / st["compared"], 4)
        q.good = gs.good(q)
        if not q.good:
            return asdict(q), []
        tr.close()
        rows = []
        for t_us in decisions:
            snap = snaps.get(t_us)
            if snap is None:
                continue
            s = (t_us - hour_us) // 1_000_000
            row: dict[str, Any] = {"market": market, "hour": hour_s, "t_ms": t_us // 1000}
            row.update(row_features(snap, tr, s, h.hour))
            if twin:
                row.update(twin_features(tr, s))
            row.update(row_labels(snap, tr, s))
            rows.append(row)
        return asdict(q), rows
    except Exception as e:  # one unreadable hour must not stop the build; it is recorded as an error
        q.status, q.error, q.good = "error", f"{type(e).__name__}: {e}"[:300], False
        return asdict(q), []
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------- long horizons


def long_columns(t_ms: NDArray[np.int64], bars: pl.DataFrame, upto: datetime = DEV_END) -> dict[str, F]:
    """Long-horizon baselines and labels from 5-minute bars (open_time, high, low, close) of one coin: the
    bar that closes at or before t stands for t. A window with a missing bar, or a horizon reaching upto
    (DEV_END, or HOLD_END for the held-out months), gives NaN."""
    b = bars.filter(pl.col("open_time") + FIVE_MS <= int(upto.timestamp() * 1000)).sort("open_time")
    ot = b["open_time"].to_numpy().astype(np.int64)
    c = np.log(b["close"].to_numpy().astype(np.float64))
    hi = b["high"].to_numpy().astype(np.float64)
    lo = b["low"].to_numpy().astype(np.float64)
    end = ot + FIVE_MS
    idx = np.searchsorted(end, t_ms, side="right") - 1
    n = len(ot)
    pos = (ot - ot[0]) // FIVE_MS if n else ot
    r = np.r_[np.nan, np.diff(c)]
    r2 = np.r_[0.0, np.cumsum(np.nan_to_num(r[1:]) ** 2)]
    out: dict[str, F] = {}
    ok_t = (idx >= 0) & (end[np.clip(idx, 0, max(n - 1, 0))] > t_ms - FIVE_MS)

    def span_ok(i0: NDArray[np.int64], i1: NDArray[np.int64], bars_n: int) -> NDArray[np.bool_]:
        good = (i0 >= 0) & (i1 < n) & (i1 >= i0)
        i0c, i1c = np.clip(i0, 0, n - 1), np.clip(i1, 0, n - 1)
        return np.asarray(good & (pos[i1c] - pos[i0c] == i1 - i0) & (i1 - i0 + 1 == bars_n), dtype=np.bool_)

    for name, w in (("1h", 12), ("4h", 48), ("24h", 288)):
        i0 = idx - w
        ok = ok_t & span_ok(i0, idx, w + 1)
        ret = np.where(ok, c[np.clip(idx, 0, n - 1)] - c[np.clip(i0, 0, n - 1)], np.nan)
        out[f"ret_{name}"] = ret
        if name in ("1h", "24h"):
            rv = np.sqrt(r2[np.clip(idx, 0, n - 1)] - r2[np.clip(i0, 0, n - 1)])
            out[f"rv_{name}"] = np.where(ok, rv, np.nan)
    hs = pl.Series(hi)
    ls = pl.Series(lo)
    for h in LONG:
        w = h // 300
        j = idx + w
        okf = ok_t & span_ok(idx, j, w + 1)
        okp = ok_t & span_ok(idx - w, idx, w + 1)
        fut_hi = hs.rolling_max(w).to_numpy()  # max over the w bars ending at each index
        fut_lo = ls.rolling_min(w).to_numpy()
        jc, ic = np.clip(j, 0, n - 1), np.clip(idx, 0, n - 1)
        fr = fut_hi[jc] - fut_lo[jc]  # bars idx+1 .. idx+w
        pr = fut_hi[ic] - fut_lo[ic]  # bars idx-w+1 .. idx
        out[f"dir_{h}"] = np.where(okf, 1 + np.sign(c[jc] - c[ic]), np.nan)
        out[f"vol_{h}"] = np.where(okf & okp, (fr > 2 * pr).astype(np.float64), np.nan)
    return out


# ---------------------------------------------------------------- build


def _map(fn: Any, tasks: list[Any], workers: int) -> list[Any]:
    if workers <= 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(fn, tasks, chunksize=1))


def build(
    markets: Sequence[str],
    root: Path,
    binance: Path,
    hours: Sequence[datetime] | None = None,
    base: str = BASE_URL,
    workers: int = 1,
    twin: bool = False,
    held_out: bool = False,
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    hs = list(hours) if hours is not None else draw_hours(held_out=held_out)
    tasks = [(m, h.strftime("%Y-%m-%dT%H"), str(root), base, twin, held_out) for h in hs for m in markets]
    results = _map(_hour, tasks, workers)
    quality = [q for q, _ in results]
    rows = [r for _, rs in results for r in rs]
    schema: dict[str, Any] = {"market": pl.Utf8, "hour": pl.Utf8, "t_ms": pl.Int64}
    schema |= {
        c: pl.Float64 for c in (*BASE, *TOPO, *(TWIN if twin else ()), *LABELS_SHORT) if c not in BASE_LONG
    }
    df = pl.DataFrame(rows, schema=schema, orient="row") if rows else pl.DataFrame(schema=schema)
    parts = []
    for m in markets:
        sub = df.filter(pl.col("market") == m).sort("t_ms")
        bars = pl.read_parquet(
            binance / f"{BINANCE[m]}.parquet", columns=["open_time", "high", "low", "close"]
        )
        extra = long_columns(sub["t_ms"].to_numpy().astype(np.int64), bars, HOLD_END if held_out else DEV_END)
        parts.append(sub.with_columns([pl.Series(k, v, dtype=pl.Float64) for k, v in extra.items()]))
    return pl.concat(parts, how="vertical") if parts else df, quality


def summary(df: pl.DataFrame, quality: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"markets": {}}
    for m in sorted({q["market"] for q in quality}):
        qs = [q for q in quality if q["market"] == m]
        sub = df.filter(pl.col("market") == m)
        out["markets"][m] = {
            "hours": len(qs),
            "good": sum(bool(q["good"]) for q in qs),
            "missing": sum(q["status"] == "missing" for q in qs),
            "errors": sum(q["status"] == "error" for q in qs),
            "rows": sub.height,
            "labels": {
                c: {
                    "rows": int(sub[c].is_not_nan().sum()),
                    "mean": float(np.nanmean(sub[c].to_numpy())) if sub[c].is_not_nan().any() else math.nan,
                }
                for c in (*LABELS_SHORT, *LABELS_LONG)
                if c in sub.columns
            },
        }
        if TWIN[0] in sub.columns:
            out["markets"][m]["twin"] = {
                c: {"finite": int(sub[c].is_finite().sum()), "mean": float(np.nanmean(sub[c].to_numpy()))}
                for c in TWIN
            }
    return out


def compare(old: pl.DataFrame, new: pl.DataFrame) -> dict[str, Any]:
    """Row by row, the columns two builds share (step 4 checks that the step-2 columns come out the same)."""
    keys = ["market", "t_ms"]
    shared = [c for c in old.columns if c in new.columns and c not in keys and old[c].dtype.is_numeric()]
    j = old.select(*keys, *shared).join(new.select(*keys, *shared), on=keys, how="inner", suffix="__new")
    worst, worst_col, nan_mismatch = 0.0, "", 0
    for c in shared:
        a = j[c].cast(pl.Float64).to_numpy()
        b = j[f"{c}__new"].cast(pl.Float64).to_numpy()
        fa, fb = np.isfinite(a), np.isfinite(b)
        nan_mismatch += int(np.sum(fa != fb))
        both = fa & fb
        d = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        if d > worst:
            worst, worst_col = d, c
    return {
        "rows_old": old.height,
        "rows_new": new.height,
        "rows_joined": j.height,
        "columns": len(shared),
        "max_abs_diff": worst,
        "worst_column": worst_col,
        "finite_mismatch": nan_mismatch,
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="The full Gate order book, step 2: the development dataset.")
    p.add_argument("--markets", required=True)
    p.add_argument("--root", required=True, help="scratch folder for the hourly files, emptied as it goes")
    p.add_argument("--binance", required=True, help="data/processed/B001_5m")
    p.add_argument("--out", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--quality", help="csv of every drawn hour's checks")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--base", default=BASE_URL)
    p.add_argument("--start", help="first day, for a short trial run (default: the first of the months read)")
    p.add_argument("--end", help="day after the last (default: the end of the months read)")
    p.add_argument(
        "--held-out", action="store_true", help="read the held-out months instead (step 5, H-007; read once)"
    )
    p.add_argument(
        "--twin", action="store_true", help="add the plain statistics of the top-of-book cloud (step 4)"
    )
    p.add_argument("--same-as", help="an earlier build whose shared columns must come out the same")
    a = p.parse_args(argv)
    lo, hi = (DEV_END, HOLD_END) if a.held_out else (START, DEV_END)
    start = datetime.strptime(a.start, "%Y-%m-%d").replace(tzinfo=UTC) if a.start else lo
    end = datetime.strptime(a.end, "%Y-%m-%d").replace(tzinfo=UTC) if a.end else hi
    df, quality = build(
        a.markets.split(","),
        Path(a.root),
        Path(a.binance),
        draw_hours(start, end, held_out=a.held_out),
        a.base,
        a.workers,
        a.twin,
        a.held_out,
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(a.out)
    if a.quality:
        pl.DataFrame(quality).sort("market", "hour").write_csv(a.quality)
    res = summary(df, quality)
    if a.same_as:
        res["same_as"] = {"path": a.same_as, **compare(pl.read_parquet(a.same_as), df)}
        s = res["same_as"]
        print(
            f"against {a.same_as}: rows {s['rows_old']} -> {s['rows_new']}, joined {s['rows_joined']},"
            f" {s['columns']} columns, max abs diff {s['max_abs_diff']:.3g} ({s['worst_column'] or '-'}),"
            f" finite mismatch {s['finite_mismatch']}"
        )
    Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(a.summary).write_text(json.dumps(res, indent=1) + "\n")
    for m, v in res["markets"].items():
        print(
            f"{m}: {v['good']}/{v['hours']} good hours, {v['missing']} missing, {v['errors']} errors,", end=""
        )
        print(f" {v['rows']} rows")
        for c, s in v["labels"].items():
            print(f"  {c:<14} rows {s['rows']:>7}  mean {s['mean']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
