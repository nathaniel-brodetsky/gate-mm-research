"""Step 3 of docs/vortex-plan.md: a census of the transitions of the real book, development months only.

The top of the Gate perpetual book (BTC_USDT, ETH_USDT) is read in 100 ms steps. At each step the state is
a cell of the 5 x 3 x 5 grid: the change of the mid since the previous step in ticks (rounded, clipped to
-2..+2), the spread in ticks (1, 2, 3 or more) and the imbalance of the sizes at the best prices
(bid - ask) / (bid + ask) in five bins with equal frequency. The edges of the bins come from the steps of
fit hours; the census reads other hours. Nothing is estimated about circulation: the module counts which
pairs of states the book goes between, how often it stays, whether it moves between neighbours of the
grid, and how the number of pairs grows with the length of the window.

Hours: the good hours of `results/gatebook/dataset_hours.csv` (development months, 2021-08-01 to
2023-08-31), every 60th in time order from offset 15 (fit) and 45 (census), for each market. No held-out
month is read.

Usage:
    python -m mmlab.mftda.vortex_census --root data/raw/gate_vortex --workers 8 \\
        --out results/mftda/vortex_census.json
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import multiprocessing
import shutil
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmlab.data_ingestion.gate_archive import BASE_URL, archive_ref
from mmlab.data_ingestion.gate_download import fetch
from mmlab.data_ingestion.gate_orderbook_file import BookEvent, iter_orderbook_file
from mmlab.orderbook import gate_survey as gs
from mmlab.orderbook.gate_replay import replay
from mmlab.orderbook.l2 import SIDES, L2Book

I64 = NDArray[np.int64]
F = NDArray[np.float64]

SHAPE = (5, 3, 5)
NSTATE = 75
MARKETS = ("BTC_USDT", "ETH_USDT")
STEP_US = 100_000
SLOTS = 36_000
HEAD_S = 60  # the first minute of every hour is left out
EVERY = 60
FIT_OFFSET, CENSUS_OFFSET = 15, 45
WINDOWS_S = (30, 60, 120, 300, 600, 900)
EDGE_Q = (0.2, 0.4, 0.6, 0.8)
DEV_END = gs.DEV_END
HOURS_CSV = Path("results/gatebook/dataset_hours.csv")

# the readings fixed before the run (docs/vortex-plan.md, step 3)
SELF_BAND = (0.5, 0.95)
PAIRS_BAND_300 = (80.0, 700.0)
LOCAL_LINF_BAND = (0.5, 0.95)
LOCAL_L1_MAX = 0.6
ONCE_MIN = 0.25
ELASTIC_MIN = 0.15
TICK_SHARE = 0.99
BIN_SHARE_BAND = (0.15, 0.25)
LATTICE_OK = 0.9  # step 2's lattice counts as the real graph only if this share of transitions is L1 <= 1
PLATEAU = 0.1


# ---------------------------------------------------------------- hours


def good_hours(path: Path, market: str) -> list[str]:
    """The good development hours of a market in time order, as `YYYY-MM-DDTHH`."""
    with path.open(newline="") as fh:
        rows = [
            r
            for r in csv.DictReader(fh)
            if r["market"] == market and r["period"] == "development" and r["good"] == "true"
        ]
    return sorted(r["hour"] for r in rows)


def pick(hours: Sequence[str], offset: int, every: int = EVERY) -> list[str]:
    return list(hours[offset::every])


# ---------------------------------------------------------------- one hour


def tick_of(book: L2Book) -> Decimal:
    """The largest price step that divides every price of the book (the tick), exact in decimals."""
    prices = [p for side in SIDES for p, _ in book.levels(side)]
    if not prices:
        raise ValueError("empty book")
    exp = min(p.as_tuple().exponent for p in prices)
    assert isinstance(exp, int)
    g = 0
    for p in prices:
        g = math.gcd(g, int(p.scaleb(-exp)))
    return Decimal(g).scaleb(exp)


def hour_states(events: Iterable[BookEvent], hour_us: int) -> dict[str, Any]:
    """Best prices in ticks and sizes at the end of every 100 ms slot of an hour, from its events.

    The state of slot k is the book after the batch stamped in k (a batch stamped t holds the changes made
    in [t, t + 100 ms)); a slot without a batch keeps the previous state; the snapshot is the state before
    the first batch."""
    tick: list[Decimal] = []
    bid = np.zeros(SLOTS, dtype=np.int64)
    ask = np.zeros(SLOTS, dtype=np.int64)
    qb = np.zeros(SLOTS)
    qa = np.zeros(SLOTS)
    seen = np.zeros(SLOTS, dtype=bool)
    start: list[tuple[int, int, float, float]] = []

    def state(book: L2Book, t: Decimal) -> tuple[int, int, float, float] | None:
        bb, ba = book.best_bid(), book.best_ask()
        if bb is None or ba is None:
            return None
        return int(bb / t), int(ba / t), float(book.qty("bid", bb)), float(book.qty("ask", ba))

    def on_snapshot(book: L2Book) -> None:
        tick.append(tick_of(book))
        s = state(book, tick[0])
        if s is not None:
            start.append(s)

    def on_batch(ts: int, book: L2Book, rep: Any) -> None:
        k = (ts - hour_us) // STEP_US
        if not 0 <= k < SLOTS or not tick:
            return
        s = state(book, tick[0])
        if s is None:
            return
        bid[k], ask[k], qb[k], qa[k] = s
        seen[k] = True

    _, rep = replay(events, on_snapshot=on_snapshot, on_batch=on_batch)
    if not start:
        raise ValueError("no two-sided book at the snapshot")
    last = start[0]
    for k in range(SLOTS):
        if seen[k]:
            last = (int(bid[k]), int(ask[k]), float(qb[k]), float(qa[k]))
        else:
            bid[k], ask[k], qb[k], qa[k] = last
    return {
        "tick": str(tick[0]),
        "clean": rep.clean,
        "batches": rep.batches,
        "bid": bid,
        "ask": ask,
        "qb": qb,
        "qa": qa,
    }


def steps(bid: I64, ask: I64, qb: F, qa: F) -> tuple[I64, I64, F]:
    """Per step from slot 1: the change of the mid in ticks (rounded half away from zero, clipped to -2..2,
    shifted to 0..4), the spread in ticks (1, 2, 3 or more as 0..2) and the best-size imbalance."""
    dmid = ((bid[1:] + ask[1:]) - (bid[:-1] + ask[:-1])) / 2.0
    dm = np.clip(np.sign(dmid) * np.floor(np.abs(dmid) + 0.5), -2, 2).astype(np.int64) + 2
    sp = np.clip((ask - bid)[1:], 1, 3).astype(np.int64) - 1
    tot = qb + qa
    imb = np.where(tot > 0, (qb - qa) / np.where(tot > 0, tot, 1.0), 0.0)[1:]
    return dm, sp, imb


def _hour(task: tuple[str, str, str, str]) -> dict[str, Any]:
    market, hour_s, root_s, base = task
    h = datetime.strptime(hour_s, "%Y-%m-%dT%H").replace(tzinfo=UTC)
    if h < gs.START or h + timedelta(hours=1) > DEV_END:
        raise ValueError(f"hour outside the development months: {hour_s}")
    out: dict[str, Any] = {"market": market, "hour": hour_s, "ok": False}
    root = Path(root_s) / f"{market}-{hour_s}"
    try:
        ref = archive_ref(gs.BIZ, "orderbooks", market, h.strftime("%Y%m"), h.day, h.hour, base)
        path = fetch(ref, root)
        if path is None:
            out["error"] = "missing"
            return out
        hs = hour_states(iter_orderbook_file(path, "futures"), int(h.timestamp()) * 1_000_000)
        out["tick"], out["clean"], out["batches"] = hs["tick"], hs["clean"], hs["batches"]
        if not hs["clean"]:
            out["error"] = "replay not clean"
            return out
        dm, sp, imb = steps(hs["bid"], hs["ask"], hs["qb"], hs["qa"])
        out.update(dm=dm.astype(np.int8), sp=sp.astype(np.int8), imb=imb.astype(np.float32), ok=True)
    except Exception as e:  # one unreadable hour is recorded and skipped
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return out


# ---------------------------------------------------------------- states and windows


def edges_of(imb: F) -> F:
    return np.quantile(imb, EDGE_Q)


def state_ids(dm: I64, sp: I64, imb: F, edges: F) -> I64:
    ib = np.searchsorted(edges, imb, side="right").astype(np.int64)
    return np.ravel_multi_index((dm, sp, ib), SHAPE).astype(np.int64)


def coords(s: I64) -> tuple[I64, I64, I64]:
    a, b, c = np.unravel_index(s, SHAPE)
    return a.astype(np.int64), b.astype(np.int64), c.astype(np.int64)


def window_stats(s: I64) -> dict[str, float]:
    """Counts of one window of consecutive states: stays, distinct pairs, how often each is crossed."""
    u, v = s[:-1], s[1:]
    move = u != v
    n = np.bincount(u[move] * NSTATE + v[move], minlength=NSTATE * NSTATE).reshape(NSTATE, NSTATE)
    tot = n + n.T
    iu = np.triu_indices(NSTATE, 1)
    c = tot[iu]
    seen = c > 0
    both = (n[iu] > 0) & (n.T[iu] > 0)
    pairs = int(seen.sum())
    return {
        "steps": float(len(u)),
        "moves": float(move.sum()),
        "self_share": float(1.0 - move.mean()),
        "states": float(len(np.unique(s))),
        "pairs_und": float(pairs),
        "pairs_dir": float((n > 0).sum()),
        "both_ways": float(both.sum() / pairs) if pairs else math.nan,
        "once": float((c == 1).sum() / pairs) if pairs else math.nan,
        "twice": float((c == 2).sum() / pairs) if pairs else math.nan,
        "five_plus": float((c >= 5).sum() / pairs) if pairs else math.nan,
    }


def windows(n_steps: int, w_s: int) -> Iterator[tuple[int, int]]:
    """Non-overlapping windows of w_s seconds from HEAD_S to the end of the hour; steps are indexed from
    slot 1, so step i is the transition into slot i + 1."""
    length = w_s * 10
    first = HEAD_S * 10
    for k in range((n_steps - first) // length):
        yield first + k * length, first + (k + 1) * length


def quantiles(x: Sequence[float]) -> dict[str, float]:
    a = np.asarray([v for v in x if not math.isnan(v)])
    if len(a) == 0:
        return {"n": 0}
    q = np.percentile(a, [10, 50, 90])
    return {"n": len(a), "p10": float(q[0]), "median": float(q[1]), "p90": float(q[2])}


def locality(seqs: Sequence[I64]) -> dict[str, Any]:
    """Over all moves (not stays) of the census hours: the share that changes each coordinate by at most
    one bin, the share inside the rule of step 2 (the sum of the changes is at most 1) and inside the
    looser rule (every change at most 1), and the commonest moves outside the looser rule."""
    d = np.zeros((0, 3), dtype=np.int64)
    parts = []
    for s in seqs:
        u, v = s[:-1], s[1:]
        m = u != v
        cu, cv = coords(u[m]), coords(v[m])
        parts.append(np.column_stack([cv[i] - cu[i] for i in range(3)]))
    d = np.vstack(parts) if parts else d
    a = np.abs(d)
    n = len(d)
    l1 = a.sum(axis=1) <= 1
    linf = a.max(axis=1) <= 1
    far = Counter(map(tuple, d[~linf].tolist()))
    return {
        "moves": int(n),
        "share_l1": float(l1.mean()),
        "share_linf": float(linf.mean()),
        "share_dm_jump": float((a[:, 0] >= 2).mean()),
        "share_spread_jump": float((a[:, 1] >= 2).mean()),
        "share_imb_jump": float((a[:, 2] >= 2).mean()),
        "outside_linf": [{"change": list(k), "share": c / n} for k, c in far.most_common(8)],
    }


def census_market(fit: Sequence[dict[str, Any]], cen: Sequence[dict[str, Any]]) -> dict[str, Any]:
    imb_fit = np.concatenate([r["imb"].astype(np.float64) for r in fit])
    edges = edges_of(imb_fit)
    seqs = [
        state_ids(r["dm"].astype(np.int64), r["sp"].astype(np.int64), r["imb"].astype(np.float64), edges)
        for r in cen
    ]

    def shares(rs: Sequence[dict[str, Any]]) -> list[float]:
        ib = np.concatenate([np.searchsorted(edges, r["imb"].astype(np.float64), side="right") for r in rs])
        return [float(x) for x in np.bincount(ib, minlength=5) / len(ib)]

    per_w: dict[str, Any] = {}
    for w in WINDOWS_S:
        rows = [window_stats(s[a:b]) for s in seqs for a, b in windows(len(s), w)]
        per_w[str(w)] = {k: quantiles([r[k] for r in rows]) for k in rows[0]} if rows else {}
        per_w[str(w)]["windows"] = len(rows)
    med = [per_w[str(w)]["pairs_und"]["median"] for w in WINDOWS_S]
    elastic = {
        f"{a}-{b}": math.log(med[i + 1] / med[i]) / math.log(b / a)
        for i, (a, b) in enumerate(itertools.pairwise(WINDOWS_S))
        if med[i] > 0
    }
    holds = [r["self_share"] for r in (window_stats(s[HEAD_S * 10 :]) for s in seqs)]
    return {
        "edges": [float(e) for e in edges],
        "bin_share_fit": shares(fit),
        "bin_share_census": shares(cen),
        "self_share_hours": quantiles(holds),
        "windows": per_w,
        "elasticity": elastic,
        "locality": locality([s[HEAD_S * 10 :] for s in seqs]),
        "states_visited_hours": quantiles([float(len(np.unique(s))) for s in seqs]),
    }


def plateau(elastic: dict[str, float]) -> str | None:
    """The first window length after which the pairs seen grow with an elasticity below PLATEAU
    for every later step, or None."""
    keys = list(elastic)
    for i, k in enumerate(keys):
        if all(elastic[j] < PLATEAU for j in keys[i:]):
            return k.split("-")[0]
    return None


def score(res: dict[str, Any]) -> dict[str, Any]:
    ms = res["markets"]
    both = list(ms)

    def every(f: Any) -> bool:
        return all(f(ms[m]) for m in both)

    c1 = every(lambda m: SELF_BAND[0] <= m["self_share_hours"]["median"] <= SELF_BAND[1])
    c2 = every(lambda m: PAIRS_BAND_300[0] <= m["windows"]["300"]["pairs_und"]["median"] <= PAIRS_BAND_300[1])
    c3 = every(
        lambda m: (
            LOCAL_LINF_BAND[0] <= m["locality"]["share_linf"] <= LOCAL_LINF_BAND[1]
            and m["locality"]["share_l1"] < LOCAL_L1_MAX
        )
    )
    c4 = every(lambda m: m["windows"]["300"]["once"]["median"] >= ONCE_MIN)
    c5 = every(
        lambda m: m["elasticity"]["300-600"] >= ELASTIC_MIN and m["elasticity"]["600-900"] >= ELASTIC_MIN
    )
    c6 = every(lambda m: m["tick_share"] >= TICK_SHARE)
    c7 = every(lambda m: all(BIN_SHARE_BAND[0] <= x <= BIN_SHARE_BAND[1] for x in m["bin_share_census"]))
    lattice = every(lambda m: m["locality"]["share_l1"] >= LATTICE_OK)
    return {
        "C1": c1,
        "C2": c2,
        "C3": c3,
        "C4": c4,
        "C5": c5,
        "C6": c6,
        "C7": c7,
        "step2_lattice_is_the_real_graph": lattice,
        "plateau": {m: plateau(ms[m]["elasticity"]) for m in both},
    }


# ---------------------------------------------------------------- run


def _map(fn: Any, tasks: list[Any], workers: int) -> list[Any]:
    if workers <= 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(fn, tasks, chunksize=1))


def run(
    root: Path,
    hours_csv: Path = HOURS_CSV,
    base: str = BASE_URL,
    workers: int = 1,
    every: int = EVERY,
    offsets: tuple[int, int] = (FIT_OFFSET, CENSUS_OFFSET),
) -> dict[str, Any]:
    out: dict[str, Any] = {"markets": {}}
    for m in MARKETS:
        hs = good_hours(hours_csv, m)
        fit_h, cen_h = pick(hs, offsets[0], every), pick(hs, offsets[1], every)
        assert not set(fit_h) & set(cen_h)
        tasks = [(m, h, str(root), base) for h in fit_h + cen_h]
        res = _map(_hour, tasks, workers)
        fit = [r for r in res[: len(fit_h)] if r["ok"]]
        cen = [r for r in res[len(fit_h) :] if r["ok"]]
        skipped = Counter(r.get("error", "?") for r in res if not r["ok"])
        ticks = Counter(r["tick"] for r in fit + cen)
        top, n_top = ticks.most_common(1)[0]
        info = census_market(fit, cen)
        info.update(
            good_hours=len(hs),
            fit_hours=len(fit),
            census_hours=len(cen),
            skipped=dict(skipped),
            tick=top,
            tick_share=n_top / (len(fit) + len(cen)),
            ticks=dict(ticks),
        )
        out["markets"][m] = info
    out["score"] = score(out)
    return out


def report(res: dict[str, Any]) -> str:
    lines = []
    for m, r in res["markets"].items():
        lo = r["locality"]
        lines.append(
            f"{m}: tick {r['tick']} ({r['tick_share']:.3f} of hours), hours fit {r['fit_hours']} census "
            f"{r['census_hours']}, skipped {r['skipped']}\n"
            f"  stays {r['self_share_hours']['median']:.3f}; moves L1<=1 {lo['share_l1']:.3f}, "
            f"Linf<=1 {lo['share_linf']:.3f}; bin shares {[round(x, 3) for x in r['bin_share_census']]}"
        )
        for w, d in r["windows"].items():
            lines.append(
                f"  {w:>4} s: windows {d['windows']}, pairs {d['pairs_und']['median']:.0f} "
                f"(p10 {d['pairs_und']['p10']:.0f}, p90 {d['pairs_und']['p90']:.0f}), moves "
                f"{d['moves']['median']:.0f}, once {d['once']['median']:.2f}, "
                f"both ways {d['both_ways']['median']:.2f}"
            )
    lines.append(json.dumps(res["score"]))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--hours-csv", type=Path, default=HOURS_CSV)
    args = ap.parse_args(argv)
    t0 = time.time()
    res = run(args.root, args.hours_csv, workers=args.workers)
    res.update(shape=list(SHAPE), every=EVERY, offsets=[FIT_OFFSET, CENSUS_OFFSET], windows_s=list(WINDOWS_S))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(report(res))
    print(f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
