"""Quality survey of Gate USDT-perpetual order books, 2021-08 to 2024-10 (docs/gatebook-plan.md, step 1).

One hour a day is drawn (seed 20261225, the same hour for every market). For each market and drawn hour
the hourly `orderbooks` file is replayed (`gate_replay.replay`) and checked three ways:

- clean: no id break, crossed batch, negative level, step back in time or late snapshot row;
- complete: the last row comes at least 50 minutes after the snapshot (`gate_coverage.TRUNCATED_S`);
- slices: at each `orderbooks_slice` snapshot of the hour (about one a second, 10 levels a side), the
  replayed book's 10 best levels of each side are compared with it, after the 100 ms batch that covers the
  snapshot's update id.

Reported besides: whether the next hour chains to this one (its snapshot has the last covered id and
equals the replayed book level by level), which needs the next hour's file as well.

An hour is good if it is clean and complete and, in at least 95% of its slices, the 10 best prices of each
side agree and the best size of each side agrees. Files are deleted after use unless --keep is given. The
survey reads no hour before 2021-08-01 or from 2024-11-01 on, and no trade, label or feature.

Step 8 (`--probe`) checks, the same way, the first hour (00:00 UTC) of every month instead of a drawn hour
a day, for the nine contracts of step 8 (`STEP8`). A contract enters step 8 if at least 80% of its probe
hours are good (`PROBE_GOOD`).

Usage:
    python -m mmlab.orderbook.gate_survey --markets BTC_USDT,ETH_USDT --root data/raw/gate \\
        --out results/gatebook/survey.csv --summary results/gatebook/survey.json --workers 6
    python -m mmlab.orderbook.gate_survey --probe --root data/raw/gate --out results/gatebook/probe8.csv \\
        --summary results/gatebook/probe8.json --workers 6
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import multiprocessing
import random
import sys
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from mmlab.data_ingestion.gate_archive import BASE_URL, ArchiveRef, archive_ref
from mmlab.data_ingestion.gate_download import cache_path, fetch
from mmlab.data_ingestion.gate_orderbook_file import BookEvent, iter_orderbook_file
from mmlab.orderbook.gate_coverage import TRUNCATED_S
from mmlab.orderbook.gate_replay import ReplayReport, check_chain, replay
from mmlab.orderbook.l2 import L2Book

BIZ = "futures_usdt"
START = datetime(2021, 8, 1, tzinfo=UTC)
END = datetime(2024, 11, 1, tzinfo=UTC)  # first hour not read
DEV_END = datetime(2023, 9, 1, tzinfo=UTC)  # development before, held-out test from here
SEED = 20261225
LEVELS = 10
AGREE = 0.95
BAD_RUN = 5  # consecutive bad drawn days that mark a break
# step 8: the B-001 contracts other than BTC and ETH, none of whose Gate books had been read
STEP8 = (
    "ADA_USDT",
    "BCH_USDT",
    "EOS_USDT",
    "ETC_USDT",
    "LINK_USDT",
    "LTC_USDT",
    "TRX_USDT",
    "XLM_USDT",
    "XRP_USDT",
)
PROBE_GOOD = 0.8  # share of good probe hours a contract needs to enter step 8


@dataclass(slots=True)
class HourQuality:
    market: str
    hour: str  # YYYY-MM-DDTHH, UTC
    period: str  # development | holdout
    status: str  # missing | clean | issues
    snapshot_levels: int = 0
    updates: int = 0
    last_row_s: float = -1.0
    id_breaks: int = 0
    crossed_batches: int = 0
    negative_levels: int = 0
    slices: int = 0
    compared: int = 0
    prices_agree: float = 0.0  # share of compared slices whose 10 best prices agree on both sides
    best_size_agree: float = 0.0  # share whose best size agrees on both sides
    levels_agree: float = 0.0  # share whose 10 best prices and sizes all agree
    chain: str = "n/a"  # ok | broken | missing
    slice_bad_lines: int = 0  # lines of the slice file that are not a slice, skipped
    error: str = ""  # why the hour could not be read, if it could not
    good: bool = False


def sample_hours(start: datetime = START, end: datetime = END, seed: int = SEED) -> list[datetime]:
    """One hour a UTC day from start to end (end excluded); a day's hour depends on the seed and the day
    alone, so a shorter range draws the same hours as the full one."""
    if start < START or end > END or start >= end:
        raise ValueError(f"the survey reads only [{START:%Y-%m-%d}, {END:%Y-%m-%d})")
    out = []
    day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    while day < end:
        h = day + timedelta(hours=random.Random(f"{seed}-{day:%Y-%m-%d}").randrange(24))
        if start <= h and h + timedelta(hours=1) <= end:
            out.append(h)
        day += timedelta(days=1)
    return out


def probe_hours(start: datetime = START, end: datetime = END) -> list[datetime]:
    """The first hour (00:00 UTC) of every month that begins in [start, end)."""
    if start < START or end > END or start >= end:
        raise ValueError(f"the survey reads only [{START:%Y-%m-%d}, {END:%Y-%m-%d})")
    out = []
    m = start.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    while m < end:
        if m >= start:
            out.append(m)
        m = (m + timedelta(days=32)).replace(day=1)
    return out


def probe_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per contract: probe hours, good, missing and error hours, the share good, the first good month and
    whether the contract enters step 8 (a share of at least PROBE_GOOD)."""
    out: dict[str, Any] = {
        "rule": {"agree": AGREE, "complete_s": TRUNCATED_S, "enter": PROBE_GOOD},
        "markets": {},
    }
    for market in sorted({r["market"] for r in rows}):
        rs = sorted((r for r in rows if r["market"] == market), key=lambda r: r["hour"])
        n_good = sum(bool(r["good"]) for r in rs)
        share = n_good / len(rs)
        out["markets"][market] = {
            "hours": len(rs),
            "good": n_good,
            "missing": sum(r["status"] == "missing" for r in rs),
            "errors": sum(r["status"] == "error" for r in rs),
            "chained": sum(r["chain"] == "ok" for r in rs),
            "share_good": round(share, 4),
            "first_good_month": next((r["hour"][:7] for r in rs if r["good"]), None),
            "enters": share >= PROBE_GOOD,
            "bad_months": [r["hour"][:7] for r in rs if not r["good"]],
        }
    out["enter"] = [m for m, v in out["markets"].items() if v["enters"]]
    return out


def read_slices(path: Path) -> tuple[list[dict[str, Any]], int]:
    """The hour's slices sorted by update id (ids are not monotonic in the files), and the number of lines
    that are not a slice (not JSON, or without an id or levels), which are skipped."""
    out: list[dict[str, Any]] = []
    bad = 0
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
                out.append(
                    {
                        "id": int(s["id"]),
                        "ask": [(Decimal(x["p"]), abs(Decimal(str(x["s"])))) for x in s.get("asks", [])],
                        "bid": [(Decimal(x["p"]), abs(Decimal(str(x["s"])))) for x in s.get("bids", [])],
                    }
                )
            except (ValueError, KeyError, TypeError, ArithmeticError):
                bad += 1
    out.sort(key=lambda s: int(s["id"]))
    return out, bad


class SliceCheck:
    """Compares slices, sorted by update id, with a live book: `upto` checks every slice whose id is at
    most `uid` against the book as it stands."""

    def __init__(self, slices: list[dict[str, Any]]) -> None:
        self.slices = slices
        self.i = self.before = self.compared = self.prices = self.best = self.exact = 0

    def upto(self, book: L2Book, uid: int, snapshot_id: int) -> None:
        while self.i < len(self.slices) and self.slices[self.i]["id"] <= uid:
            s = self.slices[self.i]
            self.i += 1
            if s["id"] < snapshot_id:
                self.before += 1
                continue
            ok_p = ok_b = ok_x = True
            for side in ("bid", "ask"):
                want = s[side][:LEVELS]
                got = book.levels(side, len(want))
                ok_p &= [p for p, _ in got] == [p for p, _ in want]
                ok_b &= bool(got) and bool(want) and got[0] == want[0]
                ok_x &= got == want
            self.compared += 1
            self.prices += ok_p
            self.best += ok_b
            self.exact += ok_x

    def state(self) -> dict[str, Any]:
        return {
            "i": self.i,
            "before": self.before,
            "compared": self.compared,
            "prices": self.prices,
            "best": self.best,
            "exact": self.exact,
        }


def replay_with_slices(
    book_path: Path, slices: list[dict[str, Any]]
) -> tuple[L2Book, ReplayReport, dict[str, Any]]:
    """Replay the hour and compare each slice with the book at its own update id: after every update up
    to that id and before the next one, inside a 100 ms batch if need be."""
    check = SliceCheck(slices)
    live: list[L2Book] = []
    snap: list[int] = []

    def events() -> Iterator[BookEvent]:
        # replay applies each event before it asks for the next, so the live book is current here
        for ev in iter_orderbook_file(book_path, "futures"):
            if ev.action == "set":
                if not snap:
                    snap.append(ev.update_id)
            elif live:
                check.upto(live[0], ev.update_id - 1, snap[0] if snap else -1)
            yield ev

    book, rep = replay(events(), on_snapshot=live.append)
    check.upto(book, rep.last_covered_id, rep.snapshot_id)
    return book, rep, check.state()


def _snapshot(path: Path) -> tuple[L2Book, ReplayReport]:
    """The snapshot that opens an hourly file, without the updates."""
    book, rep = L2Book(), ReplayReport()
    for ev in iter_orderbook_file(path, "futures"):
        if ev.action != "set":
            break
        if rep.snapshot_rows == 0:
            rep.snapshot_id, rep.snapshot_ts_us = ev.update_id, ev.ts_us
        book.set_level(ev.side, ev.price, ev.qty)
        rep.snapshot_rows += 1
    return book, rep


def survey_hour(task: tuple[str, str, str, str, bool]) -> dict[str, Any]:
    market, hour_s, root_s, base, keep = task
    root = Path(root_s)
    h = datetime.strptime(hour_s, "%Y-%m-%dT%H").replace(tzinfo=UTC)
    if h < START or h + timedelta(hours=1) > END:
        raise ValueError(f"hour outside the survey window: {hour_s}")
    period = "development" if h < DEV_END else "holdout"
    nxt = h + timedelta(hours=1)
    refs = {
        "book": archive_ref(BIZ, "orderbooks", market, h.strftime("%Y%m"), h.day, h.hour, base),
        "slice": archive_ref(BIZ, "orderbooks_slice", market, h.strftime("%Y%m"), h.day, h.hour, base),
        "next": archive_ref(BIZ, "orderbooks", market, nxt.strftime("%Y%m"), nxt.day, nxt.hour, base),
    }
    q = HourQuality(market, hour_s, period, "missing")
    try:
        return _survey_hour(q, refs, root)
    except Exception as e:  # one unreadable hour must not stop the survey; it is recorded as an error
        q.status, q.error, q.good = "error", f"{type(e).__name__}: {e}"[:300], False
        return asdict(q)
    finally:
        if not keep:
            for ref in refs.values():
                cache_path(root, ref).unlink(missing_ok=True)


def _survey_hour(q: HourQuality, refs: dict[str, ArchiveRef], root: Path) -> dict[str, Any]:
    h = datetime.strptime(q.hour, "%Y-%m-%dT%H").replace(tzinfo=UTC)
    nxt = h + timedelta(hours=1)
    book_path = fetch(refs["book"], root)
    slice_path = fetch(refs["slice"], root)
    if book_path is None or slice_path is None:
        return asdict(q)
    slices, q.slice_bad_lines = read_slices(slice_path)
    book, rep, st = replay_with_slices(book_path, slices)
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
    next_path = fetch(refs["next"], root) if nxt < END else None
    if next_path is None:
        q.chain = "missing"
    else:
        snap, nrep = _snapshot(next_path)
        q.chain = "ok" if check_chain(book, rep, snap, nrep).ok else "broken"
    q.good = good(q)
    return asdict(q)


def good(q: HourQuality) -> bool:
    return (
        q.status == "clean"
        and q.last_row_s >= TRUNCATED_S
        and q.compared > 0
        and q.prices_agree >= AGREE
        and q.best_size_agree >= AGREE
    )


def summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "rule": {"agree": AGREE, "complete_s": TRUNCATED_S, "bad_run": BAD_RUN},
        "markets": {},
    }
    for market in sorted({r["market"] for r in rows}):
        rs = sorted((r for r in rows if r["market"] == market), key=lambda r: r["hour"])
        months: dict[str, list[int]] = {}
        for r in rs:
            m = months.setdefault(r["hour"][:7], [0, 0, 0, 0])
            m[0] += 1
            m[1] += r["status"] == "missing"
            m[2] += bool(r["good"])
            m[3] += r["chain"] == "ok"
        run, break_at, last_good, run_start, first_run = 0, None, None, None, None
        for r in rs:
            if r["good"]:
                run, last_good = 0, r["hour"]
            else:
                run += 1
                run_start = r["hour"] if run == 1 else run_start
                if run == BAD_RUN and first_run is None:
                    break_at, first_run = last_good, run_start
        out["markets"][market] = {
            "hours": len(rs),
            "missing": sum(r["status"] == "missing" for r in rs),
            "errors": sum(r["status"] == "error" for r in rs),
            "good": sum(bool(r["good"]) for r in rs),
            "chained": sum(r["chain"] == "ok" for r in rs),
            "good_by_period": {
                p: [sum(bool(r["good"]) for r in rs if r["period"] == p), sum(r["period"] == p for r in rs)]
                for p in ("development", "holdout")
            },
            "last_good_before_first_bad_run": break_at,
            "first_bad_run_start": first_run,
            "months": {
                k: {"hours": v[0], "missing": v[1], "good": v[2], "chained": v[3]} for k, v in months.items()
            },
        }
    return out


def _map(fn: Any, tasks: list[Any], workers: int) -> list[Any]:
    if workers <= 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(fn, tasks, chunksize=1))


def survey(
    markets: Sequence[str],
    root: Path,
    hours: Sequence[datetime] | None = None,
    base: str = BASE_URL,
    workers: int = 1,
    keep: bool = False,
) -> list[dict[str, Any]]:
    hs = list(hours) if hours is not None else sample_hours()
    tasks = [(m, h.strftime("%Y-%m-%dT%H"), str(root), base, keep) for h in hs for m in markets]
    return _map(survey_hour, tasks, workers)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Quality survey of Gate USDT-perpetual order books, 2021-08 to 2024-10."
    )
    p.add_argument("--markets", help="comma-separated (default: STEP8 with --probe)")
    p.add_argument("--root", required=True, help="cache folder for the hourly files, emptied as it goes")
    p.add_argument("--out", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--base", default=BASE_URL)
    p.add_argument("--keep", action="store_true")
    p.add_argument("--start", default=f"{START:%Y-%m-%d}", help="first day, for a short trial run")
    p.add_argument("--end", default=f"{END:%Y-%m-%d}", help="day after the last")
    p.add_argument("--probe", action="store_true", help="step 8: the first hour of every month")
    a = p.parse_args(argv)
    start = datetime.strptime(a.start, "%Y-%m-%d").replace(tzinfo=UTC)
    end = datetime.strptime(a.end, "%Y-%m-%d").replace(tzinfo=UTC)
    if a.markets:
        markets = a.markets.split(",")
    elif a.probe:
        markets = list(STEP8)
    else:
        p.error("--markets is required without --probe")
    rows = survey(
        markets,
        Path(a.root),
        probe_hours(start, end) if a.probe else sample_hours(start, end),
        base=a.base,
        workers=a.workers,
        keep=a.keep,
    )
    rows.sort(key=lambda r: (r["market"], r["hour"]))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[f.name for f in fields(HourQuality)])
        w.writeheader()
        w.writerows(rows)
    if a.probe:
        pres = probe_summary(rows)
        Path(a.summary).write_text(json.dumps(pres, indent=1) + "\n")
        for m, v in pres["markets"].items():
            print(
                f"{m}: {v['good']}/{v['hours']} good ({v['share_good']:.0%}), {v['missing']} missing,"
                f" {v['errors']} errors, {v['chained']} chained; first good {v['first_good_month']};"
                f" {'enters' if v['enters'] else 'does not enter'}; bad: {' '.join(v['bad_months']) or '-'}"
            )
        print(f"enter step 8: {', '.join(pres['enter']) or 'none'}")
        return 0
    res = summary(rows)
    Path(a.summary).write_text(json.dumps(res, indent=1) + "\n")
    for m, v in res["markets"].items():
        dev, hold = v["good_by_period"]["development"], v["good_by_period"]["holdout"]
        print(
            f"{m}: {v['good']}/{v['hours']} good, {v['missing']} missing, {v['errors']} errors,"
            f" {v['chained']} chained; "
            f"development {dev[0]}/{dev[1]}, holdout {hold[0]}/{hold[1]}; "
            f"first run of {BAD_RUN} bad days starts {v['first_bad_run_start']}"
            f" (last good before it {v['last_good_before_first_bad_run']})"
        )
        for month, s in v["months"].items():
            print(f"  {month}: {s['good']}/{s['hours']} good, {s['missing']} missing, {s['chained']} chained")
    return 0


if __name__ == "__main__":
    sys.exit(main())
