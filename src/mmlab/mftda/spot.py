"""The spot confirmation of docs/spot-plan.md. Step 2: which calendar windows are whole, from timestamps.

`windows` reads the open times of the 5-minute spot bars of universe S-001 and nothing else: for each
symbol the bars present, the breaks in the grid, and the calendar windows of 16,384 returns that have
every bar. No price enters.

Usage:
    python -m mmlab.mftda.spot windows data/processed/S001_5m --out results/binance/S001_5m_windows.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from mmlab.mftda import sources as so

Ints = NDArray[np.int64]

PERIOD: tuple[int, int] = (1527811200000, 1577836800000)  # 2018-06-01 to 2020-01-01
MIN_CONTRACTS = 6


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


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="The spot confirmation of docs/spot-plan.md.")
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("windows", help="which calendar windows are whole (timestamps only)")
    w.add_argument("data", help="directory of 5-minute parquet files, one per symbol")
    w.add_argument("--window", type=int, default=so.WINDOW)
    w.add_argument("--out", required=True)
    a = p.parse_args(argv)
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
