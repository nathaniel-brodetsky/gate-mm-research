"""Binance USD-M bookDepth files in the public archive (data.binance.vision): which days exist. Read-only.

bookDepth is the archive's only order-book series for USD-M futures: one zip a day per contract, rows of
(timestamp, percentage, depth, notional), the cumulative depth and notional within signed percentage bands
around the price (negative on the bid side), sampled about every 30 seconds. It holds no price levels.
Third-party notes put its start at 2023-01-01 for BTCUSDT and report days where notional / depth strays
from the price; both are checked on the files themselves before any feature is built
(docs/orderbook-plan.md).

`availability` lists, without downloading anything, the daily files of each contract: the first and last
day, how many days exist, and the days missing between them, counted separately before 2026 (the
development period) and after (counted only).

Usage:
    python -m mmlab.data_ingestion.binance_bookdepth availability configs/universe_B001.json \
        --out results/binance/B001_bookdepth_days.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final

from mmlab.data_ingestion import binance_archive as ba

PREFIX: Final = "data/futures/um/daily/bookDepth/"
DEV_END: Final = "2025-12-31"
_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def keys(
    opener: urllib.request.OpenerDirector, symbol: str, list_url: str = ba.LIST_URL, sleep: float = 0.2
) -> list[str]:
    """Every object key under the contract's bookDepth prefix, following the listing's pages."""
    prefix = f"{PREFIX}{symbol}/"
    out: list[str] = []
    marker = ""
    while True:
        query = urllib.parse.urlencode({"prefix": prefix, "marker": marker})
        status, body = ba._get(opener, f"{list_url}?{query}")
        if status != 200:
            raise RuntimeError(f"listing of {symbol} returned HTTP {status}")
        root = ET.fromstring(body)
        page = [k.text or "" for k in root.findall("s3:Contents/s3:Key", _NS)]
        out += page
        truncated = (root.findtext("s3:IsTruncated", default="false", namespaces=_NS) or "").lower() == "true"
        if not truncated:
            return out
        marker = root.findtext("s3:NextMarker", default="", namespaces=_NS) or (page[-1] if page else "")
        if not marker:
            raise RuntimeError("truncated listing without a marker")
        time.sleep(sleep)


def days(symbol: str, names: Sequence[str]) -> list[str]:
    """The days (YYYY-MM-DD) with a zip, sorted; checksum files and other names are ignored."""
    pat = re.compile(
        rf"^{re.escape(PREFIX)}{re.escape(symbol)}/{re.escape(symbol)}-bookDepth-(\d{{4}}-\d{{2}}-\d{{2}})\.zip$"
    )
    found = {m.group(1) for n in names if (m := pat.match(n))}
    return sorted(found)


def _span(a: str, b: str) -> list[str]:
    d0, d1 = date.fromisoformat(a), date.fromisoformat(b)
    return [(d0 + timedelta(days=k)).isoformat() for k in range((d1 - d0).days + 1)]


def summary(symbol: str, ds: Sequence[str], dev_end: str = DEV_END) -> dict[str, Any]:
    dev = [d for d in ds if d <= dev_end]
    later = [d for d in ds if d > dev_end]
    missing = sorted(set(_span(dev[0], dev[-1])) - set(dev)) if dev else []
    return {
        "symbol": symbol,
        "first": dev[0] if dev else "",
        "last_dev": dev[-1] if dev else "",
        "dev_days": len(dev),
        "dev_missing": len(missing),
        "dev_missing_first": ";".join(missing[:10]),
        "later_days": len(later),
    }


def availability(
    opener: urllib.request.OpenerDirector,
    symbols: Sequence[str],
    list_url: str = ba.LIST_URL,
    sleep: float = 0.2,
) -> list[dict[str, Any]]:
    return [summary(s, days(s, keys(opener, s, list_url, sleep))) for s in symbols]


def main(argv: Sequence[str] | None = None, opener: urllib.request.OpenerDirector | None = None) -> int:
    p = argparse.ArgumentParser(description="Binance USD-M bookDepth files: which days exist.")
    sub = p.add_subparsers(dest="cmd", required=True)
    a_ = sub.add_parser("availability")
    a_.add_argument("universe")
    a_.add_argument("--out", required=True)
    a_.add_argument("--list-url", default=ba.LIST_URL)
    a_.add_argument("--sleep", type=float, default=0.2)
    a = p.parse_args(argv)
    opener = opener or urllib.request.build_opener()
    symbols = json.loads(Path(a.universe).read_text())["symbols"]
    rows = availability(opener, symbols, a.list_url, a.sleep)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            f"{r['symbol']:<12} {r['first'] or '-':<10} .. {r['last_dev'] or '-':<10}  "
            f"days {r['dev_days']:>4}  missing {r['dev_missing']:>3}  after 2025: {r['later_days']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
