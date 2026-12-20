"""Which months of 5-minute spot klines the Binance public archive holds, per USDT symbol, read-only.

Step 1 of docs/spot-plan.md. It reads the archive's file listing only: names of files, no zip and no
price. For every USDT-quoted symbol under the spot monthly-klines prefix, the months up to `--until` that
have a kline file of the interval.

Usage:
    python -m mmlab.data_ingestion.binance_spot_coverage --until 2019-12 \
        --out results/binance/spot_5m_coverage.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from mmlab.data_ingestion import binance_archive as ba

SPOT_PREFIX: Final = "data/spot/monthly/klines/"
INTERVAL: Final = "5m"
_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
# Bases that are a currency or a token pegged to one: their USDT pair is an exchange rate near 1.
PEGGED: Final = frozenset(
    {"AUD", "BUSD", "DAI", "EUR", "GBP", "PAX", "SUSD", "TUSD", "USDC", "USDS", "USDSB"}
)


def _page(opener: urllib.request.OpenerDirector, list_url: str, query: dict[str, str]) -> ET.Element:
    status, body = ba._get(opener, f"{list_url}?{urllib.parse.urlencode(query)}")
    if status != 200:
        raise RuntimeError(f"listing returned HTTP {status}")
    return ET.fromstring(body)


def _truncated(root: ET.Element) -> bool:
    return (root.findtext("s3:IsTruncated", default="false", namespaces=_NS) or "").lower() == "true"


def symbols(
    opener: urllib.request.OpenerDirector, list_url: str, prefix: str = SPOT_PREFIX, sleep: float = 0.05
) -> list[str]:
    """Every symbol folder under the prefix, following the listing's markers."""
    out: list[str] = []
    marker = ""
    while True:
        root = _page(opener, list_url, {"delimiter": "/", "prefix": prefix, "marker": marker})
        found = [p.text or "" for p in root.findall("s3:CommonPrefixes/s3:Prefix", _NS)]
        out += [p[len(prefix) :].strip("/") for p in found]
        if not _truncated(root):
            return sorted(set(out))
        marker = root.findtext("s3:NextMarker", default="", namespaces=_NS) or (found[-1] if found else "")
        if not marker:
            raise RuntimeError("truncated listing without a marker")
        time.sleep(sleep)


def keys(opener: urllib.request.OpenerDirector, list_url: str, prefix: str, sleep: float = 0.05) -> list[str]:
    """Every file key under the prefix."""
    out: list[str] = []
    marker = ""
    while True:
        root = _page(opener, list_url, {"prefix": prefix, "marker": marker})
        found = [k.text or "" for k in root.findall("s3:Contents/s3:Key", _NS)]
        out += found
        if not _truncated(root):
            return out
        marker = root.findtext("s3:NextMarker", default="", namespaces=_NS) or (found[-1] if found else "")
        if not marker:
            raise RuntimeError("truncated listing without a marker")
        time.sleep(sleep)


def months_of(file_keys: Sequence[str], symbol: str, interval: str, until: str) -> list[str]:
    """Months up to `until` that have the symbol's zip of the interval (checksum files do not count)."""
    pat = re.compile(rf"/{re.escape(symbol)}-{re.escape(interval)}-(\d{{4}}-\d{{2}})\.zip$")
    found = {m.group(1) for k in file_keys if (m := pat.search(k))}
    return sorted(ym for ym in found if ym <= until)


def coverage(
    opener: urllib.request.OpenerDirector,
    list_url: str = ba.LIST_URL,
    until: str = "2019-12",
    interval: str = INTERVAL,
    prefix: str = SPOT_PREFIX,
    sleep: float = 0.05,
) -> list[dict[str, Any]]:
    """One row per USDT-quoted symbol with at least one month up to `until`: first and last month, the
    number of months with a file, and whether every month between them has one."""
    ba.months(until, until)  # validates the month
    rows = []
    for s in symbols(opener, list_url, prefix, sleep):
        if not s.endswith("USDT"):
            continue
        q = urllib.parse.quote(s, safe="")
        have = months_of(keys(opener, list_url, f"{prefix}{q}/{interval}/", sleep), s, interval, until)
        if have:
            span = ba.months(have[0], have[-1])
            rows.append({"symbol": s, "first": have[0], "last": have[-1], "months": len(have),
                         "complete": int(len(have) == len(span))})  # fmt: skip
        time.sleep(sleep)
    return rows


def universe(rows: Sequence[dict[str, Any]], start: str, end: str) -> list[str]:
    """Symbols of a coverage table with a file for every month from `start` to `end`, the pegged bases
    left out. The table must have been made with --until equal to `end`."""
    ba.months(start, end)
    out = []
    for r in rows:
        whole = str(r["first"]) <= start and str(r["last"]) == end and int(r["complete"]) == 1
        if whole and str(r["symbol"])[: -len("USDT")] not in PEGGED:
            out.append(str(r["symbol"]))
    return sorted(out)


def main(argv: Sequence[str] | None = None, opener: urllib.request.OpenerDirector | None = None) -> int:
    p = argparse.ArgumentParser(description="Months of spot klines in the Binance archive, per USDT symbol.")
    p.add_argument("--until", default="2019-12")
    p.add_argument("--interval", default=INTERVAL)
    p.add_argument("--list-url", default=ba.LIST_URL)
    p.add_argument("--sleep", type=float, default=0.05)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rows = coverage(opener or urllib.request.build_opener(), a.list_url, a.until, a.interval, sleep=a.sleep)
    if not rows:
        raise SystemExit(f"no USDT symbol has a {a.interval} file up to {a.until}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} USDT symbols with a {a.interval} file up to {a.until}")
    by_first: dict[str, list[str]] = {}
    for r in rows:
        by_first.setdefault(r["first"], []).append(r["symbol"] + ("" if r["complete"] else "*"))
    for ym in sorted(by_first):
        print(f"  from {ym}: {' '.join(by_first[ym])}")
    print("  * a month between the first and the last has no file")
    for start in ("2017-12", "2018-01", "2018-06", "2018-07", "2019-01"):
        full = [r["symbol"] for r in rows if r["first"] <= start and r["last"] == a.until and r["complete"]]
        print(f"  every month from {start} to {a.until}: {len(full)} symbols")
    return 0


if __name__ == "__main__":
    sys.exit(main())
