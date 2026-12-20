"""Binance USD-M futures klines (1h, and 5m for the intraday track) from the public archive, read-only.

For the MF-TDA real-data targets (docs/mftda-plan.md). No keys: public files only.

- `universe`: every USDT-quoted symbol in the archive's monthly-klines listing (paged, delisted
  contracts included) whose 1h file for 2020-01 exists, i.e. every USD-M perpetual trading in the
  first month of the archive. The rule is fixed before any price is read: no survivorship bias.
- `download`: monthly 1h zips with their SHA-256 checksums verified, one folder per symbol; resumable
  (verified files are skipped); a month the archive does not have is recorded, not an error. Months
  from 2026-01 (the holdout) are refused unless `--open-holdout H-NNN` names a hypothesis file in
  `hypotheses/` whose status is registered or later.
- `build`: one parquet per symbol (open time in ms, OHLC, volumes, trade count), sorted and
  de-duplicated, and a summary row per symbol: first and last bar, rows, gaps in the bar grid.
- `--interval 5m` (download and build) reads the archive's 5-minute klines instead, for the intraday
  track (docs/intraday-plan.md); file names carry the interval, and the holdout rule is the same.
- `--market spot` (download) reads spot klines from the same archive, for docs/spot-plan.md; the files
  have the same layout and the holdout rule is the same.

Files from 2022 on start with a header row; earlier ones do not. Times are in milliseconds (a value
above 10^14 is taken as microseconds and converted).

Usage:
    python -m mmlab.data_ingestion.binance_archive universe --out configs/universe_B001.json
    python -m mmlab.data_ingestion.binance_archive download configs/universe_B001.json data/raw/binance_um \
        --start 2020-01 --end 2025-12
    python -m mmlab.data_ingestion.binance_archive build configs/universe_B001.json data/raw/binance_um \
        data/processed/B001_1h --summary results/binance/B001_summary.csv
    python -m mmlab.data_ingestion.binance_archive download configs/universe_B001.json \
        data/raw/binance_um_5m --interval 5m --start 2020-01 --end 2025-12
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl

from mmlab.hypothesis_registry import registry

BASE_URL: Final = "https://data.binance.vision"
LIST_URL: Final = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
PREFIX: Final = "data/futures/um/monthly/klines/"
PREFIXES: Final = {"um": PREFIX, "spot": "data/spot/monthly/klines/"}  # markets `download` can read
INTERVAL: Final = "1h"
FIRST_MONTH: Final = "2020-01"
HOLDOUT_START: Final = "2026-01"
HOUR_MS: Final = 3_600_000
STEP_MS: Final = {"1h": HOUR_MS, "5m": 300_000}  # the intervals this client reads
USER_AGENT: Final = "mmlab-archive/0.1"
COLUMNS: Final = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
)
KEEP: Final = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "count",
    "taker_buy_volume",
)
_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_YM = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _get(opener: urllib.request.OpenerDirector, url: str, timeout: float = 60.0) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as e:
        return int(e.code), b""


def _head(opener: urllib.request.OpenerDirector, url: str, timeout: float = 30.0) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as e:
        return int(e.code)


def months(start: str, end: str) -> list[str]:
    """'YYYY-MM' from start to end, both included."""
    for ym in (start, end):
        if not _YM.match(ym):
            raise ValueError(f"bad month: {ym!r}")
    y, m = int(start[:4]), int(start[5:])
    out = []
    while f"{y:04d}-{m:02d}" <= end:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def kline_url(
    symbol: str, ym: str, base: str = BASE_URL, interval: str = INTERVAL, market: str = "um"
) -> str:
    """The monthly zip's URL; the symbol is percent-encoded (the listing has non-ASCII symbols)."""
    if interval not in STEP_MS:
        raise ValueError(f"interval {interval!r} is not one of {sorted(STEP_MS)}")
    if market not in PREFIXES:
        raise ValueError(f"market {market!r} is not one of {sorted(PREFIXES)}")
    q = urllib.parse.quote(symbol, safe="")
    return f"{base}/{PREFIXES[market]}{q}/{interval}/{q}-{interval}-{ym}.zip"


def listing_pages(
    opener: urllib.request.OpenerDirector, list_url: str = LIST_URL, sleep: float = 0.2
) -> Iterator[list[str]]:
    """Symbols under the monthly-klines prefix, one page (up to 1,000) at a time."""
    marker = ""
    while True:
        query = urllib.parse.urlencode({"delimiter": "/", "prefix": PREFIX, "marker": marker})
        status, body = _get(opener, f"{list_url}?{query}")
        if status != 200:
            raise RuntimeError(f"listing returned HTTP {status}")
        root = ET.fromstring(body)
        prefixes = [p.text or "" for p in root.findall("s3:CommonPrefixes/s3:Prefix", _NS)]
        yield [p[len(PREFIX) :].strip("/") for p in prefixes]
        truncated = (root.findtext("s3:IsTruncated", default="false", namespaces=_NS) or "").lower() == "true"
        if not truncated:
            return
        marker = root.findtext("s3:NextMarker", default="", namespaces=_NS) or (
            prefixes[-1] if prefixes else ""
        )
        if not marker:
            raise RuntimeError("truncated listing without a marker")
        time.sleep(sleep)


def universe(
    opener: urllib.request.OpenerDirector,
    list_url: str = LIST_URL,
    base: str = BASE_URL,
    month: str = FIRST_MONTH,
    sleep: float = 0.1,
) -> dict[str, Any]:
    listed = sorted({s for page in listing_pages(opener, list_url) for s in page})
    candidates = [s for s in listed if s.endswith("USDT")]
    chosen, failed = [], []
    for s in candidates:
        status = _head(opener, kline_url(s, month, base))
        if status == 200:
            chosen.append(s)
        elif status != 404:
            failed.append({"symbol": s, "status": status})
        time.sleep(sleep)
    if failed:
        raise RuntimeError(f"{len(failed)} symbols could not be checked, e.g. {failed[:3]}")
    return {
        "id": "B-001",
        "created": date.today().isoformat(),
        "rule": f"USDT-quoted USD-M futures with a {INTERVAL} kline file for {month} in the archive listing",
        "listed": len(listed),
        "usdt_listed": len(candidates),
        "symbols": chosen,
    }


def _checksum(body: bytes) -> str:
    """The SHA-256 hex digest at the start of a .CHECKSUM file ('<hex>  <name>')."""
    text = body.decode().strip()
    digest = text.split()[0].lower() if text else ""
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"bad checksum file: {text[:80]!r}")
    return digest


def holdout_allowed(hypothesis: str | None, hypotheses_dir: Path) -> str | None:
    """None if `hypothesis` names a registered hypothesis file; otherwise why the holdout stays shut."""
    if not hypothesis:
        return f"months from {HOLDOUT_START} are the holdout: name a registered hypothesis (--open-holdout)"
    found = list(hypotheses_dir.glob(f"{hypothesis}-*.md"))
    if len(found) != 1:
        return f"no hypothesis file {hypothesis}-*.md in {hypotheses_dir}"
    h = registry.parse(found[0])
    if h.status not in ("registered", "running", "rejected", "accepted"):
        return f"{hypothesis} is {h.status}, not registered"
    return None


def download(
    symbols: Sequence[str],
    raw: Path,
    start: str,
    end: str,
    opener: urllib.request.OpenerDirector,
    base: str = BASE_URL,
    sleep: float = 0.1,
    open_holdout: str | None = None,
    hypotheses_dir: Path = Path("hypotheses"),
    interval: str = INTERVAL,
    market: str = "um",
) -> dict[str, Any]:
    if end >= HOLDOUT_START and (why := holdout_allowed(open_holdout, hypotheses_dir)):
        raise PermissionError(why)
    counts = {"downloaded": 0, "kept": 0, "missing": 0}
    missing: dict[str, list[str]] = {}
    for s in symbols:
        folder = raw / s
        folder.mkdir(parents=True, exist_ok=True)
        for ym in months(start, end):
            target = folder / f"{s}-{interval}-{ym}.zip"
            ok = folder / f"{target.name}.sha256"
            if target.is_file() and ok.is_file() and ok.read_text().strip() == _sha256(target.read_bytes()):
                counts["kept"] += 1
                continue
            url = kline_url(s, ym, base, interval, market)
            status, body = _get(opener, url)
            if status == 404:
                counts["missing"] += 1
                missing.setdefault(s, []).append(ym)
                continue
            if status != 200:
                raise RuntimeError(f"{url}: HTTP {status}")
            cstatus, cbody = _get(opener, url + ".CHECKSUM")
            if cstatus != 200:
                raise RuntimeError(f"{url}.CHECKSUM: HTTP {cstatus}")
            digest = _sha256(body)
            if digest != _checksum(cbody):
                raise RuntimeError(f"{url}: checksum mismatch")
            target.write_bytes(body)
            ok.write_text(digest + "\n")
            counts["downloaded"] += 1
            time.sleep(sleep)
    return {"start": start, "end": end, "interval": interval, **counts, "missing_months": missing}


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def parse_klines(body: bytes) -> pl.DataFrame:
    """Rows of one monthly zip; a header row (files from 2022 on) is skipped."""
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one CSV in the zip, found {names}")
        text = z.read(names[0]).decode()
    rows = [r for r in csv.reader(io.StringIO(text)) if r and r[0].strip().isdigit()]
    if any(len(r) != len(COLUMNS) for r in rows):
        raise ValueError("a kline row does not have 12 fields")
    if not rows:
        return _empty()
    a = np.array(rows, dtype=object)
    t = a[:, 0].astype(np.int64)
    t = np.where(t > 10**14, t // 1000, t)  # microseconds -> milliseconds
    data: dict[str, Any] = {"open_time": t}
    for c in KEEP[1:]:
        i = COLUMNS.index(c)
        data[c] = a[:, i].astype(np.int64) if c == "count" else a[:, i].astype(np.float64)
    return pl.DataFrame(data)


def build_symbol(folder: Path, symbol: str, interval: str = INTERVAL) -> pl.DataFrame:
    frames = [parse_klines(p.read_bytes()) for p in sorted(folder.glob(f"{symbol}-{interval}-*.zip"))]
    if not frames:
        return _empty()
    return pl.concat(frames).unique("open_time", keep="last").sort("open_time")


def _empty() -> pl.DataFrame:
    return pl.DataFrame(schema={c: (pl.Int64 if c in ("open_time", "count") else pl.Float64) for c in KEEP})


def summarize(df: pl.DataFrame, symbol: str, step_ms: int = HOUR_MS) -> dict[str, Any]:
    """Rows, span and grid gaps; counts are named in hours for 1h bars (as before) and in bars otherwise."""
    t = df["open_time"].to_numpy()
    d = np.diff(t)
    unit = "hours" if step_ms == HOUR_MS else "bars"
    return {
        "symbol": symbol,
        "rows": len(t),
        "first": _iso(int(t[0])) if len(t) else "",
        "last": _iso(int(t[-1])) if len(t) else "",
        "gaps": int(np.sum(d != step_ms)),
        f"missing_{unit}": int(np.sum(np.maximum(d // step_ms - 1, 0))),
        "off_grid": int(np.sum(t % step_ms != 0)),
        f"zero_volume_{unit}": int(np.sum(df["volume"].to_numpy() == 0)),
    }


def _iso(ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M", time.gmtime(ms / 1000))


def build(symbols: Sequence[str], raw: Path, out: Path, interval: str = INTERVAL) -> list[dict[str, Any]]:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in symbols:
        df = build_symbol(raw / s, s, interval)
        df.write_parquet(out / f"{s}.parquet")
        rows.append(summarize(df, s, STEP_MS[interval]))
    return rows


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Binance USD-M klines from the public archive.")
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("universe")
    u.add_argument("--out", required=True)
    u.add_argument("--month", default=FIRST_MONTH)
    d = sub.add_parser("download")
    d.add_argument("universe")
    d.add_argument("raw")
    d.add_argument("--start", default=FIRST_MONTH)
    d.add_argument("--end", required=True)
    d.add_argument(
        "--open-holdout", default=None, help="H-NNN: a registered hypothesis that opens the holdout"
    )
    d.add_argument("--sleep", type=float, default=0.1)
    b = sub.add_parser("build")
    b.add_argument("universe")
    b.add_argument("raw")
    b.add_argument("out")
    b.add_argument("--summary", required=True)
    for x in (d, b):
        x.add_argument("--interval", default=INTERVAL, choices=sorted(STEP_MS))
    d.add_argument("--market", default="um", choices=sorted(PREFIXES), help="um: USD-M futures; spot")
    for x in (u, d):
        x.add_argument("--base", default=BASE_URL)
    u.add_argument("--list-url", default=LIST_URL)
    return p


def main(argv: Sequence[str] | None = None, opener: urllib.request.OpenerDirector | None = None) -> int:
    a = _parser().parse_args(argv)
    opener = opener or urllib.request.build_opener()
    if a.cmd == "universe":
        res = universe(opener, a.list_url, a.base, a.month)
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
        n, usdt, listed = len(res["symbols"]), res["usdt_listed"], res["listed"]
        print(f"{n} of {usdt} USDT symbols ({listed} listed): {' '.join(res['symbols'])}")
        return 0
    symbols = json.loads(Path(a.universe).read_text())["symbols"]
    if a.cmd == "download":
        try:
            res = download(
                symbols,
                Path(a.raw),
                a.start,
                a.end,
                opener,
                a.base,
                a.sleep,
                a.open_holdout,
                interval=a.interval,
                market=a.market,
            )
        except PermissionError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        got, kept, miss = res["downloaded"], res["kept"], res["missing"]
        print(f"{a.interval} {a.start}..{a.end}: {got} downloaded, {kept} kept, {miss} missing")
        for s, ms in res["missing_months"].items():
            print(f"  {s}: missing {ms[0]}..{ms[-1]} ({len(ms)} months)")
        return 0
    rows = build(symbols, Path(a.raw), Path(a.out), a.interval)
    path = Path(a.summary)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        span = f"{r['first']} .. {r['last']}"
        missing = r.get("missing_hours", r.get("missing_bars"))
        unit = "h" if "missing_hours" in r else "bars"
        print(f"{r['symbol']:<12} {span}  rows {r['rows']}  gaps {r['gaps']}  missing {unit} {missing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
