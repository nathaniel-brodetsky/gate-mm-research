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

`download` fetches the daily zips with their SHA-256 checksums verified, resumably; days from 2026-01-01
are refused unless a registered hypothesis opens them, as for the klines. `build` keeps the last snapshot
of every minute and writes one parquet per contract with a column per band: d_<band> (depth) and
n_<band> (notional), the band named m (bid) or p (ask) and its percentage, e.g. d_m1 and n_p0_2.
`check` reads the built minutes against the 5-minute bars and writes, per contract and day: minutes
covered, snapshots with every band, cumulative depth that shrinks outward, and snapshots whose innermost
bands imply a price (notional / depth) off the market, by one of two rules: `close` (step 2: more than 2%
from the last 5-minute close) or `range` (step 4: more than 1.5% outside the snapshot's own 5-minute bar,
low to high); a day is bad if fewer than 90% of its minutes are covered, or more than 5% of its snapshots
lack a band, shrink outward or miss the price.

Usage:
    python -m mmlab.data_ingestion.binance_bookdepth availability configs/universe_B001.json \
        --out results/binance/B001_bookdepth_days.csv
    python -m mmlab.data_ingestion.binance_bookdepth download configs/universe_B001.json \
        data/raw/binance_bookdepth --start 2023-01-01 --end 2025-12-31 --exclude EOSUSDT
    python -m mmlab.data_ingestion.binance_bookdepth build configs/universe_B001.json \
        data/raw/binance_bookdepth data/processed/B001_bookdepth_1m --exclude EOSUSDT
    python -m mmlab.data_ingestion.binance_bookdepth check data/processed/B001_bookdepth_1m \
        data/processed/B001_5m --out results/binance/B001_bookdepth_quality.csv \
        --bad-days results/binance/B001_bookdepth_bad_days.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl

from mmlab.data_ingestion import binance_archive as ba

PREFIX: Final = "data/futures/um/daily/bookDepth/"
DEV_END: Final = "2025-12-31"
HOLDOUT_START: Final = "2026-01-01"
MINUTE_MS: Final = 60_000
FIVE_MS: Final = 300_000
PRICE_TOL: Final = 0.02  # rule "close": innermost bands' notional / depth against the last 5-minute close
RANGE_TOL: Final = 0.015  # rule "range": how far outside its own 5-minute bar's low-high range it may lie
MIN_COVER: Final = 0.9  # minutes of a day with a snapshot
MAX_BAD_SHARE: Final = 0.05  # snapshots of a day lacking a band, shrinking outward or missing the price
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


def day_url(symbol: str, day: str, base: str = ba.BASE_URL) -> str:
    q = urllib.parse.quote(symbol, safe="")
    return f"{base}/{PREFIX}{q}/{q}-bookDepth-{day}.zip"


def download(
    symbols: Sequence[str],
    raw: Path,
    start: str,
    end: str,
    opener: urllib.request.OpenerDirector,
    base: str = ba.BASE_URL,
    sleep: float = 0.05,
    open_holdout: str | None = None,
    hypotheses_dir: Path = Path("hypotheses"),
) -> dict[str, Any]:
    if end >= HOLDOUT_START and (why := ba.holdout_allowed(open_holdout, hypotheses_dir)):
        raise PermissionError(why)
    counts = {"downloaded": 0, "kept": 0, "missing": 0}
    missing: dict[str, list[str]] = {}
    for s in symbols:
        folder = raw / s
        folder.mkdir(parents=True, exist_ok=True)
        for day in _span(start, end):
            target = folder / f"{s}-bookDepth-{day}.zip"
            ok = folder / f"{target.name}.sha256"
            if (
                target.is_file()
                and ok.is_file()
                and ok.read_text().strip() == ba._sha256(target.read_bytes())
            ):
                counts["kept"] += 1
                continue
            url = day_url(s, day, base)
            status, body = ba._get(opener, url)
            if status == 404:
                counts["missing"] += 1
                missing.setdefault(s, []).append(day)
                continue
            if status != 200:
                raise RuntimeError(f"{url}: HTTP {status}")
            cstatus, cbody = ba._get(opener, url + ".CHECKSUM")
            if cstatus != 200:
                raise RuntimeError(f"{url}.CHECKSUM: HTTP {cstatus}")
            digest = ba._sha256(body)
            if digest != ba._checksum(cbody):
                raise RuntimeError(f"{url}: checksum mismatch")
            target.write_bytes(body)
            ok.write_text(digest + "\n")
            counts["downloaded"] += 1
            time.sleep(sleep)
    return {"start": start, "end": end, **counts, "missing_days": missing}


def _ms(col: pl.Series) -> pl.Series:
    """Timestamps as UTC milliseconds, from 'YYYY-MM-DD HH:MM:SS' text or from integers (us taken to ms)."""
    if col.dtype == pl.String:
        return col.str.strptime(pl.Datetime("ms"), "%Y-%m-%d %H:%M:%S", strict=True).dt.epoch("ms")
    v = col.cast(pl.Int64)
    return pl.Series(col.name, np.where(v.to_numpy() > 10**14, v.to_numpy() // 1000, v.to_numpy()))


def parse_day(body: bytes) -> pl.DataFrame:
    """Rows (t_ms, percentage, depth, notional) of one daily zip, with or without a header row."""
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one CSV in the zip, found {names}")
        text = z.read(names[0])
    header = text[:9].lower() == b"timestamp"
    df = pl.read_csv(
        io.BytesIO(text),
        has_header=header,
        new_columns=["timestamp", "percentage", "depth", "notional"],
        schema_overrides={"percentage": pl.Float64, "depth": pl.Float64, "notional": pl.Float64},
    )
    return df.select(
        _ms(df["timestamp"]).alias("t_ms"), pl.col("percentage"), pl.col("depth"), pl.col("notional")
    )


def band_name(pct: float) -> str:
    """-1.0 -> m1, 0.2 -> p0_2."""
    return ("m" if pct < 0 else "p") + f"{abs(pct):g}".replace(".", "_")


def minutes(rows: pl.DataFrame) -> pl.DataFrame:
    """The last snapshot of every minute, a column per band: d_<band> and n_<band>."""
    rows = rows.with_columns((pl.col("t_ms") // MINUTE_MS * MINUTE_MS).alias("minute"))
    last = rows.group_by("minute").agg(pl.col("t_ms").max().alias("t_last"))
    snap = rows.join(last, on="minute").filter(pl.col("t_ms") == pl.col("t_last"))
    snap = snap.unique(["minute", "percentage"], keep="last").with_columns(
        pl.col("percentage").map_elements(band_name, return_dtype=pl.String).alias("band")
    )
    d = snap.pivot(on="band", index=["minute", "t_ms"], values="depth")
    n = snap.pivot(on="band", index=["minute", "t_ms"], values="notional")
    bands = [c for c in d.columns if c not in ("minute", "t_ms")]
    d = d.rename({b: f"d_{b}" for b in bands})
    n = n.rename({b: f"n_{b}" for b in bands})
    return d.join(n, on=["minute", "t_ms"]).sort("minute")


def build_symbol(folder: Path, symbol: str) -> pl.DataFrame:
    frames = [minutes(parse_day(p.read_bytes())) for p in sorted(folder.glob(f"{symbol}-bookDepth-*.zip"))]
    if not frames:
        return pl.DataFrame(schema={"minute": pl.Int64, "t_ms": pl.Int64})
    return pl.concat(frames, how="diagonal").unique("minute", keep="last").sort("minute")


def build(symbols: Sequence[str], raw: Path, out: Path) -> list[dict[str, Any]]:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in symbols:
        df = build_symbol(raw / s, s)
        df.write_parquet(out / f"{s}.parquet")
        rows.append(
            {"symbol": s, "minutes": df.height, "bands": len([c for c in df.columns if c.startswith("d_")])}
        )
    return rows


def _side_bands(columns: Sequence[str], side: str) -> list[str]:
    """Band names of one side ('m' or 'p') from the d_ columns, nearest the price first."""
    names = [c[2:] for c in columns if c.startswith(f"d_{side}")]
    return sorted(names, key=lambda b: float(b[1:].replace("_", ".")))


def check_symbol(book: pl.DataFrame, closes: pl.DataFrame, rule: str = "close") -> pl.DataFrame:
    """Per day: minutes covered, and the shares of snapshots lacking a band, shrinking outward, or whose
    innermost bands imply a price off the market. Rule "close" (step 2): more than PRICE_TOL from the
    last 5-minute close, which also flags real moves of more than 2% within minutes. Rule "range" (step 4):
    more than RANGE_TOL outside the low-high range of the 5-minute bar that holds the snapshot, which a
    fast fall does not trip but a depth series stuck at an old price does."""
    bid, ask = _side_bands(book.columns, "m"), _side_bands(book.columns, "p")
    d = [f"d_{b}" for b in bid + ask]
    if rule == "close":
        bars = closes.select((pl.col("open_time") + FIVE_MS).alias("bar_end"), pl.col("close")).sort(
            "bar_end"
        )
        b = book.sort("t_ms").join_asof(bars, left_on="t_ms", right_on="bar_end", strategy="backward")
        b = b.with_columns(
            pl.when(pl.col("t_ms") - pl.col("bar_end") <= 2 * FIVE_MS).then(pl.col("close")).alias("close")
        )
    elif rule == "range":
        bars = closes.select("open_time", "low", "high").sort("open_time")
        b = book.sort("t_ms").join_asof(bars, left_on="t_ms", right_on="open_time", strategy="backward")
        inside = pl.col("t_ms") - pl.col("open_time") < FIVE_MS
        b = b.with_columns(
            pl.when(inside).then(pl.col("low")).alias("low"),
            pl.when(inside).then(pl.col("high")).alias("high"),
            pl.when(inside).then(pl.col("high")).alias("close"),  # marks the snapshot as priced
        )
    else:
        raise ValueError(f"unknown price rule {rule!r}")
    full = pl.all_horizontal([pl.col(c).is_not_null() for c in d]) if d else pl.lit(False)
    shrink = pl.lit(False)
    for side in (bid, ask):
        for inner, outer in itertools.pairwise(side):
            shrink = shrink | (pl.col(f"d_{outer}") < pl.col(f"d_{inner}") * (1 - 1e-9))
    miss = pl.lit(False)
    for side in (bid[:1], ask[:1]):
        for band in side:
            implied = pl.col(f"n_{band}") / pl.col(f"d_{band}")
            if rule == "close":
                miss = miss | ((implied / pl.col("close") - 1).abs() > PRICE_TOL)
            else:
                off = (implied < pl.col("low") * (1 - RANGE_TOL)) | (
                    implied > pl.col("high") * (1 + RANGE_TOL)
                )
                miss = miss | off
    b = b.with_columns(
        (pl.col("minute") // 86_400_000).alias("day_n"),
        full.alias("full"),
        shrink.fill_null(False).alias("shrink"),
        miss.fill_null(False).alias("miss"),
        pl.col("close").is_not_null().alias("priced"),
    )
    out = (
        b.group_by("day_n")
        .agg(
            pl.len().alias("minutes"),
            pl.col("full").mean().alias("full_share"),
            pl.col("shrink").mean().alias("shrink_share"),
            (pl.col("miss").sum() / pl.col("priced").sum().clip(lower_bound=1)).alias("miss_share"),
        )
        .with_columns(
            (pl.col("day_n") * 86_400_000).cast(pl.Datetime("ms")).dt.strftime("%Y-%m-%d").alias("day"),
            (pl.col("minutes") / 1440).alias("cover"),
        )
        .with_columns(
            (
                (pl.col("cover") < MIN_COVER)
                | (pl.col("full_share") < 1 - MAX_BAD_SHARE)
                | (pl.col("shrink_share") > MAX_BAD_SHARE)
                | (pl.col("miss_share") > MAX_BAD_SHARE)
            ).alias("bad")
        )
        .sort("day_n")
        .select("day", "minutes", "cover", "full_share", "shrink_share", "miss_share", "bad")
    )
    return out


def check(books: Path, fives: Path, rule: str = "close") -> pl.DataFrame:
    parts = []
    cols = ["open_time", "close"] if rule == "close" else ["open_time", "low", "high"]
    for path in sorted(books.glob("*.parquet")):
        closes = pl.read_parquet(fives / path.name, columns=cols)
        parts.append(
            check_symbol(pl.read_parquet(path), closes, rule).with_columns(pl.lit(path.stem).alias("symbol"))
        )
    return pl.concat(parts).select("symbol", pl.exclude("symbol"))


def main(argv: Sequence[str] | None = None, opener: urllib.request.OpenerDirector | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Binance USD-M bookDepth files: availability, download, build, check."
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    a_ = sub.add_parser("availability")
    a_.add_argument("universe")
    a_.add_argument("--out", required=True)
    a_.add_argument("--list-url", default=ba.LIST_URL)
    a_.add_argument("--sleep", type=float, default=0.2)
    d_ = sub.add_parser("download")
    d_.add_argument("universe")
    d_.add_argument("raw")
    d_.add_argument("--start", required=True)
    d_.add_argument("--end", required=True)
    d_.add_argument("--exclude", default="")
    d_.add_argument("--open-holdout", default=None)
    d_.add_argument("--base", default=ba.BASE_URL)
    d_.add_argument("--sleep", type=float, default=0.05)
    b_ = sub.add_parser("build")
    b_.add_argument("universe")
    b_.add_argument("raw")
    b_.add_argument("out")
    b_.add_argument("--exclude", default="")
    c_ = sub.add_parser("check")
    c_.add_argument("books")
    c_.add_argument("fives")
    c_.add_argument("--out", required=True)
    c_.add_argument("--bad-days", required=True)
    c_.add_argument("--price-rule", default="close", choices=["close", "range"])
    a = p.parse_args(argv)
    if a.cmd == "check":
        q = check(Path(a.books), Path(a.fives), a.price_rule)
        for path in (Path(a.out), Path(a.bad_days)):
            path.parent.mkdir(parents=True, exist_ok=True)
        monthly = (
            q.with_columns(pl.col("day").str.slice(0, 7).alias("month"))
            .group_by("symbol", "month")
            .agg(
                pl.len().alias("days"),
                pl.col("bad").sum().alias("bad_days"),
                pl.col("cover").mean(),
                pl.col("full_share").mean(),
                pl.col("shrink_share").mean(),
                pl.col("miss_share").mean(),
            )
            .sort("symbol", "month")
        )
        monthly.write_csv(a.out)
        q.filter(pl.col("bad")).write_csv(a.bad_days)
        for sym in q["symbol"].unique(maintain_order=True).to_list():
            g = q.filter(pl.col("symbol") == sym)
            cover, full = float(g["cover"].mean()), float(g["full_share"].mean())  # type: ignore[arg-type]
            shrink, miss = float(g["shrink_share"].mean()), float(g["miss_share"].mean())  # type: ignore[arg-type]
            print(
                f"{sym:<10} days {g.height:>4}  bad {int(g['bad'].sum()):>3}  cover {cover:.3f}  "
                f"full {full:.3f}  shrink {shrink:.4f}  price miss {miss:.4f}"
            )
        return 0
    symbols = json.loads(Path(a.universe).read_text())["symbols"]
    if a.cmd in ("download", "build"):
        drop = {x for x in a.exclude.split(",") if x}
        symbols = [s for s in symbols if s not in drop]
    if a.cmd == "build":
        for r in build(symbols, Path(a.raw), Path(a.out)):
            print(f"{r['symbol']:<12} minutes {r['minutes']}  bands {r['bands']}")
        return 0
    opener = opener or urllib.request.build_opener()
    if a.cmd == "download":
        try:
            res = download(symbols, Path(a.raw), a.start, a.end, opener, a.base, a.sleep, a.open_holdout)
        except PermissionError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        got, kept, miss_n = res["downloaded"], res["kept"], res["missing"]
        print(f"{a.start}..{a.end}: {got} downloaded, {kept} kept, {miss_n} missing")
        for s, ds in res["missing_days"].items():
            print(f"  {s}: missing {len(ds)} days, e.g. {', '.join(ds[:5])}")
        return 0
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
