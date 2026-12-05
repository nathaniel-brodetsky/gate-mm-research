"""An interactive explorer of the framework on Binance B-001: rare, precise rules for large falls.

A tool for looking, not a test. It reads the cache of target 2 (`data/interim/mftda_B001_features.parquet`:
one decision a day per contract and bar, 2020-2025, with the 13 statistics, the 16 framework features and
the deepest fall over the next 1 and 7 days) and writes one HTML file with the data inside. In a browser one
picks up to three features with percentile thresholds and sees the rule on a 2D map, in a 3D cloud, as a
precision curve and on a timeline.

A rare, precise rule is easy to find by chance, so the page is built against that:
- thresholds are percentiles of the exploration years 2020-2023, and every number on screen comes from
  those years until "check" is pressed for a rule; the page counts the checks of 2024-2025;
- signals are grouped into episodes (signal days at most the horizon apart, on any contract), and the lower
  bound of precision resamples whole episodes;
- each rule is set against a volatility twin: as many exploration signals, from EWMA volatility alone.
A rule found here is a candidate. Its test is data after 2026-11, with the rule registered before the data
are read.

Usage:
    python -m mmlab.mftda.explorer data/interim/mftda_B001_features.parquet \
        --out data/interim/explorer/framework_explorer.html
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from mmlab.mftda import binance_explore as be

F = NDArray[np.float64]

PAGE = Path(__file__).with_name("explorer_page.html")
PLACEHOLDER = "/*__DATA__*/null"
EXPLORE_YEARS = (2020, 2023)
CHECK_YEARS = (2024, 2025)
FEATURES = (*be.FRAME_COLS, *be.BASE_COLS)
LABELS = ("dd_1d", "dd_7d")
DIGITS = 5  # significant digits kept in the page
DEFAULT_CELL = ("4h", 7, 0.20)  # the cell of the target 8 candidate


def rounded(x: F) -> list[float | None]:
    """Values to DIGITS significant digits; None for NaN or infinity (JSON has neither)."""
    return [float(f"{v:.{DIGITS}g}") if math.isfinite(v) else None for v in x.tolist()]


def period_of(years: NDArray[np.int64]) -> NDArray[np.int64]:
    """0 for exploration years, 1 for check years, -1 otherwise."""
    explore = (years >= EXPLORE_YEARS[0]) & (years <= EXPLORE_YEARS[1])
    check = (years >= CHECK_YEARS[0]) & (years <= CHECK_YEARS[1])
    return np.where(explore, 0, np.where(check, 1, -1)).astype(np.int64)


def payload(df: pl.DataFrame, source: str = "", digest: str = "") -> dict[str, Any]:
    """The page's data, by column: every decision with finite features in the exploration or check years."""
    missing = [c for c in ("symbol", "bar", "t_ms", *FEATURES, *LABELS) if c not in df.columns]
    if missing:
        raise ValueError(f"the cache lacks columns: {', '.join(missing)}")
    t = df["t_ms"].to_numpy().astype(np.int64)
    finite = np.isfinite(df.select(FEATURES).to_numpy()).all(axis=1)
    period = period_of(be.year_of(t))
    keep = finite & (period >= 0)
    sub = df.filter(pl.Series(keep)).sort(["bar", "t_ms", "symbol"])
    symbols = sorted(sub["symbol"].unique().to_list())
    bars = sorted(sub["bar"].unique().to_list())
    sym_index = {s: k for k, s in enumerate(symbols)}
    bar_index = {b: k for k, b in enumerate(bars)}
    ts = sub["t_ms"].to_numpy().astype(np.int64)
    cols: dict[str, list[Any]] = {
        "symbol": [sym_index[s] for s in sub["symbol"].to_list()],
        "bar": [bar_index[b] for b in sub["bar"].to_list()],
        "day": (ts // be.DAY_MS).tolist(),
        "period": period_of(be.year_of(ts)).tolist(),
    }
    for c in (*LABELS, *FEATURES):
        cols[c] = rounded(sub[c].to_numpy().astype(np.float64))
    return {
        "source": source,
        "sha256": digest,
        "symbols": symbols,
        "bars": bars,
        "framework": list(be.FRAME_COLS),
        "statistics": list(be.BASE_COLS),
        "explore_years": list(EXPLORE_YEARS),
        "check_years": list(CHECK_YEARS),
        "rows": sub.height,
        "dropped_nonfinite": int((~finite).sum()),
        "dropped_outside_years": int((finite & (period < 0)).sum()),
        "columns": cols,
    }


def page(data: dict[str, Any], built: str = "") -> str:
    """The HTML page with `data` inside; '</' is escaped so no value can close the script."""
    template = PAGE.read_text(encoding="utf-8")
    if template.count(PLACEHOLDER) != 1:
        raise ValueError(f"{PAGE.name} must hold {PLACEHOLDER} exactly once")
    blob = json.dumps({**data, "built": built}, separators=(",", ":"), allow_nan=False)
    return template.replace(PLACEHOLDER, blob.replace("</", "<\\/"))


def base_rates(data: dict[str, Any], bar: str, days: int, fall: float) -> dict[str, tuple[int, int]]:
    """(decisions with a label, falls of at least `fall`) per period, for one bar and horizon."""
    c = data["columns"]
    b = data["bars"].index(bar) if bar in data["bars"] else -1
    out = {"explore": (0, 0), "check": (0, 0)}
    for name, p in (("explore", 0), ("check", 1)):
        dd = [
            d
            for d, bb, pp in zip(c[f"dd_{days}d"], c["bar"], c["period"], strict=True)
            if bb == b and pp == p
        ]
        lab = [d for d in dd if d is not None]
        out[name] = (len(lab), sum(1 for d in lab if d <= -fall))
    return out


def summary(data: dict[str, Any]) -> list[str]:
    lines = [
        f"explorer: {data['rows']} decisions, {len(data['symbols'])} contracts, "
        f"bars {', '.join(data['bars'])}; dropped {data['dropped_nonfinite']} with non-finite features, "
        f"{data['dropped_outside_years']} outside {EXPLORE_YEARS[0]}-{CHECK_YEARS[1]}"
    ]
    bar, days, fall = DEFAULT_CELL
    r = base_rates(data, bar, days, fall)
    parts = []
    for name, years in (("explore", EXPLORE_YEARS), ("check", CHECK_YEARS)):
        n, e = r[name]
        rate = f"{e / n:.3f}" if n else "nan"
        parts.append(f"{name} {years[0]}-{years[1]} {rate} ({e} of {n})")
    lines.append(f"{bar} {days}d fall >= {fall:.0%}, base rate: " + "; ".join(parts))
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Write the framework explorer page from the target 2 cache.")
    p.add_argument("features", help="data/interim/mftda_B001_features.parquet")
    p.add_argument("--out", default="data/interim/explorer/framework_explorer.html")
    a = p.parse_args(argv)
    src = Path(a.features)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    data = payload(pl.read_parquet(src), source=str(src), digest=digest)
    html = page(data, built=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(out)
    for line in summary(data):
        print(line)
    print(f"-> {out} ({out.stat().st_size / 1e6:.1f} MB); open it in a browser")
    return 0


if __name__ == "__main__":
    sys.exit(main())
