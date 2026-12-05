from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mmlab.mftda import binance_explore as be
from mmlab.mftda import explorer as ex


def _ms(day: str) -> int:
    return int(np.datetime64(day, "ms").astype(np.int64))


def features_frame(symbols: tuple[str, ...] = ("AAAUSDT", "BBBUSDT")) -> pl.DataFrame:
    """Two contracts, two bars, 20 days in 2021 and 20 in 2024, one day in 2026, one non-finite row."""
    rng = np.random.default_rng(7)
    days = [_ms("2021-03-01") + k * be.DAY_MS for k in range(20)]
    days += [_ms("2024-06-01") + k * be.DAY_MS for k in range(20)]
    days += [_ms("2026-02-01")]
    rows: dict[str, list[object]] = {"symbol": [], "bar": [], "t_ms": []}
    for s in symbols:
        for b in ("4h", "1d"):
            for t in days:
                rows["symbol"].append(s)
                rows["bar"].append(b)
                rows["t_ms"].append(t)
    n = len(rows["t_ms"])
    data: dict[str, object] = dict(rows)
    for c in ex.FEATURES:
        data[c] = rng.standard_normal(n)
    data["dd_7d"] = np.where(np.arange(n) % 4 == 0, -0.25, -0.05)
    dd1 = np.full(n, -0.01)
    dd1[1] = math.nan
    data["dd_1d"] = dd1
    df = pl.DataFrame(data)
    x = df["f_delta_alpha"].to_numpy().copy()
    x[2] = math.nan
    return df.with_columns(pl.Series("f_delta_alpha", x))


def test_payload_splits_periods_and_drops_bad_rows() -> None:
    df = features_frame()
    d = ex.payload(df, source="cache.parquet", digest="ab")
    assert d["dropped_nonfinite"] == 1
    assert d["dropped_outside_years"] == 4  # the 2026 day, for 2 contracts and 2 bars
    assert d["rows"] == df.height - 5
    c = d["columns"]
    assert set(c["period"]) == {0, 1}
    assert d["symbols"] == ["AAAUSDT", "BBBUSDT"]
    assert d["bars"] == ["1d", "4h"]
    assert len(c["day"]) == d["rows"]
    assert all(len(c[f]) == d["rows"] for f in ex.FEATURES)
    assert None in c["dd_1d"]  # a missing label stays missing; its decision is kept
    years = be.year_of(np.asarray(c["day"], dtype=np.int64) * be.DAY_MS)
    assert np.array_equal(np.asarray(c["period"]), np.where(years <= 2023, 0, 1))


def test_rounded_keeps_five_digits_and_nulls() -> None:
    assert ex.rounded(np.array([1.234567, -0.000123456, math.nan, math.inf])) == [
        1.2346,
        -0.00012346,
        None,
        None,
    ]


def test_payload_refuses_missing_columns() -> None:
    with pytest.raises(ValueError, match="dd_7d"):
        ex.payload(features_frame().drop("dd_7d"))


def test_page_embeds_escaped_data_once() -> None:
    template = ex.PAGE.read_text(encoding="utf-8")
    html = ex.page(ex.payload(features_frame(("A</script>USDT", "BBBUSDT"))), built="now")
    assert ex.PLACEHOLDER not in html
    assert html.count("</script>") == template.count("</script>")
    assert "A<\\/script>USDT" in html
    assert "NaN" not in html.split("const DATA = ", 1)[1].split(";\n</script>", 1)[0]


def test_base_rates() -> None:
    d = ex.payload(features_frame())
    r = ex.base_rates(d, "4h", 7, 0.20)
    c = d["columns"]
    b = d["bars"].index("4h")
    for name, p in (("explore", 0), ("check", 1)):
        dd = [v for v, bb, pp in zip(c["dd_7d"], c["bar"], c["period"], strict=True) if bb == b and pp == p]
        assert r[name] == (len(dd), sum(v <= -0.2 for v in dd))
    assert ex.base_rates(d, "1h", 7, 0.20) == {"explore": (0, 0), "check": (0, 0)}


def test_main_writes_page(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "features.parquet"
    features_frame().write_parquet(src)
    out = tmp_path / "explorer" / "page.html"
    assert ex.main([str(src), "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    blob = html.split("const DATA = ", 1)[1].split(";\n</script>", 1)[0]
    data = json.loads(blob.replace("<\\/", "</"))
    assert data["source"] == str(src)
    assert len(data["sha256"]) == 64
    assert data["built"].endswith("UTC")
    printed = capsys.readouterr().out
    assert "4h 7d fall >= 20%, base rate: explore 2020-2023" in printed
    assert not list(out.parent.glob("*.part"))
