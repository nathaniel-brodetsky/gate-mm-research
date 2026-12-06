"""Offline tests for the bookDepth availability map against a local listing server."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterator
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from mmlab.data_ingestion import binance_bookdepth as bd


def key(symbol: str, day: str, suffix: str = "") -> str:
    return f"{bd.PREFIX}{symbol}/{symbol}-bookDepth-{day}.zip{suffix}"


DAYS_A = ["2023-01-01", "2023-01-02", "2023-01-04", "2025-12-31", "2026-01-01"]
OBJECTS = {
    "AUSDT": [key("AUSDT", d) for d in DAYS_A] + [key("AUSDT", d, ".CHECKSUM") for d in DAYS_A],
    "BUSDT": [],
}


def listing(symbol: str, marker: str) -> bytes:
    objs = sorted(OBJECTS[symbol])
    after = [k for k in objs if k > marker]
    page, rest = after[:4], after[4:]  # four keys a page, to exercise the marker
    contents = "".join(f"<Contents><Key>{k}</Key><Size>1</Size></Contents>" for k in page)
    trunc = "true" if rest else "false"
    return (
        '<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<Name>data.binance.vision</Name><Prefix>{bd.PREFIX}{symbol}/</Prefix><Marker>{marker}</Marker>"
        f"<MaxKeys>4</MaxKeys><IsTruncated>{trunc}</IsTruncated>{contents}</ListBucketResult>"
    ).encode()


def snapshot(ts: str, price: float, bid_in: float = 10.0, bid_out: float = 30.0) -> list[str]:
    """Rows of one snapshot: bands -1, -0.2, 0.2 and 1 percent, cumulative outward."""
    return [
        f"{ts},-1.00,{bid_out},{bid_out * price * 0.995}",
        f"{ts},-0.20,{bid_in},{bid_in * price * 0.999}",
        f"{ts},0.20,12,{12 * price * 1.001}",
        f"{ts},1.00,40,{40 * price * 1.005}",
    ]


def zipped(name: str, lines: list[str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, "\n".join(lines) + "\n")
    return buf.getvalue()


DAY1 = ["timestamp,percentage,depth,notional"]
DAY1 += snapshot("2023-01-01 00:00:08", 100.0) + snapshot("2023-01-01 00:00:38", 100.0)  # two in minute 0
DAY1 += snapshot("2023-01-01 00:01:08", 120.0)  # the price is 20% off the close
DAY1 += snapshot("2023-01-01 00:02:08", 100.0, bid_in=10.0, bid_out=5.0)  # shrinks outward
MS2 = 1672617600000  # 2023-01-02T00:00Z, as integers and without a header
DAY2 = [",".join([str(MS2 + 8000), *r.split(",")[1:]]) for r in snapshot("x", 100.0)]
FILES: dict[str, bytes] = {}
for _day, _lines in (("2023-01-01", DAY1), ("2023-01-02", DAY2)):
    _path = urllib.parse.urlparse(bd.day_url("AUSDT", _day, "")).path
    FILES[_path] = zipped(f"AUSDT-bookDepth-{_day}.csv", _lines)
    FILES[_path + ".CHECKSUM"] = f"{hashlib.sha256(FILES[_path]).hexdigest()}  x.zip\n".encode()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        u = urllib.parse.urlparse(self.path)
        if u.path in FILES:
            body = FILES[u.path]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if u.path.startswith("/data/"):
            self.send_response(404)
            self.end_headers()
            return
        q = urllib.parse.parse_qs(u.query, keep_blank_values=True)
        symbol = q["prefix"][0][len(bd.PREFIX) :].strip("/")
        if u.path != "/list" or symbol not in OBJECTS:
            self.send_response(500)
            self.end_headers()
            return
        body = listing(symbol, q["marker"][0])
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def server() -> Iterator[str]:
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def test_keys_follow_pages_and_days_parse(server: str) -> None:
    ks = bd.keys(OPENER, "AUSDT", f"{server}/list", sleep=0)
    assert sorted(ks) == sorted(OBJECTS["AUSDT"])
    assert bd.days("AUSDT", ks) == DAYS_A
    assert bd.days("AUSDT", [key("BUSDT", "2023-01-01"), "junk"]) == []
    with pytest.raises(RuntimeError, match="HTTP 500"):
        bd.keys(OPENER, "ZUSDT", f"{server}/list", sleep=0)


def test_summary_counts_dev_and_later_days() -> None:
    s = bd.summary("AUSDT", DAYS_A)
    assert (s["first"], s["last_dev"], s["dev_days"], s["later_days"]) == ("2023-01-01", "2025-12-31", 4, 1)
    span = (date(2025, 12, 31) - date(2023, 1, 1)).days + 1
    assert s["dev_missing"] == span - 4
    assert s["dev_missing_first"].startswith("2023-01-03;2023-01-05")
    empty = bd.summary("BUSDT", [])
    assert (empty["first"], empty["dev_days"], empty["dev_missing"]) == ("", 0, 0)


def test_main(server: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    u = tmp_path / "u.json"
    u.write_text(json.dumps({"symbols": ["AUSDT", "BUSDT"]}))
    out = tmp_path / "r" / "days.csv"
    args = ["availability", str(u), "--out", str(out), "--list-url", f"{server}/list", "--sleep", "0"]
    assert bd.main(args, OPENER) == 0
    lines = out.read_text().splitlines()
    assert lines[0] == "symbol,first,last_dev,dev_days,dev_missing,dev_missing_first,later_days"
    assert lines[1].startswith("AUSDT,2023-01-01,2025-12-31,4,")
    assert lines[2].startswith("BUSDT,,,0,0,")
    assert "after 2025: 1" in capsys.readouterr().out


def test_band_names_and_sides() -> None:
    assert [bd.band_name(x) for x in (-1.0, -0.2, 0.2, 5.0)] == ["m1", "m0_2", "p0_2", "p5"]
    cols = ["minute", "d_m5", "d_m0_2", "d_m1", "d_p1", "d_p0_2", "n_m1"]
    assert bd._side_bands(cols, "m") == ["m0_2", "m1", "m5"]
    assert bd._side_bands(cols, "p") == ["p0_2", "p1"]


def test_download_parse_build_and_check(
    server: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = tmp_path / "raw"
    res = bd.download(["AUSDT"], raw, "2023-01-01", "2023-01-03", OPENER, server, sleep=0)
    assert (res["downloaded"], res["kept"], res["missing"]) == (2, 0, 1)
    assert res["missing_days"] == {"AUSDT": ["2023-01-03"]}
    again = bd.download(["AUSDT"], raw, "2023-01-01", "2023-01-02", OPENER, server, sleep=0)
    assert (again["downloaded"], again["kept"]) == (0, 2)
    with pytest.raises(PermissionError, match="holdout"):
        bd.download(
            ["AUSDT"], raw, "2025-12-31", "2026-01-01", OPENER, server, sleep=0, hypotheses_dir=tmp_path
        )
    d1 = bd.parse_day((raw / "AUSDT" / "AUSDT-bookDepth-2023-01-01.zip").read_bytes())
    assert d1["t_ms"][0] == 1672531208000
    d2 = bd.parse_day((raw / "AUSDT" / "AUSDT-bookDepth-2023-01-02.zip").read_bytes())
    assert d2["t_ms"].to_list() == [MS2 + 8000] * 4
    m = bd.minutes(d1)
    assert m["minute"].to_list() == [1672531200000, 1672531260000, 1672531320000]
    assert m["t_ms"][0] == 1672531238000  # the later of the two snapshots of minute 0
    assert {"d_m1", "d_m0_2", "d_p0_2", "d_p1", "n_m1", "n_p1"} <= set(m.columns)
    out = tmp_path / "books"
    rows = bd.build(["AUSDT"], raw, out)
    assert rows == [{"symbol": "AUSDT", "minutes": 4, "bands": 4}]
    fives = tmp_path / "fives"
    fives.mkdir()
    t5 = 1672531200000 - 300_000 + 300_000 * np.arange(400, dtype=np.int64)
    pl.DataFrame({"open_time": t5, "close": np.full(400, 100.0)}).write_parquet(fives / "AUSDT.parquet")
    q = bd.check(out, fives)
    day1 = q.filter(pl.col("day") == "2023-01-01").row(0, named=True)
    assert day1["minutes"] == 3
    assert day1["full_share"] == 1.0
    assert day1["shrink_share"] == pytest.approx(1 / 3)
    assert day1["miss_share"] == pytest.approx(1 / 3)
    assert day1["bad"] is True  # 3 of 1,440 minutes, and a third of them off
    args = [
        "check",
        str(out),
        str(fives),
        "--out",
        str(tmp_path / "q.csv"),
        "--bad-days",
        str(tmp_path / "b.csv"),
    ]
    assert bd.main(args) == 0
    assert "AUSDT" in capsys.readouterr().out
    assert pl.read_csv(tmp_path / "b.csv").height == 2


def test_main_download_and_build(server: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    u = tmp_path / "u.json"
    u.write_text(json.dumps({"symbols": ["AUSDT", "EOSUSDT"]}))
    raw = tmp_path / "raw"
    args = [
        "download",
        str(u),
        str(raw),
        "--start",
        "2023-01-01",
        "--end",
        "2023-01-02",
        "--exclude",
        "EOSUSDT",
    ]
    assert bd.main([*args, "--base", server, "--sleep", "0"], OPENER) == 0
    assert "2 downloaded, 0 kept, 0 missing" in capsys.readouterr().out
    assert not (raw / "EOSUSDT").exists()
    shut = ["download", str(u), str(raw), "--start", "2025-12-31", "--end", "2026-01-01", "--base", server]
    assert bd.main(shut, OPENER) == 2
    assert bd.main(["build", str(u), str(raw), str(tmp_path / "out"), "--exclude", "EOSUSDT"]) == 0
    assert "AUSDT        minutes 4  bands 4" in capsys.readouterr().out


def test_range_rule_keeps_fast_falls_and_drops_stale_books() -> None:
    t0 = 1672531200000
    book = pl.DataFrame(
        {
            "minute": [t0, t0 + 60_000],
            "t_ms": [t0 + 10_000, t0 + 70_000],
            "d_m1": [10.0, 10.0],
            "n_m1": [10.0 * 80.0, 10.0 * 120.0],  # 80: inside a crashing bar; 120: an old, stuck price
            "d_p1": [10.0, 10.0],
            "n_p1": [10.0 * 80.5, 10.0 * 120.5],
        }
    )
    bars = pl.DataFrame(  # a calm bar at 100, then a crashing one from 100 down to 70
        {"open_time": [t0 - 300_000, t0], "low": [99.0, 70.0], "high": [101.0, 100.0], "close": [100.0, 72.0]}
    )
    close_rule = bd.check_symbol(book, bars, "close").row(0, named=True)
    range_rule = bd.check_symbol(book, bars, "range").row(0, named=True)
    assert close_rule["miss_share"] == 1.0  # both are more than 2% from the last close, 100
    assert range_rule["miss_share"] == 0.5  # only the stuck price lies outside 70-100
    with pytest.raises(ValueError, match="price rule"):
        bd.check_symbol(book, bars, "mid")
