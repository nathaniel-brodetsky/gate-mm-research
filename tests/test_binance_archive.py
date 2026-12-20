"""Offline tests for the Binance archive client against a local HTTP server."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from mmlab.data_ingestion import binance_archive as ba

HEADER = ",".join(ba.COLUMNS)


def row(t_ms: int, close: float, volume: float = 1.0) -> str:
    end = t_ms + 3_599_999
    return (
        f"{t_ms},{close},{close + 1},{close - 1},{close},{volume},{end},{close * volume},7,{volume / 2},1.5,0"
    )


def zipped(name: str, lines: list[str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, "\n".join(lines) + "\n")
    return buf.getvalue()


JAN = 1577836800000  # 2020-01-01T00:00Z
FEB = 1580515200000  # 2020-02-01T00:00Z
FILES: dict[str, bytes] = {}


def put(symbol: str, ym: str, lines: list[str], checksum: str | None = None) -> None:
    path = urllib.parse.urlparse(ba.kline_url(symbol, ym, "")).path
    body = zipped(f"{symbol}-1h-{ym}.csv", lines)
    FILES[path] = body
    digest = checksum or hashlib.sha256(body).hexdigest()
    FILES[path + ".CHECKSUM"] = f"{digest}  {symbol}-1h-{ym}.zip\n".encode()


put("AUSDT", "2020-01", [row(JAN, 10.0), row(JAN + ba.HOUR_MS, 11.0), row(JAN + 3 * ba.HOUR_MS, 12.0)])
put(
    "AUSDT", "2020-02", [HEADER, row(FEB * 1000, 13.0), row((FEB + ba.HOUR_MS) * 1000, 14.0, 0.0)]
)  # header, us
put("DUSDT", "2020-01", [row(JAN, 5.0)])
put("EUSDT", "2020-01", [row(JAN, 1.0)], checksum="0" * 64)
put("BUSDT", "2020-03", [row(JAN, 1.0)])  # listed after 2020-01
put("币安USDT", "2020-01", [row(JAN, 2.0)])  # a non-ASCII symbol (the real listing has some)

FIVE = ba.STEP_MS["5m"]


def put5(symbol: str, ym: str, lines: list[str]) -> None:
    path = urllib.parse.urlparse(ba.kline_url(symbol, ym, "", "5m")).path
    body = zipped(f"{symbol}-5m-{ym}.csv", lines)
    FILES[path] = body
    FILES[path + ".CHECKSUM"] = f"{hashlib.sha256(body).hexdigest()}  {symbol}-5m-{ym}.zip\n".encode()


put5("AUSDT", "2020-01", [row(JAN, 10.0), row(JAN + FIVE, 10.5), row(JAN + 3 * FIVE, 11.0, 0.0)])

PAGES = {
    "": (["AUSDT", "BUSDT", "CBUSD", "币安USDT"], "data/futures/um/monthly/klines/币安USDT/"),
    "data/futures/um/monthly/klines/币安USDT/": (["DUSDT", "EUSDT"], ""),
}


def listing_xml(symbols: list[str], next_marker: str) -> bytes:
    prefixes = "".join(f"<CommonPrefixes><Prefix>{ba.PREFIX}{s}/</Prefix></CommonPrefixes>" for s in symbols)
    trunc = "true" if next_marker else "false"
    nm = f"<NextMarker>{next_marker}</NextMarker>" if next_marker else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<Name>data.binance.vision</Name><Prefix>{ba.PREFIX}</Prefix>{nm}<MaxKeys>1000</MaxKeys>"
        f"<Delimiter>/</Delimiter><IsTruncated>{trunc}</IsTruncated>{prefixes}</ListBucketResult>"
    ).encode()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _body(self) -> bytes | None:
        u = urllib.parse.urlparse(self.path)
        if u.path == "/list":
            q = urllib.parse.parse_qs(u.query, keep_blank_values=True)
            assert q["prefix"] == [ba.PREFIX]
            assert q["delimiter"] == ["/"]
            symbols, nxt = PAGES[q["marker"][0]]
            return listing_xml(symbols, nxt)
        if u.path.startswith("/fail/"):
            return b"FAIL"
        return FILES.get(u.path)

    def do_HEAD(self) -> None:
        body = self._body()
        self.send_response(500 if body == b"FAIL" else 200 if body is not None else 404)
        self.end_headers()

    def do_GET(self) -> None:
        body = self._body()
        if body is None or body == b"FAIL":
            self.send_response(404 if body is None else 500)
            self.end_headers()
            return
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


def test_months_and_url() -> None:
    assert ba.months("2019-11", "2020-02") == ["2019-11", "2019-12", "2020-01", "2020-02"]
    assert ba.months("2020-03", "2020-02") == []
    with pytest.raises(ValueError, match="bad month"):
        ba.months("2020-13", "2021-01")
    assert ba.kline_url("BTCUSDT", "2020-01") == (
        "https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2020-01.zip"
    )
    url = ba.kline_url("币安USDT", "2020-01")
    assert url.isascii()
    assert "/%E5%B8%81%E5%AE%89USDT/1h/%E5%B8%81%E5%AE%89USDT-1h-2020-01.zip" in url


def test_listing_follows_the_marker_and_universe_keeps_2020_symbols(server: str) -> None:
    pages = list(ba.listing_pages(OPENER, f"{server}/list", sleep=0))
    assert pages == [["AUSDT", "BUSDT", "CBUSD", "币安USDT"], ["DUSDT", "EUSDT"]]
    u = ba.universe(OPENER, f"{server}/list", server, sleep=0)
    assert u["symbols"] == ["AUSDT", "DUSDT", "EUSDT", "币安USDT"]  # BUSDT came later; CBUSD is not USDT
    assert (u["listed"], u["usdt_listed"]) == (6, 5)
    assert u["id"] == "B-001"


def test_universe_refuses_unchecked_symbols(server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(PAGES, "", (["AUSDT"], ""))
    with pytest.raises(RuntimeError, match="could not be checked"):
        ba.universe(OPENER, f"{server}/list", f"{server}/fail", sleep=0)


def test_checksum_parsing() -> None:
    assert ba._checksum(b"AB" * 32 + b"  x.zip\n") == "ab" * 32
    with pytest.raises(ValueError, match="bad checksum"):
        ba._checksum(b"nothex  x.zip")


def test_parse_klines_with_and_without_header() -> None:
    df = ba.parse_klines(FILES[urllib.parse.urlparse(ba.kline_url("AUSDT", "2020-02", "")).path])
    assert df["open_time"].to_list() == [FEB, FEB + ba.HOUR_MS]  # header skipped, microseconds -> ms
    assert df.columns == list(ba.KEEP)
    assert df["close"].to_list() == [13.0, 14.0]
    assert df["high"].to_list() == [14.0, 15.0]
    assert df["low"].to_list() == [12.0, 13.0]
    assert df["quote_volume"].to_list() == [13.0, 0.0]
    assert df["count"].dtype == pl.Int64
    assert df["taker_buy_volume"].to_list() == [0.5, 0.0]
    with pytest.raises(ValueError, match="12 fields"):
        ba.parse_klines(zipped("x.csv", [f"{JAN},1,2,3"]))
    with pytest.raises(ValueError, match="one CSV"):
        ba.parse_klines(zipped("x.txt", ["a"]))
    assert ba.parse_klines(zipped("x.csv", [HEADER])).height == 0


def test_download_verifies_resumes_and_records_missing(server: str, tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    res = ba.download(["AUSDT", "DUSDT"], raw, "2020-01", "2020-03", OPENER, server, sleep=0)
    assert (res["downloaded"], res["kept"], res["missing"]) == (3, 0, 3)
    assert res["missing_months"] == {"AUSDT": ["2020-03"], "DUSDT": ["2020-02", "2020-03"]}
    f = raw / "AUSDT" / "AUSDT-1h-2020-01.zip"
    assert f.read_bytes() == FILES[urllib.parse.urlparse(ba.kline_url("AUSDT", "2020-01", "")).path]
    again = ba.download(["AUSDT", "DUSDT"], raw, "2020-01", "2020-03", OPENER, server, sleep=0)
    assert (again["downloaded"], again["kept"]) == (0, 3)
    f.write_bytes(b"corrupt")  # a damaged file is fetched again
    third = ba.download(["AUSDT"], raw, "2020-01", "2020-01", OPENER, server, sleep=0)
    assert (third["downloaded"], third["kept"]) == (1, 0)
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        ba.download(["EUSDT"], raw, "2020-01", "2020-01", OPENER, server, sleep=0)
    assert not (raw / "EUSDT" / "EUSDT-1h-2020-01.zip").exists()
    odd = ba.download(["币安USDT"], raw, "2020-01", "2020-01", OPENER, server, sleep=0)
    assert odd["downloaded"] == 1
    assert ba.parse_klines((raw / "币安USDT" / "币安USDT-1h-2020-01.zip").read_bytes())[
        "close"
    ].to_list() == [2.0]
    with pytest.raises(RuntimeError, match="HTTP 500"):  # a server error is not a missing month
        ba.download(["AUSDT"], tmp_path / "r3", "2020-01", "2020-01", OPENER, f"{server}/fail", sleep=0)


def test_summary_counts_off_grid_and_missing_hours() -> None:
    t = [0, ba.HOUR_MS, ba.HOUR_MS + 1_800_000, 2 * ba.HOUR_MS + 1_800_000, 6 * ba.HOUR_MS]
    df = pl.DataFrame({"open_time": t, "volume": [1.0, 1.0, 1.0, 0.0, 1.0]})
    s = ba.summarize(df, "X")
    assert s["gaps"] == 2  # a half-hour step and a 3.5-hour step
    assert s["missing_hours"] == 2  # floor(3.5) - 1; the half-hour step adds none
    assert s["off_grid"] == 2
    assert s["zero_volume_hours"] == 1
    assert s["last"] == "1970-01-01T06:00"


def write_hypothesis(d: Path, status: str) -> None:
    template = (Path(__file__).parent.parent / "hypotheses" / "TEMPLATE.md").read_text()
    text = (
        template.replace("# H-NNN: <title>", "# H-009: a test")
        .replace(
            "- **Status:** draft | registered | running | rejected | accepted", f"- **Status:** {status}"
        )
        .replace("- **Registered:** YYYY-MM-DD (commit: <sha>)", "- **Registered:** 2026-12-02")
    )
    (d / "H-009-a-test.md").write_text(text)


def test_holdout_needs_a_registered_hypothesis(server: str, tmp_path: Path) -> None:
    hyp = tmp_path / "hyp"
    hyp.mkdir()
    with pytest.raises(PermissionError, match="holdout"):
        ba.download(
            ["AUSDT"], tmp_path / "raw", "2025-12", "2026-01", OPENER, server, sleep=0, hypotheses_dir=hyp
        )
    assert ba.holdout_allowed("H-009", hyp) is not None
    write_hypothesis(hyp, "draft")
    assert "draft" in str(ba.holdout_allowed("H-009", hyp))
    write_hypothesis(hyp, "registered")
    assert ba.holdout_allowed("H-009", hyp) is None
    res = ba.download(["AUSDT"], tmp_path / "raw", "2025-12", "2026-01", OPENER, server, 0, "H-009", hyp)
    assert res["missing"] == 2
    assert (
        ba.download(["AUSDT"], tmp_path / "r2", "2025-11", "2025-12", OPENER, server, sleep=0)["missing"] == 2
    )


def test_build_and_summary(server: str, tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    ba.download(["AUSDT", "DUSDT"], raw, "2020-01", "2020-02", OPENER, server, sleep=0)
    (raw / "AUSDT" / "AUSDT-1h-2020-01.zip").with_name("AUSDT-1h-2019-12.zip").write_bytes(
        zipped("AUSDT-1h-2019-12.csv", [row(JAN, 99.0)])  # an overlapping file: one row per hour is kept
    )
    rows = ba.build(["AUSDT", "DUSDT"], raw, tmp_path / "out")
    df = pl.read_parquet(tmp_path / "out" / "AUSDT.parquet")
    assert df["open_time"].to_list() == [JAN, JAN + ba.HOUR_MS, JAN + 3 * ba.HOUR_MS, FEB, FEB + ba.HOUR_MS]
    assert df["close"][0] == 10.0  # files are read in name order; the later one wins
    a = rows[0]
    assert a["symbol"] == "AUSDT"
    assert a["rows"] == 5
    assert a["first"] == "2020-01-01T00:00"
    assert a["last"] == "2020-02-01T01:00"
    assert a["gaps"] == 2
    gap = (FEB - (JAN + 3 * ba.HOUR_MS)) // ba.HOUR_MS - 1
    assert a["missing_hours"] == 1 + gap
    assert a["off_grid"] == 0
    assert a["zero_volume_hours"] == 1
    assert rows[1]["rows"] == 1
    empty = ba.summarize(ba.build_symbol(tmp_path / "none", "X"), "X")
    assert (empty["rows"], empty["first"], empty["gaps"]) == (0, "", 0)
    assert np.all(df["open_time"].to_numpy() % ba.HOUR_MS == 0)


def test_main(server: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    u = tmp_path / "u.json"
    assert (
        ba.main(["universe", "--out", str(u), "--base", server, "--list-url", f"{server}/list"], OPENER) == 0
    )
    assert json.loads(u.read_text())["symbols"] == ["AUSDT", "DUSDT", "EUSDT", "币安USDT"]
    assert "4 of 5 USDT symbols (6 listed)" in capsys.readouterr().out
    u.write_text(json.dumps({"symbols": ["AUSDT", "DUSDT"]}))
    raw = tmp_path / "raw"
    args = ["download", str(u), str(raw), "--end", "2020-02", "--base", server, "--sleep", "0"]
    assert ba.main(args, OPENER) == 0
    out = capsys.readouterr().out
    assert "3 downloaded, 0 kept, 1 missing" in out
    assert "DUSDT: missing 2020-02..2020-02 (1 months)" in out
    shut = ["download", str(u), str(raw), "--start", "2025-12", "--end", "2026-01", "--base", server]
    assert ba.main(shut, OPENER) == 2
    assert "refused" in capsys.readouterr().err
    summary = tmp_path / "s" / "summary.csv"
    assert ba.main(["build", str(u), str(raw), str(tmp_path / "out"), "--summary", str(summary)]) == 0
    lines = summary.read_text().splitlines()
    assert lines[0] == "symbol,rows,first,last,gaps,missing_hours,off_grid,zero_volume_hours"
    assert lines[2].startswith("DUSDT,1,2020-01-01T00:00")


def test_five_minute_klines(server: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert ba.kline_url("AUSDT", "2020-01", "", "5m").endswith("/AUSDT/5m/AUSDT-5m-2020-01.zip")
    with pytest.raises(ValueError, match="interval"):
        ba.kline_url("AUSDT", "2020-01", "", "10m")
    raw = tmp_path / "raw"
    res = ba.download(["AUSDT"], raw, "2020-01", "2020-02", OPENER, server, sleep=0, interval="5m")
    assert (res["interval"], res["downloaded"], res["missing"]) == ("5m", 1, 1)
    assert (raw / "AUSDT" / "AUSDT-5m-2020-01.zip").is_file()
    ba.download(["AUSDT"], raw, "2020-01", "2020-01", OPENER, server, sleep=0)  # an hourly file beside it
    rows = ba.build(["AUSDT"], raw, tmp_path / "out", "5m")
    df = pl.read_parquet(tmp_path / "out" / "AUSDT.parquet")
    assert df["open_time"].to_list() == [JAN, JAN + FIVE, JAN + 3 * FIVE]  # the hourly file is not mixed in
    r = rows[0]
    assert (r["gaps"], r["missing_bars"], r["off_grid"], r["zero_volume_bars"]) == (1, 1, 0, 1)
    assert "missing_hours" not in r
    with pytest.raises(PermissionError, match="holdout"):
        ba.download(
            ["AUSDT"],
            raw,
            "2025-12",
            "2026-01",
            OPENER,
            server,
            sleep=0,
            hypotheses_dir=tmp_path,
            interval="5m",
        )
    u = tmp_path / "u.json"
    u.write_text(json.dumps({"symbols": ["AUSDT"]}))
    args = ["download", str(u), str(tmp_path / "r2"), "--end", "2020-01", "--base", server, "--sleep", "0"]
    assert ba.main([*args, "--interval", "5m"], OPENER) == 0
    assert "5m 2020-01..2020-01: 1 downloaded, 0 kept, 0 missing" in capsys.readouterr().out
    summary = tmp_path / "s5.csv"
    build = ["build", str(u), str(tmp_path / "r2"), str(tmp_path / "o2"), "--summary", str(summary)]
    assert ba.main([*build, "--interval", "5m"]) == 0
    assert (
        summary.read_text().splitlines()[0]
        == "symbol,rows,first,last,gaps,missing_bars,off_grid,zero_volume_bars"
    )
    assert "missing bars 1" in capsys.readouterr().out


def test_spot_market(server: str, tmp_path: Path) -> None:
    assert (
        ba.kline_url("AUSDT", "2018-06", "", "5m", "spot")
        == "/data/spot/monthly/klines/AUSDT/5m/AUSDT-5m-2018-06.zip"
    )
    assert ba.kline_url("AUSDT", "2020-01", "", "5m") == ba.kline_url("AUSDT", "2020-01", "", "5m", "um")
    with pytest.raises(ValueError, match="market"):
        ba.kline_url("AUSDT", "2018-06", "", "5m", "coin")
    path = ba.kline_url("AUSDT", "2018-06", "", "5m", "spot")
    body = zipped("AUSDT-5m-2018-06.csv", [row(JAN, 3.0), row(JAN + FIVE, 3.5)])
    FILES[path] = body
    FILES[path + ".CHECKSUM"] = f"{hashlib.sha256(body).hexdigest()}  AUSDT-5m-2018-06.zip\n".encode()
    raw = tmp_path / "spot"
    res = ba.download(
        ["AUSDT"], raw, "2018-06", "2018-07", OPENER, server, sleep=0, interval="5m", market="spot"
    )
    assert (res["downloaded"], res["missing"]) == (1, 1)
    assert (raw / "AUSDT" / "AUSDT-5m-2018-06.zip").read_bytes() == body
    futures = ba.download(
        ["AUSDT"], tmp_path / "um", "2018-06", "2018-06", OPENER, server, sleep=0, interval="5m"
    )
    assert futures["missing"] == 1  # the same month is not in the futures folder
    uni = tmp_path / "u.json"
    uni.write_text(json.dumps({"symbols": ["AUSDT"]}))
    args = ["download", str(uni), str(raw), "--market", "spot", "--interval", "5m", "--start", "2018-06"]
    assert ba.main([*args, "--end", "2018-06", "--base", server, "--sleep", "0"], OPENER) == 0
