"""Offline tests for the spot coverage listing against a local HTTP server."""

from __future__ import annotations

import csv
import json
import threading
import urllib.parse
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from mmlab.data_ingestion import binance_spot_coverage as sc

P = sc.SPOT_PREFIX
HEAD = (
    '<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
)
FOLDERS = {"": (["AUSDT", "ABTC", "BUSDT"], f"{P}BUSDT/"), f"{P}BUSDT/": (["CUSDT", "币安USDT"], "")}


def zips(symbol: str, months: list[str], interval: str = "5m") -> list[str]:
    q = f"{P}{symbol}/{interval}/{symbol}-{interval}-"
    return [k for ym in months for k in (f"{q}{ym}.zip", f"{q}{ym}.zip.CHECKSUM")]


FILES = {
    "AUSDT": zips("AUSDT", ["2017-08", "2017-09", "2017-10", "2020-01"]),
    "BUSDT": zips("BUSDT", ["2018-01", "2018-03"]),  # a month missing in between
    "CUSDT": zips("CUSDT", ["2020-05"]),  # listed after the period
    "币安USDT": zips("币安USDT", ["2019-12"]),
}


def xml(body: str, truncated: bool, marker: str = "") -> bytes:
    nm = f"<NextMarker>{marker}</NextMarker>" if marker else ""
    return f"{HEAD}{nm}<IsTruncated>{str(truncated).lower()}</IsTruncated>{body}</ListBucketResult>".encode()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query, keep_blank_values=True)
        prefix, marker = q["prefix"][0], q["marker"][0]
        if u.path != "/list":
            self.send_response(500)
            self.end_headers()
            return
        if "delimiter" in q:
            names, nxt = FOLDERS[marker]
            body = xml(
                "".join(f"<CommonPrefixes><Prefix>{P}{s}/</Prefix></CommonPrefixes>" for s in names),
                bool(nxt),
                nxt,
            )
        else:
            symbol = urllib.parse.unquote(prefix[len(P) :].split("/")[0])
            all_keys = [k for k in FILES.get(symbol, []) if k.startswith(urllib.parse.unquote(prefix))]
            start = all_keys.index(marker) + 1 if marker else 0
            page = all_keys[start : start + 3]  # small pages, no NextMarker: the last key is the marker
            body = xml(
                "".join(f"<Contents><Key>{k}</Key></Contents>" for k in page), start + 3 < len(all_keys)
            )
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def server() -> Iterator[str]:
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def test_symbols_and_keys_follow_the_markers(server: str) -> None:
    assert sc.symbols(OPENER, f"{server}/list", sleep=0) == ["ABTC", "AUSDT", "BUSDT", "CUSDT", "币安USDT"]
    got = sc.keys(OPENER, f"{server}/list", f"{P}AUSDT/5m/", sleep=0)
    assert got == FILES["AUSDT"]
    with pytest.raises(RuntimeError, match="HTTP 500"):
        sc.symbols(OPENER, f"{server}/other", sleep=0)


def test_months_of() -> None:
    k = (
        zips("AUSDT", ["2017-08", "2019-12", "2020-01"])
        + zips("AUSDT", ["2017-09"], "1h")
        + zips("XAUSDT", ["2017-10"])
    )
    assert sc.months_of(k, "AUSDT", "5m", "2019-12") == ["2017-08", "2019-12"]
    assert sc.months_of(k, "AUSDT", "5m", "2017-12") == ["2017-08"]
    assert sc.months_of(k, "AUSDT", "1h", "2019-12") == ["2017-09"]
    assert sc.months_of([], "AUSDT", "5m", "2019-12") == []


def test_coverage_and_main(server: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = sc.coverage(OPENER, f"{server}/list", sleep=0)
    assert rows == [
        {"symbol": "AUSDT", "first": "2017-08", "last": "2017-10", "months": 3, "complete": 1},
        {"symbol": "BUSDT", "first": "2018-01", "last": "2018-03", "months": 2, "complete": 0},
        {"symbol": "币安USDT", "first": "2019-12", "last": "2019-12", "months": 1, "complete": 1},
    ]
    with pytest.raises(ValueError, match="bad month"):
        sc.coverage(OPENER, f"{server}/list", until="2019-13", sleep=0)
    out = tmp_path / "c.csv"
    assert sc.main(["--list-url", f"{server}/list", "--sleep", "0", "--out", str(out)], OPENER) == 0
    assert out.read_text().splitlines()[:3] == [
        "symbol,first,last,months,complete",
        "AUSDT,2017-08,2017-10,3,1",
        "BUSDT,2018-01,2018-03,2,0",
    ]
    printed = capsys.readouterr().out
    assert "3 USDT symbols" in printed
    assert "from 2018-01: BUSDT*" in printed
    assert "every month from 2018-01 to 2019-12: 0 symbols" in printed
    with pytest.raises(SystemExit, match="no USDT symbol"):
        sc.main(
            ["--list-url", f"{server}/list", "--sleep", "0", "--until", "2017-07", "--out", str(out)], OPENER
        )


def test_universe_rule_and_file() -> None:
    rows = [
        {"symbol": "AUSDT", "first": "2018-01", "last": "2019-12", "months": 24, "complete": 1},
        {"symbol": "BUSDT", "first": "2018-06", "last": "2019-12", "months": 18, "complete": 0},
        {"symbol": "CUSDT", "first": "2018-07", "last": "2019-12", "months": 18, "complete": 1},
        {"symbol": "DUSDT", "first": "2018-06", "last": "2019-11", "months": 18, "complete": 1},
        {"symbol": "TUSDUSDT", "first": "2018-05", "last": "2019-12", "months": 20, "complete": 1},
        {"symbol": "EUSDT", "first": "2018-06", "last": "2019-12", "months": 19, "complete": "1"},
    ]
    assert sc.universe(rows, "2018-06", "2019-12") == ["AUSDT", "EUSDT"]
    with pytest.raises(ValueError, match="bad month"):
        sc.universe(rows, "2018-6", "2019-12")
    root = Path(__file__).resolve().parents[1]
    with (root / "results" / "binance" / "spot_5m_coverage.csv").open() as f:
        table = list(csv.DictReader(f))
    saved = json.loads((root / "configs" / "universe_S001.json").read_text())
    assert saved["symbols"] == sc.universe(table, saved["start"], saved["end"])
    assert len(saved["symbols"]) == 15
    assert "TUSDUSDT" not in saved["symbols"]
