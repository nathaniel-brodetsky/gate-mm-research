"""Offline tests for the bookDepth availability map against a local listing server."""

from __future__ import annotations

import json
import threading
import urllib.parse
import urllib.request
from collections.abc import Iterator
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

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


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        u = urllib.parse.urlparse(self.path)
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
