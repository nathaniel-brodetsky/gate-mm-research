"""Bybit daily order book files (quote-saver.bycsi.com, linear contracts, 500 levels).

One zip holds one file with a JSON message per line: a snapshot of 500 levels a side, then deltas about every
100 ms, and mostly a snapshot at the end of the day. `ts` is in milliseconds, `u` counts the messages and goes
up by one with every delta. A size of 0 removes a level. The closing snapshot carries the `u` of the last
delta, so it can be compared with the replayed book.

Prices are kept as whole numbers of ticks and sizes as floats that are only assigned, never added up in
place, so the comparison with a snapshot is exact.
"""

from __future__ import annotations

import io
import itertools
import json
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from math import gcd
from pathlib import Path
from typing import Any

BASE_URL = "https://quote-saver.bycsi.com/orderbook/linear"
USER_AGENT = "gate-mm-research"


def day_url(symbol: str, day: str, base: str = BASE_URL) -> str:
    return f"{base}/{symbol}/{day}_{symbol}_ob500.data.zip"


def download(url: str, dest: Path, tries: int = 3, timeout: float = 300.0, wait: float = 5.0) -> bool:
    """The file at url into dest; False if there is none (404). A broken transfer is tried again."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r, dest.open("wb") as fh:
                want = int(r.headers.get("Content-Length") or -1)
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            if want in (-1, dest.stat().st_size):
                return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            if k == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == tries - 1:
                raise
        time.sleep(wait * (k + 1))
    raise OSError(f"incomplete transfer: {url}")


def messages(path: Path) -> Iterator[dict[str, Any]]:
    with zipfile.ZipFile(path) as z, z.open(z.infolist()[0]) as raw:
        for line in io.TextIOWrapper(raw, "utf-8"):
            if line.strip():
                yield json.loads(line)


def tick_of(levels: Sequence[Sequence[str]]) -> Decimal:
    """The largest step that divides the distances between the prices of a snapshot."""
    ps = sorted({Decimal(p) for p, _ in levels})
    exp = min(int(p.as_tuple().exponent) for p in ps)
    g = 0
    for a, b in itertools.pairwise(ps):
        g = gcd(g, int((b - a).scaleb(-exp)))
    if g == 0:
        raise ValueError("a snapshot with fewer than two prices")
    return Decimal(g).scaleb(exp)


@dataclass
class TickBook:
    """Both sides as lists over the price in ticks. `bid` and `ask` are the best prices, -1 if none.

    An ask at or above `top`, twice the highest price of the first snapshot, is kept apart in `far`: it takes
    part in the comparison with a snapshot and never becomes the best price.
    """

    tick: Decimal
    top: int
    b: list[float] = field(init=False)
    a: list[float] = field(init=False)
    far: dict[int, float] = field(init=False)
    bid: int = -1
    ask: int = -1

    def __post_init__(self) -> None:
        self._t = float(self.tick)
        self.clear()

    def clear(self) -> None:
        self.b, self.a = [0.0] * self.top, [0.0] * self.top
        self.far = {}
        self.bid = self.ask = -1

    def index(self, price: str) -> int:
        i = round(float(price) / self._t)
        if not 0 < i < self.top:
            raise ValueError(f"price {price} outside the range of the day")
        return i

    def apply(self, data: dict[str, Any]) -> None:
        b, a = self.b, self.a
        for p, q in data["b"]:
            i, x = self.index(p), float(q)
            b[i] = x
            if x > 0:
                if i > self.bid:
                    self.bid = i
            elif i == self.bid:
                while i > 0 and b[i] == 0.0:
                    i -= 1
                self.bid = i if i > 0 else -1
        for p, q in data["a"]:
            i, x = round(float(p) / self._t), float(q)
            if i >= self.top:
                if x > 0:
                    self.far[i] = x
                else:
                    self.far.pop(i, None)
                continue
            i = self.index(p)
            a[i] = x
            if x > 0:
                if i < self.ask or self.ask < 0:
                    self.ask = i
            elif i == self.ask:
                n = self.top
                while i < n and a[i] == 0.0:
                    i += 1
                self.ask = i if i < n else -1

    def equals(self, data: dict[str, Any]) -> bool:
        """Whether the book holds exactly the levels of a snapshot."""
        levels = {round(float(p) / self._t): float(q) for p, q in data["a"]}
        if {i: q for i, q in levels.items() if i >= self.top} != self.far:
            return False
        near = [r for r in data["a"] if round(float(r[0]) / self._t) < self.top]
        for side, rows in ((self.b, data["b"]), (self.a, near)):
            want = {self.index(p): float(q) for p, q in rows}
            if len(want) != self.top - side.count(0.0):
                return False
            if any(side[i] != q for i, q in want.items()):
                return False
        return True


def book_of(snapshot: dict[str, Any]) -> TickBook:
    """An empty book for the day that starts with this snapshot, with room for twice its highest price."""
    rows = [*snapshot["b"], *snapshot["a"]]
    tick = tick_of(rows)
    return TickBook(tick, int(max(Decimal(p) for p, _ in rows) / tick) * 2 + 2)
