from __future__ import annotations

import json
import zipfile
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.data_ingestion import bybit_book_file as bb
from mmlab.mftda import vortex_calib5 as v5
from mmlab.mftda import vortex_fixed as vf
from mmlab.mftda import vortex_turn as vt
from mmlab.mftda import vortex_venue as vv
from mmlab.mftda import vortex_wide as vw
from test_vortex_calib5 import grid_counts

DAY = "2023-01-20"
T0 = int(datetime(2023, 1, 20, tzinfo=UTC).timestamp()) * 1000


def px(i: int) -> str:
    return f"{i / 100:.2f}"


def stream(n: int = 3000, seed: int = 0, step_ms: int = 28_700) -> list[dict[str, Any]]:
    """A day of one contract with a tick of 0.01: random sizes, best levels that empty and come back."""
    rng = np.random.default_rng(seed)
    b = {i: float(rng.integers(1, 90)) for i in range(970, 1000)}
    a = {i: float(rng.integers(1, 90)) for i in range(1000, 1030)}

    def rows(s: dict[int, float], down: bool) -> list[list[str]]:
        return [[px(i), f"{s[i]:g}"] for i in sorted(s, reverse=down)]

    out: list[dict[str, Any]] = []

    def add(kind: str, i: int, u: int, bids: list[list[str]], asks: list[list[str]]) -> None:
        out.append({"type": kind, "ts": T0 + i * step_ms, "data": {"b": bids, "a": asks, "u": u}})

    add("snapshot", 0, 7, rows(b, True), rows(a, False))
    for i in range(1, n):
        db: dict[int, float] = {}
        da: dict[int, float] = {}
        for _ in range(int(rng.integers(0, 4))):
            s, d = (b, db) if rng.random() < 0.5 else (a, da)
            keys = sorted(s, reverse=s is b)
            k = keys[int(rng.integers(0, 8))]
            if rng.random() < 0.2 and len(keys) > 12:
                del s[k]
                d[k] = 0.0
            else:
                s[k] = d[k] = float(rng.integers(1, 90))
        if rng.random() < 0.3:  # an order inside the spread or a level refilled
            k = max(b) + 1
            if k < min(a):
                b[k] = db[k] = 5.0
        add(
            "delta",
            i,
            7 + i,
            [[px(k), f"{q:g}"] for k, q in db.items()],
            [[px(k), f"{q:g}"] for k, q in da.items()],
        )
    add("snapshot", n, 7 + n - 1, rows(b, True), rows(a, False))
    return out


def write_day(path: Path, ms: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("day.data", "\n".join(json.dumps(m) for m in ms) + "\n")
    return path


def test_tick_and_book() -> None:
    assert bb.tick_of([["0.6338", "1"], ["0.6337", "1"], ["0.6330", "1"]]) == Decimal("0.0001")
    assert bb.tick_of([["100.5", "1"], ["101", "1"], ["102.5", "1"]]) == Decimal("0.5")
    snap = {"b": [["1.00", "5"], ["0.98", "2"]], "a": [["1.01", "4"], ["1.05", "1"]]}
    k = bb.book_of(snap)
    k.apply(snap)
    assert (k.bid, k.ask) == (100, 101)
    assert k.equals(snap)
    k.apply({"b": [["1.00", "0"]], "a": [["1.01", "0"], ["1.03", "7"]]})
    assert (k.bid, k.ask) == (98, 103)
    assert not k.equals(snap)
    k.apply({"b": [["0.98", "0"]], "a": []})
    assert k.bid == -1
    with pytest.raises(ValueError, match="outside"):
        k.apply({"b": [["9.00", "1"]], "a": []})


def slow(ms: list[dict[str, Any]]) -> tuple[list[tuple[int, int]], list[float], list[float]]:
    """The same reading with plain dictionaries."""
    b: dict[int, float] = {}
    a: dict[int, float] = {}
    best, near, far = [], [], []
    for m in ms:
        for s, k in ((b, "b"), (a, "a")):
            for p, q in m["data"][k]:
                s[round(float(p) * 100)] = float(q)
        live_b, live_a = {i for i in b if b[i] > 0}, {i for i in a if a[i] > 0}
        i, j = max(live_b), min(live_a)
        best.append((i, j))
        near.append(sum(b[k] for k in live_b if i - 3 <= k < i))
        far.append(sum(a[k] for k in live_a if j < k <= j + 6))
    return best, near, far


def test_read_day_agrees_with_a_slow_reading(tmp_path: Path) -> None:
    ms = stream()
    r = vv.read_day(write_day(tmp_path / "d.zip", ms))
    assert r["whole"], r["why"]
    assert r["tick"] == "0.01"
    best, near, far = slow(ms)
    np.testing.assert_array_equal(r["price"], best[vv.HEAD :])
    np.testing.assert_allclose(r["bands_b"][:, 0], near[vv.HEAD :])
    np.testing.assert_allclose(r["bands_a"][:, 1], far[vv.HEAD :])
    side = [0.0, 0.0, 3.0, 0.0, 1.0, 2.0, 0.0, 4.0, 5.0]
    assert vv.fifth(side, 8, True) == 6
    assert vv.fifth(side, 2, False) == 6
    assert vv.fifth(side, 5, True) == 5  # fewer than five levels: to the end of the list


def test_an_ask_far_from_the_market_does_not_change_the_day(tmp_path: Path) -> None:
    ms = stream()
    plain = vv.read_day(write_day(tmp_path / "a.zip", ms))
    odd = json.loads(json.dumps(ms))
    odd[50]["data"]["a"] += [["1999.99", "3"], ["22.00", "8"]]
    odd[90]["data"]["a"].append(["22.00", "0"])
    odd[-1]["data"]["a"].append(["1999.99", "3"])  # it is still there at the end of the day
    r = vv.read_day(write_day(tmp_path / "b.zip", odd))
    assert r["whole"], r["why"]
    assert r["level5"] == plain["level5"]
    for k in ("price", "qb", "qa", "bands_b", "bands_a", "ts"):
        np.testing.assert_array_equal(r[k], plain[k])
    for wrong in (["1999.99", "4"], ["1999.98", "3"]):
        odd[-1]["data"]["a"][-1] = wrong
        assert vv.read_day(write_day(tmp_path / "c.zip", odd))["why"] == "the book differs from a snapshot"
    odd[-1]["data"]["a"].pop()
    assert vv.read_day(write_day(tmp_path / "d.zip", odd))["why"] == "the book differs from a snapshot"


def test_days_that_are_not_whole(tmp_path: Path) -> None:
    ms = stream()

    def why(x: list[dict[str, Any]]) -> str:
        return str(vv.read_day(write_day(tmp_path / "d.zip", x))["why"])

    assert why(ms[:100] + ms[101:]) == "break in u"
    assert why(ms[1:]) == "no snapshot at the start"
    assert why(ms[:2000]) == "day not complete"
    bad = json.loads(json.dumps(ms))
    bad[-1]["data"]["b"][3][1] = "12345"
    assert why(bad) == "the book differs from a snapshot"
    bad[-1]["data"]["u"] = 1
    assert why(bad) == "the stream starts again"


def test_quiet_moves_need_the_same_best_prices() -> None:
    s = np.array([3, 4, 4, 5, 3])
    price = np.array([[9, 10], [9, 10], [9, 10], [9, 11], [9, 11]])
    c = vv.quiet_moves(s, price)
    assert [int(c[3, 4]), int(c[5, 3]), int(c.sum())] == [1, 1, 2]


def test_days_do_not_overlap() -> None:
    test, fit = vv.days(vv.TEST_STEP), vv.days(vv.FIT_STEP, vv.FIT_OFFSET)
    assert (len(test), len(fit)) == (25, 5)
    assert not set(test) & set(fit)
    assert test[0] == DAY
    assert test[-1] <= "2023-08-31"


def test_a_missing_day_and_a_day_with_a_grid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = write_day(tmp_path / "server" / "d.zip", stream())

    def fake(url: str, dest: Path) -> bool:
        if DAY not in url:
            return False
        dest.parent.mkdir(parents=True)
        dest.write_bytes(src.read_bytes())
        return True

    monkeypatch.setattr(bb, "download", fake)
    assert vv._day(("XRPUSDT", "2023-01-21", str(tmp_path / "w"), "x", None))["error"] == "missing"
    fit = vv._day(("XRPUSDT", DAY, str(tmp_path / "w"), "x", None))
    assert fit["ok"], fit
    grid = vv.make_grid([fit])
    assert grid["width"] in vv.WIDTHS
    r = vv._day(("XRPUSDT", DAY, str(tmp_path / "w"), "x", grid))
    assert r["counts"].sum() > 100
    assert 0.0 <= r["spread"] <= 1.0
    assert list((tmp_path / "w").iterdir()) == []


def test_download(tmp_path: Path) -> None:
    src = tmp_path / "a.bin"
    src.write_bytes(b"x" * 3_000_000)
    assert bb.download(f"file://{src}", tmp_path / "out" / "b.bin")
    assert (tmp_path / "out" / "b.bin").read_bytes() == src.read_bytes()
    with pytest.raises(OSError, match="none"):
        bb.download(f"file://{tmp_path}/none", tmp_path / "c.bin", tries=1)


def made(sign: int, p: float = 0.0001, enters: bool = True) -> dict[str, Any]:
    return {"enters": enters, "turn": {"area": 30.0 * sign, "p": p}, "cyclic": {"p": 0.0001}}


def test_score() -> None:
    ms: dict[str, Any] = {
        m: {"bybit": made(vv.SIGNS.get(m, 1)), "gate": made(vv.SIGNS.get(m, 1)), "like": 0.7}
        for m in vt.MARKETS
    }
    s = vv.score(ms)
    assert (s["Q1"], s["Q2"], s["Q3"], s["Q4"], s["turn"]) == (True, True, True, True, "carries over")

    def with_bybit(f: Any) -> dict[str, Any]:
        return vv.score({m: r | {"bybit": f(m)} for m, r in ms.items()})

    s = with_bybit(lambda m: made(-vv.SIGNS.get(m, 1)))
    assert (s["Q3"], s["turn"], s["opposite_sign"]) == (False, "is reversed", 7)
    assert with_bybit(lambda m: made(1, p=0.3))["turn"] == "does not carry over"
    assert with_bybit(lambda m: made(1, enters=False))["turn"] == "not tested"
    s = vv.score({m: r | {"gate": made(1, p=0.5)} for m, r in ms.items()})
    assert s["turn"].startswith("no reference")


def test_run_goes_on_from_its_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p, pi = v5.reversible_chain(grid_counts())
    q = v5.plant(p, 0.7)

    def counts(name: str, moves: int) -> Any:
        rng = np.random.default_rng([ord(ch) for ch in name])
        return v5.move_counts(v5.simulate(q, v5.draw_starts(pi, 1, rng), moves, rng)[0])

    def day(task: Any) -> dict[str, Any]:
        symbol, d, _, _, grid = task
        out: dict[str, Any] = {"day": d, "ok": True, "tick": "0.1", "level5": 5.0, "bytes": 10}
        rng = np.random.default_rng(1)
        if grid is None:
            x = rng.uniform(-1, 1, 500).astype(np.float32)
            return out | {"best": x, "band": dict.fromkeys(vv.WIDTHS, x)}
        return out | {"counts": counts(symbol + d, 4000), "spread": 0.5, "zero": 0.0}

    def hour(task: Any) -> dict[str, Any]:
        market, h, _, _, _ = task
        split = np.zeros((len(vf.VARIANTS), 3, 25, 25), dtype=np.int64)
        split[vv.BAND, 2] = counts(market + h, 800)
        return {"hour": h, "ok": True, "split": split, "spread": 0.5}

    monkeypatch.setattr(vv, "_day", day)
    monkeypatch.setattr(vw, "_hour", hour)
    monkeypatch.setattr(vv, "FLIPS", 199)
    monkeypatch.setattr(vt, "MARKETS", ("BTC_USDT", "ETH_USDT"))
    monkeypatch.setattr(vv, "SIGNS", {"BTC_USDT": 1, "ETH_USDT": -1})
    res = vv.run(tmp_path, tmp_path / "parts")
    json.dumps(res)
    assert res["markets"]["BTC_USDT"]["like"] > 0.7
    assert (res["score"]["same_sign"], res["score"]["opposite_sign"]) == (1, 1)
    assert res["markets"]["BTC_USDT"]["gate"]["days"] == 25
    assert "alike" in vv.report(res)

    def fail(*a: Any, **k: Any) -> Any:
        raise AssertionError("a finished part is not read again")

    monkeypatch.setattr(vv, "bybit", fail)
    monkeypatch.setattr(vv, "gate", fail)
    assert json.dumps(vv.run(tmp_path, tmp_path / "parts")) == json.dumps(res)
