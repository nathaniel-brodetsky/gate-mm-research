from __future__ import annotations

import gzip
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from _gate_synth import SynthMarket
from mmlab.data_ingestion.gate_orderbook_file import parse_line
from mmlab.orderbook import gate_dataset as gd
from mmlab.orderbook.l2 import L2Book
from test_gate_survey import slices_at_every_update

H0 = datetime(2022, 3, 5, 12, tzinfo=UTC)


def lay_out(tmp: Path, market: str, rows: list[str], slices: list[str], h: datetime) -> str:
    book = tmp / "futures_usdt" / "orderbooks" / h.strftime("%Y%m") / f"{market}-{h:%Y%m%d%H}.csv.gz"
    sl = tmp / "futures_usdt" / "orderbooks_slice" / h.strftime("%Y%m") / f"{market}-{h:%Y%m%d%H}.gz"
    for p, lines in ((book, rows), (sl, slices)):
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wt") as fh:
            fh.write("\n".join(lines) + "\n")
    return "file://" + str(tmp)


def synth_hour(seed: int) -> list[str]:
    m = SynthMarket("futures", seed=seed)
    return m.hour(int(H0.timestamp()), steps=30000)


def test_draw_hours() -> None:
    hs = gd.draw_hours()
    assert hs[0] >= gd.START
    assert hs[-1] < gd.DEV_END
    days: dict[str, list[datetime]] = {}
    for h in hs:
        days.setdefault(h.strftime("%Y-%m-%d"), []).append(h)
    assert all(len(v) == gd.HOURS_PER_DAY == len(set(v)) for v in days.values())
    assert len(days) == (gd.DEV_END - gd.START).days
    part = gd.draw_hours(datetime(2022, 3, 1, tzinfo=UTC), datetime(2022, 3, 3, tzinfo=UTC))
    assert part == [h for h in hs if datetime(2022, 3, 1, tzinfo=UTC) <= h < datetime(2022, 3, 3, tzinfo=UTC)]
    with pytest.raises(ValueError, match="reads only"):
        gd.draw_hours(gd.START, gd.DEV_END + timedelta(days=1))


def test_level_persistence() -> None:
    f = np.array([0.0, 3.0, 1.0, 2.0, 0.0])
    np.testing.assert_allclose(sorted(gd.level_persistence(f)), [1.0])  # the wall at 2 dies at 1
    np.testing.assert_allclose(sorted(gd.level_persistence(-f)), [1.0, 3.0])  # the holes at 1 and 0
    assert gd.bar_stats(np.array([])) == [0.0, 0.0, 0.0, 0.0]
    s = gd.bar_stats(np.array([1.0, 1.0]))
    assert s[0] == 2.0
    assert s[1] == 1.0
    assert s[2] == 2.0
    assert s[3] == pytest.approx(math.log(2))


def test_profile() -> None:
    dist = np.array([0.1, 0.4, 0.6, 19.9, 25.0])
    size = np.array([1.0, 1.0, 2.0, 4.0, 100.0])
    p = gd.profile(dist, size)
    assert len(p) == 40
    assert p.sum() == pytest.approx(1.0)
    assert p[0] == pytest.approx(2 / 8)
    assert p[1] == pytest.approx(2 / 8)
    assert p[39] == pytest.approx(4 / 8)


def truth(rows: list[str], hour_us: int) -> tuple[np.ndarray, np.ndarray]:
    """Best bid and ask at the end of each second, by a plain replay."""
    book = L2Book()
    bid = np.full(3600, np.nan)
    ask = np.full(3600, np.nan)
    for r in rows:
        ev = parse_line(r.split(","), "futures")
        if ev.action == "set":
            book.set_level(ev.side, ev.price, ev.qty)
        else:
            book.apply_delta(ev.side, ev.price, ev.qty if ev.action == "make" else -ev.qty)
        s = (ev.ts_us - hour_us) // 1_000_000
        bb, ba = book.best_bid(), book.best_ask()
        if 0 <= s < 3600 and bb is not None and ba is not None:
            bid[s], ask[s] = float(bb), float(ba)
    for arr in (bid, ask):
        for i in range(1, 3600):
            if np.isnan(arr[i]):
                arr[i] = arr[i - 1]
    return bid, ask


def test_hour_rows(tmp_path: Path) -> None:
    rows = synth_hour(8)
    base = lay_out(tmp_path / "srv", "BTC_USDT", rows, slices_at_every_update(rows), H0)
    q, out = gd._hour(("BTC_USDT", f"{H0:%Y-%m-%dT%H}", str(tmp_path / "scratch"), base))
    assert q["good"]
    assert len(out) == gd.LAST_MINUTE - gd.FIRST_MINUTE + 1
    assert not any((tmp_path / "scratch").iterdir())  # each hour's files are removed
    for r in out:
        for c in gd.BASE:
            assert math.isfinite(r[c]), c
        for c in gd.TOPO:
            assert math.isfinite(r[c]), c
        for h in gd.SHORT:
            assert r[f"dir_{h}"] in (0.0, 1.0, 2.0)
            assert r[f"fill_bid_{h}"] in (0.0, 1.0)
    hour_us = int(H0.timestamp()) * 1_000_000
    bid, ask = truth(rows, hour_us)
    mid = (bid + ask) / 2
    for r in out[::7]:
        s = (r["t_ms"] * 1000 - hour_us) // 1_000_000
        m0 = (bid[s - 1] + ask[s - 1]) / 2  # the book just before the decision
        assert r["dir_60"] == 1 + np.sign(mid[s + 59] - m0)
        assert r["fill_ask_60"] == float(np.nanmax(bid[s : s + 60]) >= ask[s - 1])


def test_bad_hour_gives_no_rows(tmp_path: Path) -> None:
    rows = synth_hour(9)
    slices = slices_at_every_update(rows)
    shrunk = []
    for i, line in enumerate(rows):
        f = line.split(",")
        if f[1] == "take" and i % 2 == 0:
            f[3] = str(round(float(f[3]) / 2, 1))
        shrunk.append(",".join(f))
    base = lay_out(tmp_path / "srv", "ETH_USDT", shrunk, slices, H0)
    q, out = gd._hour(("ETH_USDT", f"{H0:%Y-%m-%dT%H}", str(tmp_path / "scratch"), base))
    assert not q["good"]
    assert out == []


def test_refuses_held_out_hours(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outside the development"):
        gd._hour(("BTC_USDT", "2023-09-01T00", str(tmp_path), "file:///none"))


def bars_frame(start_ms: int, n: int, gap: int | None = None) -> pl.DataFrame:
    rng = np.random.default_rng(1)
    t = start_ms + gd.FIVE_MS * np.arange(n, dtype=np.int64)
    c = 100 * np.exp(np.cumsum(0.002 * rng.standard_normal(n)))
    df = pl.DataFrame({"open_time": t, "high": c * 1.001, "low": c * 0.999, "close": c})
    return df.filter(pl.col("open_time") != t[gap]) if gap is not None else df


def test_long_columns() -> None:
    start = int(datetime(2023, 8, 1, tzinfo=UTC).timestamp() * 1000)
    n = 31 * 288
    bars = bars_frame(start, n, gap=5000)
    ot = bars["open_time"].to_numpy()
    c = np.log(bars["close"].to_numpy())
    close_at = {int(t + gd.FIVE_MS): i for i, t in enumerate(ot)}
    t = np.array(
        [
            start + 3 * 86_400_000 + 7 * 60_000,
            start + 5000 * gd.FIVE_MS + 600_000,
            start + 30 * 86_400_000 + 3_600_000,
        ]
    )
    out = gd.long_columns(t, bars)
    # first: an ordinary decision at 00:07 on day 4
    i = close_at[int(t[0] // gd.FIVE_MS * gd.FIVE_MS)]
    assert out["ret_1h"][0] == pytest.approx(c[i] - c[i - 12])
    assert out["dir_3600"][0] == 1 + np.sign(c[i + 12] - c[i])
    hi, lo = bars["high"].to_numpy(), bars["low"].to_numpy()
    fr = hi[i + 1 : i + 13].max() - lo[i + 1 : i + 13].min()
    pr = hi[i - 11 : i + 1].max() - lo[i - 11 : i + 1].min()
    assert out["vol_3600"][0] == float(fr > 2 * pr)
    # second: just after the missing bar, the past hour has a gap
    assert math.isnan(out["ret_1h"][1])
    # third: a day ahead would reach the held-out months
    assert math.isnan(out["dir_86400"][2])
    assert math.isfinite(out["dir_3600"][2])


def test_build_end_to_end(tmp_path: Path) -> None:
    rows = synth_hour(10)
    slices = slices_at_every_update(rows)
    srv = tmp_path / "srv"
    base = ""
    for m in ("BTC_USDT", "ETH_USDT"):
        base = lay_out(srv, m, rows, slices, H0)
    bdir = tmp_path / "binance"
    bdir.mkdir()
    start = int(datetime(2022, 2, 1, tzinfo=UTC).timestamp() * 1000)
    for s in ("BTCUSDT", "ETHUSDT"):
        bars_frame(start, 60 * 288).write_parquet(bdir / f"{s}.parquet")
    df, quality = gd.build(("BTC_USDT", "ETH_USDT"), tmp_path / "scratch", bdir, [H0], base, workers=1)
    assert df.height == 2 * (gd.LAST_MINUTE - gd.FIRST_MINUTE + 1)
    assert set(gd.BASE_LONG) <= set(df.columns)
    assert set(gd.LABELS_LONG) <= set(df.columns)
    assert df["ret_24h"].is_not_nan().all()
    res = gd.summary(df, quality)
    assert res["markets"]["BTC_USDT"]["good"] == 1
    json.dumps(res)


def test_twin_features() -> None:
    tr = gd.Tracker(0)
    tr.bid[:] = 100.0
    tr.ask[:] = 100.1
    tr.bsz[:] = 3.0
    tr.asz[:] = 1.0
    tr.bid[400::50] = 100.05  # the mid moves up and back every 50 seconds
    tr.ask[400::50] = 100.15
    s = 700
    f = gd.twin_features(tr, s)
    assert set(f) == set(gd.TWIN)
    moves = np.count_nonzero(np.diff(np.log((tr.bid + tr.ask)[s - 300 : s] / 2)))
    assert f["tw_moves"] == pytest.approx(moves / 299)
    assert f["tw_quotes"] == pytest.approx(moves / 299)
    assert f["tw_im_mean"] == pytest.approx(0.5)
    assert f["tw_im_std"] == pytest.approx(0.0)
    assert f["tw_sp_mean"] == pytest.approx(0.1 / 100.075 * 1e4, rel=1e-3)
    assert f["tw_ofi_abs"] == 0.0


def test_twin_rows_keep_the_step_two_columns(tmp_path: Path) -> None:
    rows = synth_hour(11)
    base = lay_out(tmp_path / "srv", "BTC_USDT", rows, slices_at_every_update(rows), H0)
    _, plain = gd._hour(("BTC_USDT", f"{H0:%Y-%m-%dT%H}", str(tmp_path / "a"), base, False))
    _, twin = gd._hour(("BTC_USDT", f"{H0:%Y-%m-%dT%H}", str(tmp_path / "b"), base, True))
    assert len(plain) == len(twin) > 0
    for p, t in zip(plain, twin, strict=True):
        assert set(t) == set(p) | set(gd.TWIN)
        for k, v in p.items():
            assert t[k] == v or (isinstance(v, float) and math.isnan(v) and math.isnan(t[k])), k
        assert all(math.isfinite(t[c]) for c in gd.TWIN)


def test_compare_finds_a_changed_column() -> None:
    df = pl.DataFrame(
        {
            "market": ["BTC_USDT", "ETH_USDT"],
            "t_ms": [1, 1],
            "x": [1.0, 2.0],
            "y": [math.nan, 3.0],
            "hour": [0, 0],
        }
    )
    same = gd.compare(df, df.with_columns(pl.lit(0.5).alias("tw_moves")))
    assert same["rows_joined"] == 2
    assert same["columns"] == 3  # x, y and hour; the new column is not shared
    assert same["max_abs_diff"] == 0.0
    assert same["finite_mismatch"] == 0
    moved = gd.compare(df, df.with_columns(pl.Series("x", [1.0, 2.5]), pl.Series("y", [1.0, 3.0])))
    assert moved["max_abs_diff"] == 0.5
    assert moved["worst_column"] == "x"
    assert moved["finite_mismatch"] == 1


def test_draw_hours_held_out() -> None:
    hs = gd.draw_hours(gd.DEV_END, gd.HOLD_END, held_out=True)
    assert hs[0] >= gd.DEV_END
    assert hs[-1] < gd.HOLD_END
    assert len({h.date() for h in hs}) == (gd.HOLD_END - gd.DEV_END).days == 407
    assert gd.draw_hours(held_out=True)[:3] == hs[:3]
    with pytest.raises(ValueError, match="reads only"):
        gd.draw_hours(gd.START, gd.DEV_END, held_out=True)
    with pytest.raises(ValueError, match="reads only"):
        gd.draw_hours(gd.DEV_END, gd.HOLD_END + timedelta(days=1), held_out=True)


def test_held_out_hours_need_the_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gd, "fetch", lambda ref, root: None)  # every file missing, nothing downloaded
    with pytest.raises(ValueError, match="outside the held-out"):
        gd._hour(("BTC_USDT", "2023-08-31T23", str(tmp_path), "file:///none", True, True))
    with pytest.raises(ValueError, match="outside the held-out"):
        gd._hour(("BTC_USDT", "2024-10-12T00", str(tmp_path), "file:///none", True, True))
    q, rows = gd._hour(("BTC_USDT", "2024-10-11T23", str(tmp_path), "file:///none", True, True))
    assert q["period"] == "holdout"
    assert q["status"] == "missing"
    assert rows == []


def test_long_columns_up_to_the_held_out_end() -> None:
    start = int(datetime(2023, 8, 1, tzinfo=UTC).timestamp() * 1000)
    bars = bars_frame(start, 62 * 288)
    t = np.array(
        [
            start + 30 * 86_400_000 + 3_600_000,  # 2023-08-31 01:00: a day ahead crosses into September
            start + 40 * 86_400_000 + 3_600_000,  # 2023-09-10 01:00: inside the held-out months
        ]
    )
    dev = gd.long_columns(t, bars)
    hold = gd.long_columns(t, bars, gd.HOLD_END)
    assert math.isnan(dev["dir_86400"][0])
    assert math.isfinite(hold["dir_86400"][0])
    assert math.isnan(dev["ret_1h"][1])  # the development build reads no bar after 2023-09-01
    assert math.isfinite(hold["ret_1h"][1])
    assert math.isfinite(hold["rv_24h"][1])
    assert hold["ret_1h"][0] == dev["ret_1h"][0]


def test_cli_held_out_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_build(*args: Any) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
        seen["hours"], seen["held_out"] = args[3], args[7]
        return pl.DataFrame({"market": [], "t_ms": []}), []

    monkeypatch.setattr(gd, "build", fake_build)
    common = ["--markets", "BTC_USDT", "--root", str(tmp_path / "r"), "--binance", str(tmp_path / "b")]
    common += ["--out", str(tmp_path / "o.parquet"), "--summary", str(tmp_path / "s.json")]
    assert gd.main([*common, "--held-out"]) == 0
    assert seen["held_out"] is True
    assert seen["hours"][0] >= gd.DEV_END
    assert seen["hours"][-1] < gd.HOLD_END
    gd.main(common)
    assert seen["held_out"] is False
    assert seen["hours"][-1] < gd.DEV_END
