from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

from mmlab.mftda import orderbook as ob

DAY = ob.DAY_MS
D0 = 19631  # 2023-10-01 as days since 1970
SYMS = ("AAAUSDT", "BBBUSDT", "CCCUSDT")


def book_frame(days: int, seed: int, every: int = 5) -> pl.DataFrame:
    """Books every `every` minutes over `days` days from D0: cumulative depth that grows outward."""
    rng = np.random.default_rng(seed)
    minute = (D0 * DAY + 60_000 * every * np.arange(days * 1440 // every)).astype(np.int64)
    n = len(minute)
    data: dict[str, object] = {"minute": minute, "t_ms": minute + 5_000}
    for side in (ob.BID, ob.ASK):
        inc = rng.uniform(1.0, 3.0, (n, 5))
        cum = np.cumsum(inc, axis=1)
        for k, b in enumerate(side):
            data[f"d_{b}"] = cum[:, k]
            data[f"n_{b}"] = cum[:, k] * 100.0
    return pl.DataFrame(data)


def closes_frame(days: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t = (D0 * DAY + ob.FIVE_MS * np.arange(days * 288)).astype(np.int64)
    r = 0.003 * rng.standard_normal(len(t))
    r[3000:3100] -= 0.004  # a fall of about a third
    return pl.DataFrame({"open_time": t, "close": 100 * np.exp(np.cumsum(r))})


def test_profile_and_standardise() -> None:
    b = book_frame(1, 1).head(3)
    p = ob.profile(b)
    assert p.shape == (3, 10)
    assert np.allclose(p[:, :5].sum(axis=1), 1.0)
    assert np.allclose(p[:, 5:].sum(axis=1), 1.0)
    assert p[0, 0] == pytest.approx(b["d_m1"][0] / b["d_m5"][0])
    z = ob.standardise(np.column_stack([np.arange(5.0), np.full(5, 3.0)]))
    assert np.allclose(z[:, 1], 0.0)
    assert z[:, 0].std() == pytest.approx(1.0)


def test_topology_matches_mst() -> None:
    x = np.random.default_rng(2).standard_normal((40, 3))
    v = ob.topology(x)
    assert len(v) == len(ob.TOPO)
    assert v[0] == pytest.approx(minimum_spanning_tree(squareform(pdist(x))).sum())
    assert v[5] >= 0


def test_day_rows_bad_days_and_no_lookahead(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ob, "topology", lambda p: [float(p[:, 0].mean()), *([0.0] * 6)])
    book, closes = book_frame(10, 3), closes_frame(10, 3)
    bad = {np.datetime64(D0 + 2, "D").astype(str)}
    rows = ob.day_rows(book, closes, bad)
    assert rows.height == 9  # ten days, one bad
    assert (D0 + 2) not in rows["day_n"].to_list()
    assert rows["t_ms"].to_list() == [(d + 1) * DAY for d in rows["day_n"].to_list()]
    assert np.isnan(rows["depth1_change"][0])
    assert np.isfinite(rows["depth1_change"][1])
    cut = (D0 + 5) * DAY  # change everything from day 5 on
    book2 = book.with_columns(
        pl.when(pl.col("minute") >= cut).then(pl.col("d_m1") * 0.5).otherwise(pl.col("d_m1")).alias("d_m1")
    )
    closes2 = closes.with_columns(
        pl.when(pl.col("open_time") >= cut)
        .then(pl.col("close") * 2)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    rows2 = ob.day_rows(book2, closes2, bad)
    early = [c for c in rows.columns if c != "day_n"]
    a = rows.filter(pl.col("day_n") < D0 + 5).select(early).to_numpy()
    b = rows2.filter(pl.col("day_n") < D0 + 5).select(early).to_numpy()
    assert np.allclose(a, b, equal_nan=True)
    thin = book.filter(pl.col("minute") % (10 * 60_000) == 0)  # 144 books a day: too few
    assert ob.day_rows(thin, closes, set()).height == 0


def test_fall() -> None:
    t = np.arange(0, 3 * 288 * ob.FIVE_MS, ob.FIVE_MS, dtype=np.int64)
    s = np.zeros(len(t))
    s[400] = math.log(0.9)
    assert ob.fall(s, t, 0, 2, 0.10) == 1.0
    assert ob.fall(s, t, 0, 1, 0.10) == 0.0
    assert math.isnan(ob.fall(s, t, int(t[600]), 2, 0.10))  # runs past the data
    s[10] = math.nan
    assert math.isnan(ob.fall(s, t, 0, 1, 0.10))


def test_run_and_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ob, "topology", lambda p: [float(np.abs(p).mean()), *([float(p[:, 1].std())] * 6)])
    books, fives = tmp_path / "books", tmp_path / "fives"
    books.mkdir()
    fives.mkdir()
    days = 490  # 2023-10-01 to 2025-02-02
    for k, s in enumerate(SYMS):
        book_frame(days, 10 + k).write_parquet(books / f"{s}.parquet")
        closes_frame(days, 20).with_columns(pl.col("close") * (1 + 0.1 * k)).write_parquet(
            fives / f"{s}.parquet"
        )
    bad = tmp_path / "bad.csv"
    pl.DataFrame({"symbol": ["AAAUSDT"], "day": ["2024-01-05"]}).write_csv(bad)
    monkeypatch.setattr(ob, "MIN_CONTRACTS", 2)
    res, per, market = ob.run(books, fives, bad, workers=1, boots=50, nodes=SYMS)
    assert res["contract_days"] == per.height == 3 * days - 1
    assert market.height > 0
    for part in ("market", "contracts"):
        for v in res[part].values():
            assert v["decisions"] > 0
            assert set(v["gain_by_year"]) <= {2024, 2025}
    out = tmp_path / "r" / "dev.json"
    args = [
        str(books),
        str(fives),
        "--bad-days",
        str(bad),
        "--out",
        str(out),
        "--workers",
        "1",
        "--boots",
        "20",
    ]
    assert ob.main([*args, "--nodes", ",".join(SYMS), "--features", str(tmp_path / "f.parquet")]) == 0
    assert json.loads(out.read_text())["config"]["nodes"] == list(SYMS)
    assert "candidates:" in capsys.readouterr().out


def test_version_two(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ob, "topology", lambda p: [float(np.abs(p).mean()), *([float(p[:, 1].std())] * 6)])
    books, fives = tmp_path / "books", tmp_path / "fives"
    books.mkdir()
    fives.mkdir()
    for k, s in enumerate(SYMS):
        book_frame(490, 30 + k).write_parquet(books / f"{s}.parquet")
        closes_frame(490, 40).with_columns(pl.col("close") * (1 + 0.1 * k)).write_parquet(
            fives / f"{s}.parquet"
        )
    bad = tmp_path / "bad.csv"
    pl.DataFrame({"symbol": ["AAAUSDT"], "day": ["2024-01-05"]}).write_csv(bad)
    monkeypatch.setattr(ob, "MIN_CONTRACTS", 2)
    res, per, _ = ob.run(books, fives, bad, workers=1, boots=50, nodes=SYMS, version=2)
    assert res["config"]["version"] == 2
    assert res["config"]["baselines"] == list(ob.BASE_V2)
    assert res["config"]["level"] == ob.LEVEL_V2
    assert {"depth1_change30", "slope_change30"} <= set(per.columns)
    for part in ("market", "contracts"):
        for v in res[part].values():
            assert "constant" in v["models"]
            assert v["detectable_gain"] > 0
            assert isinstance(v["beats_constant"], bool)
    assert all(c.startswith(("market ", "contracts ")) for c in res["candidates"])


def test_change_and_detectable() -> None:
    df = pl.DataFrame({"day_n": [0, 1, 2, 10], "x": [1.0, 3.0, 5.0, 7.0]})
    out = ob.change(df, "x", 2, "dx")["dx"].to_list()
    assert math.isnan(out[0])
    assert out[1:3] == [2.0, 3.0]
    assert math.isnan(out[3])  # no good day among the two before day 10
    g = {"gain": 0.0, "lo": -0.02, "hi": 0.02}
    z = 1.959963984540054
    assert ob.detectable(g, 0.95) == pytest.approx(0.02 / z * (z + ob.POWER_Z))
