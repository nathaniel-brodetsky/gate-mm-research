from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.sparse.csgraph import minimum_spanning_tree

from mmlab.mftda import networks as nw

H = nw.HOUR_MS
T0 = 1577836800000  # 2020-01-01T00:00Z
SYMS = ("AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT")


def write_hourly(folder: Path, hours: int, seed: int, drop: dict[str, list[int]] | None = None) -> None:
    """Four contracts on one factor; the factor crashes now and then."""
    rng = np.random.default_rng(seed)
    f = 0.004 * rng.standard_normal(hours)
    for start in range(500, hours - 200, 1500):
        f[start : start + 48] -= 0.006  # a two-day fall of about a quarter
    folder.mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(SYMS):
        r = (0.6 + 0.2 * k) * f + 0.003 * rng.standard_normal(hours)
        close = 100 * np.exp(np.cumsum(r))
        t = T0 + H * np.arange(hours, dtype=np.int64)
        keep = np.ones(hours, dtype=bool)
        for i in (drop or {}).get(s, []):
            keep[i] = False
        pl.DataFrame({"open_time": t, "open": close, "high": close, "low": close, "close": close}).filter(
            pl.Series(keep)
        ).write_parquet(folder / f"{s}.parquet")


def test_grid_returns_and_labels(tmp_path: Path) -> None:
    write_hourly(tmp_path, 100, 1, drop={"BBBUSDT": [10]})
    t, c = nw.grid(tmp_path, SYMS)
    assert len(t) == 100
    assert np.isnan(c[10, 1])
    assert np.isfinite(c[10, 0])
    r, idx = nw.hourly_returns(c)
    assert np.isnan(r[0]).all()
    assert np.isnan(r[10, 1])
    assert np.isnan(r[11, 1])
    assert np.isnan(idx[10])
    assert np.isnan(idx[11])
    assert np.isfinite(idx[12])
    assert idx[12] == pytest.approx(math.log(np.mean(np.exp(r[12]))))
    late = nw.grid(tmp_path, SYMS, end_ms=T0 + 50 * H)[0]
    assert late[-1] == T0 + 49 * H
    x = np.full(72, 0.0)
    x[30] = math.log(0.9)  # a 10% fall in hour 30
    assert nw.labels(x, 0, 2, 0.10) == 1.0
    assert nw.labels(x, 0, 1, 0.10) == 0.0
    assert nw.labels(x, 31, 1, 0.10) == 0.0
    assert math.isnan(nw.labels(x, 40, 2, 0.10))  # the horizon runs past the data
    x[5] = math.nan
    assert math.isnan(nw.labels(x, 0, 1, 0.10))


def test_diagrams_and_betti_peak() -> None:
    assert nw.distances(np.array([[1.0, -1.0], [-1.0, 1.0]])).tolist() == [[0.0, 2.0], [2.0, 0.0]]
    rng = np.random.default_rng(2)
    a = rng.standard_normal((200, 6))
    d = nw.distances(np.asarray(np.corrcoef(a, rowvar=False), dtype=np.float64))
    h0, h1 = nw.diagrams(d)
    assert len(h0) == 5  # n - 1 finite H0 bars, all born at 0
    assert np.allclose(h0[:, 0], 0.0)
    assert h0[:, 1].sum() == pytest.approx(minimum_spanning_tree(d).sum())
    assert nw.betti_peak(np.array([[0.0, 2.0], [1.0, 3.0], [2.5, 4.0]])) == 2
    assert nw.betti_peak(np.array([[0.0, 1.0], [1.0, 2.0]])) == 1  # one dies as the other is born
    assert nw.betti_peak(np.empty((0, 2))) == 0
    row = nw.topo_row(h0, h1)
    assert len(row) == len(nw.TOPO) - 2


def test_frame_has_every_column_and_no_lookahead(tmp_path: Path) -> None:
    write_hourly(tmp_path, 24 * 60, 3)
    t, c = nw.grid(tmp_path, SYMS)
    df = nw.frame(t, c, 7, len(SYMS))
    expected = {"t_ms", "window"} | {f"b_{n}" for n in nw.BASE} | {f"t_{n}" for n in nw.TOPO}
    expected |= {nw.label_name(d, f) for d, f in nw.CELLS}
    assert set(df.columns) == expected
    assert (df["t_ms"].to_numpy() % nw.DAY_MS == 0).all()
    assert df["t_ms"][0] == T0 + 7 * nw.DAY_MS  # day 7: 167 of 168 hours (the grid's first has no return)
    assert df["b_corr_change"][:7].is_nan().all()
    assert np.isfinite(df["t_w_h0"][7])
    day = int(df["t_ms"][20])
    k = (day - T0) // H
    c2 = c.copy()
    c2[k:] += np.random.default_rng(4).standard_normal(c2[k:].shape)  # change everything from the decision on
    df2 = nw.frame(t, c2, 7, len(SYMS))
    feats = [x for x in df.columns if x.startswith(("b_", "t_"))]
    row1 = df.filter(pl.col("t_ms") == day).select(feats).to_numpy()
    row2 = df2.filter(pl.col("t_ms") == day).select(feats).to_numpy()
    assert np.allclose(row1, row2, equal_nan=True)


def test_run_and_main(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proc = tmp_path / "B001_1h"
    write_hourly(proc, 24 * 550, 5)  # 2020-01-01 to 2021-07
    res, df = nw.run(proc, boots=50, nodes=SYMS)
    assert len(res["cells"]) == len(nw.WINDOWS) * len(nw.CELLS)
    for v in res["cells"].values():
        assert v["decisions"] > 0
        assert set(v["gain_by_year"]) == {2021}  # 2020 only trains
        assert set(v["models"]) == set(nw.MODELS)
        assert isinstance(v["candidate"], bool)
    assert set(df["window"].unique().to_list()) == set(nw.WINDOWS)
    assert all(k in res["cells"] for k in res["candidates"])
    out = tmp_path / "r" / "dev.json"
    fp = tmp_path / "i" / "f.parquet"
    args = [str(proc), "--out", str(out), "--features", str(fp), "--boots", "20", "--nodes", ",".join(SYMS)]
    assert nw.main(args) == 0
    assert json.loads(out.read_text())["config"]["nodes"] == list(SYMS)
    assert pl.read_parquet(fp).height == df.height
    assert "candidates:" in capsys.readouterr().out
