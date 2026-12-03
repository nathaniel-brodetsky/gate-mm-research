from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mmlab.mftda import binance_explore as be
from mmlab.mftda import features as ft
from mmlab.mftda import lab

H = be.HOUR_MS
T0 = 1577836800000  # 2020-01-01T00:00Z


def hourly_frame(hours: int, seed: int = 0, start: int = T0, drop: Sequence[int] = ()) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    c = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, hours)))
    o = np.concatenate([[100.0], c[:-1]])
    t = start + H * np.arange(hours)
    keep = np.ones(hours, dtype=bool)
    keep[list(drop)] = False
    return pl.DataFrame(
        {
            "open_time": t[keep],
            "open": o[keep],
            "high": np.maximum(o, c)[keep] * 1.002,
            "low": np.minimum(o, c)[keep] * 0.998,
            "close": c[keep],
        }
    )


def test_bars_aggregate_and_flag_incomplete() -> None:
    h = hourly_frame(12, drop=[5])
    b = be.bars(h, 4)
    assert b["start"].to_list() == [T0, T0 + 4 * H, T0 + 8 * H]
    assert b["end"].to_list() == [T0 + 4 * H, T0 + 8 * H, T0 + 12 * H]
    assert b["complete"].to_list() == [True, False, True]
    first = h.filter(pl.col("open_time") < T0 + 4 * H)
    assert b["open"][0] == first["open"][0]
    assert b["close"][0] == first["close"][-1]
    assert b["high"][0] == first["high"].max()
    assert b["low"][0] == first["low"].min()
    assert b["n"].to_list() == [4, 3, 4]


def test_windows_need_consecutive_complete_bars_and_day_ends() -> None:
    h = hourly_frame(24 * 10)
    b = be.bars(h, 4)
    t, w = be.windows(b, window=6)
    assert np.all(t % be.DAY_MS == 0)
    assert t[0] == T0 + 2 * be.DAY_MS  # the first day end with 7 bars behind it is day 2
    assert w.shape == (len(t), 7)
    i = int(np.searchsorted(b["end"].to_numpy(), t[0]))
    np.testing.assert_allclose(w[0], np.log(b["close"].to_numpy()[i - 6 : i + 1]))
    hole = be.bars(hourly_frame(24 * 10, drop=[24 * 3 + 1]), 4)  # an incomplete bar on day 4
    th, _ = be.windows(hole, window=6)
    assert T0 + 4 * be.DAY_MS not in th  # its window holds the incomplete bar
    assert T0 + 5 * be.DAY_MS in th  # the next day's 6 bars are clean
    gap = be.bars(hourly_frame(24 * 10, drop=list(range(24 * 3, 24 * 3 + 4))), 4)  # a missing bar
    tg, _ = be.windows(gap, window=6)
    assert T0 + 4 * be.DAY_MS not in tg
    tend, _ = be.windows(b, window=6, end_ms=T0 + 5 * be.DAY_MS)
    assert int(np.max(tend)) == T0 + 4 * be.DAY_MS  # nothing at or after end_ms


def test_drawdowns() -> None:
    h = hourly_frame(24 * 5, seed=2)
    times = np.array([T0 + be.DAY_MS, T0 + 4 * be.DAY_MS, T0], dtype=np.int64)
    dd = be.drawdowns(h, times, 1)
    low = h["low"].to_numpy()
    close = h["close"].to_numpy()
    assert dd[0] == pytest.approx(low[24:48].min() / close[23] - 1)
    assert dd[1] == pytest.approx(low[96:120].min() / close[95] - 1)
    assert math.isnan(dd[2])  # no hour before the first decision
    assert math.isnan(be.drawdowns(h, times[:2], 2)[1])  # runs past the data
    holey = hourly_frame(24 * 5, seed=2, drop=[30])
    assert math.isnan(be.drawdowns(holey, times[:1], 1)[0])
    assert math.isnan(be.drawdowns(h, times[:1], 1, end_ms=T0 + 2 * be.DAY_MS - H)[0])  # reaches the holdout
    assert be.drawdowns(h, times[:1], 1, end_ms=T0 + 2 * be.DAY_MS)[0] == pytest.approx(dd[0])
    lost = hourly_frame(24 * 5, seed=2, drop=[23])  # the decision close is missing
    assert math.isnan(be.drawdowns(lost, times[:1], 1)[0])


def test_ewma_vol_and_window_row() -> None:
    assert be.ewma_vol(np.full(50, 0.02)) == pytest.approx(0.02)
    r = np.random.default_rng(1).normal(0, 0.01, 64)
    v = float(np.mean(r[:20] ** 2))
    for x in r:
        v = 0.94 * v + 0.06 * x * x
    assert be.ewma_vol(r) == pytest.approx(math.sqrt(v))
    logc = np.cumsum(np.concatenate([[0.0], r]))
    row = be._window_row(logc)
    assert len(row) == len(be.BASE_COLS) + len(be.FRAME_COLS)
    np.testing.assert_allclose(row[: len(ft.BASELINE)], ft.baseline(r))
    assert row[len(ft.BASELINE)] == pytest.approx(be.ewma_vol(r))
    assert row[len(ft.BASELINE) + 1] == pytest.approx(logc[-1] - logc.mean())
    np.testing.assert_allclose(row[len(be.BASE_COLS) :], ft.framework(r))
    flat = logc.copy()
    flat[10:20] = flat[10]  # 9 zero returns of 64: more than a tenth (6)
    assert all(math.isnan(x) for x in be._window_row(flat))
    few = logc.copy()
    few[10:15] = few[10]  # 4 zero returns: kept
    assert not any(math.isnan(x) for x in be._window_row(few))


def test_month_and_year() -> None:
    t = np.array([T0, T0 + 31 * be.DAY_MS - 1, T0 + 31 * be.DAY_MS, 1609459200000], dtype=np.int64)
    assert be.month_of(t).tolist() == [600, 600, 601, 612]
    assert be.year_of(t).tolist() == [2020, 2020, 2020, 2021]
    assert be.year_start_ms(2021) == 1609459200000


def test_month_bootstrap() -> None:
    d = np.array([1.0, 1.0, 1.0, -1.0])
    m = np.array([5, 5, 5, 6])
    g = be.month_bootstrap(d, m, 500, 1, level=0.9)
    assert g["gain"] == pytest.approx(0.5)
    assert g["lo"] == pytest.approx(-1.0)  # a draw of month 6 only
    assert g["hi"] == pytest.approx(1.0)
    heavy = be.month_bootstrap(np.array([1.0] * 9 + [-1.0]), np.array([1] * 9 + [2]), 4000, 3)
    assert heavy["p_not_positive"] == pytest.approx(
        0.25, abs=0.03
    )  # only a draw of month 2 twice; rows weigh
    const = be.month_bootstrap(np.full(6, 0.2), np.array([1, 1, 2, 2, 3, 3]), 200, 2)
    assert const["lo"] == pytest.approx(0.2)
    assert const["hi"] == pytest.approx(0.2)
    assert const["p_not_positive"] == 0.0


def test_walk_forward_respects_the_embargo(monkeypatch: pytest.MonkeyPatch) -> None:
    y2021 = be.year_start_ms(2021)
    t = np.array([y2021 - 10 * be.DAY_MS, y2021 - 3 * be.DAY_MS, y2021 + be.DAY_MS, y2021 + 400 * be.DAY_MS])
    t = np.concatenate([t - k * be.DAY_MS for k in (0, 20, 40)]).astype(np.int64)
    y = np.array([0, 1, 0, 1] * 3, dtype=np.int64)
    seen: list[np.ndarray] = []
    real = lab.fit_softmax

    def spy(x: np.ndarray, yy: np.ndarray, k: int, l2: float) -> object:
        seen.append(x[:, 0].copy())
        return real(x, yy, k, l2)

    monkeypatch.setattr(lab, "fit_softmax", spy)
    x = t[:, None].astype(np.float64)
    p, mask = be.walk_forward(t, x, y, 7, years=(2021,))
    assert mask.tolist() == [((tt >= y2021) and (tt < be.year_start_ms(2022))) for tt in t]
    assert np.all(seen[0] + 7 * be.DAY_MS <= y2021)  # the decision 3 days before 2021 is left out
    assert (y2021 - 3 * be.DAY_MS) not in seen[0]
    assert np.all(np.isnan(p[~mask]))


def make_processed(tmp: Path, symbols: dict[str, int], days: int) -> None:
    tmp.mkdir(parents=True, exist_ok=True)
    for s, seed in symbols.items():
        hourly_frame(24 * days, seed=seed).write_parquet(tmp / f"{s}.parquet")


def test_features_and_explore(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    make_processed(proc, {"AUSDT": 1, "BUSDT": 2}, 420)  # 2020-01-01 .. 2021-02-24
    df = be.build_features(["AUSDT", "BUSDT"], proc, 1, window=48)
    assert set(df["bar"].unique()) == {"4h", "1d"}
    a1d = df.filter((pl.col("symbol") == "AUSDT") & (pl.col("bar") == "1d"))
    assert a1d["t_ms"][0] == T0 + 49 * be.DAY_MS  # 49 daily closes, the last ending at day 49
    assert int(np.isnan(a1d["dd_7d"].to_numpy()).sum()) == 7  # the last 7 decisions have no full week
    assert list(df.columns[3 : 3 + len(be.BASE_COLS)]) == list(be.BASE_COLS)
    assert np.all(df["t_ms"].to_numpy() < be.DEV_END_MS)
    assert be.build_features(["AUSDT", "BUSDT"], proc, 2, window=48).equals(df)
    res = be.explore(df, boots=50)
    assert res["symbols"] == 2
    assert set(res["cells"]) == {f"{b} {d}d {f:.0%}" for b in be.BARS for d, f in be.CELLS}
    c = res["cells"]["4h 1d 5%"]
    assert c["decisions"] > 0
    assert set(c["gain_by_year"]) == {"2021"}
    assert c["gain"]["gain"] == pytest.approx(c["baselines"]["log_loss"] - c["both"]["log_loss"])
    assert "4h 7d 10%" in be.compact(res)
    late = df.with_columns(pl.lit(be.DEV_END_MS).alias("t_ms"))
    with pytest.raises(ValueError, match="holdout"):
        be.explore(late, boots=10)


def test_too_short_data_gives_empty_features_and_no_decisions(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    make_processed(proc, {"AUSDT": 1}, 3)
    df = be.build_features(["AUSDT"], proc, 1, window=48)
    assert df.height == 0
    assert df.columns == be.empty_features().columns
    res = be.explore(df, boots=10)
    assert res["symbols"] == 0
    assert all(c["decisions"] == 0 for c in res["cells"].values())
    assert "no out-of-sample decisions" in be.compact(res)
    d = be.detail(df, boots=10)
    assert all(c["decisions"] == 0 for c in d["cells"].values())
    assert "no out-of-sample decisions" in be.compact_detail(d)


@pytest.fixture(scope="module")
def small_features(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    proc = tmp_path_factory.mktemp("proc")
    make_processed(proc, {"AUSDT": 1, "BUSDT": 2}, 420)
    return be.build_features(["AUSDT", "BUSDT"], proc, 1, window=48)


def test_detail(small_features: pl.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(be, "CELLS", ((1, 0.05),))
    monkeypatch.setattr(be, "BARS", {"4h": 4})
    res = be.detail(small_features, boots=40)
    assert res["l2_grid"] == list(be.L2_GRID)
    c = res["cells"]["4h 1d 5%"]
    assert set(c["ridge"]) == {str(x) for x in be.L2_GRID}
    t, y, xb, _, dropped = be.cell_data(small_features, "4h", 1, 0.05)
    assert dropped == c["dropped_not_finite"]
    test = (t >= be.year_start_ms(2021)) & (t < be.year_start_ms(2022))
    assert c["decisions"] == int(test.sum())
    train = t + be.DAY_MS <= be.year_start_ms(2021)
    share = float(np.mean(y[train]))  # the constant forecast is the training event share
    yt = y[test].astype(float)
    want = -np.mean(yt * np.log(share) + (1 - yt) * np.log(1 - share))
    assert c["climatology"]["log_loss"] == pytest.approx(want, rel=1e-4)
    reg = c["ridge"][str(be.L2_GRID[0])]
    assert c["framework_vs_baselines"]["gain"] == pytest.approx(
        reg["baselines"]["log_loss"] - reg["framework"]["log_loss"]
    )
    assert c["baselines_vs_climatology"]["gain"] == pytest.approx(
        c["climatology"]["log_loss"] - reg["baselines"]["log_loss"]
    )
    assert c["framework_vs_climatology"]["gain"] == pytest.approx(
        c["climatology"]["log_loss"] - reg["framework"]["log_loss"]
    )
    for l2, g in c["both_vs_baselines_by_ridge"].items():
        r = c["ridge"][l2]
        assert g["gain"] == pytest.approx(r["baselines"]["log_loss"] - r["both"]["log_loss"])
    p, _ = be.walk_forward(t, xb, y, 1, l2=10.0)
    strong = be._scores(p[test], y[test])
    assert c["ridge"]["10.0"]["baselines"]["log_loss"] == pytest.approx(strong["log_loss"])
    assert c["ridge"]["10.0"]["baselines"]["log_loss"] != c["ridge"]["0.001"]["baselines"]["log_loss"]
    out = be.compact_detail(res)
    assert "framework - statistics" in out
    assert "L2 10" in out
    late = small_features.with_columns(pl.lit(be.DEV_END_MS).alias("t_ms"))
    with pytest.raises(ValueError, match="holdout"):
        be.detail(late, boots=10)


def test_main(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proc = tmp_path / "proc"
    make_processed(proc, {"AUSDT": 3}, 400)
    u = tmp_path / "u.json"
    u.write_text(json.dumps({"symbols": ["AUSDT"]}))
    feats = tmp_path / "i" / "f.parquet"
    assert be.main(["features", str(u), str(proc), str(feats), "--workers", "1", "--window", "48"]) == 0
    assert "windows of 1 symbols" in capsys.readouterr().out
    assert not feats.with_name("f.parquet.part").exists()
    out = tmp_path / "r" / "x.json"
    assert be.main(["explore", str(feats), "--boots", "20", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["symbols"] == 1
    dout = tmp_path / "r" / "d.json"
    assert be.main(["detail", str(feats), "--boots", "20", "--out", str(dout)]) == 0
    assert "l2_grid" in json.loads(dout.read_text())
    assert "framework - statistics" in capsys.readouterr().out
