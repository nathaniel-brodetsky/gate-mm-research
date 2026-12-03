from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mmlab.mftda import binance_explore as be
from mmlab.mftda import binance_targets as bt

sys.path.insert(0, str(Path(__file__).parent))
from test_binance_explore import T0, hourly_frame, make_processed

H, D = bt.HOUR_MS, bt.DAY_MS


def test_daily_panel() -> None:
    h = hourly_frame(24 * 3, seed=4, drop=[24 + 5])
    p = bt.daily(h)
    assert p["day"].tolist() == [T0, T0 + D, T0 + 2 * D]
    c = np.log(h["close"].to_numpy())
    t = h["open_time"].to_numpy()
    assert math.isnan(p["rv"][0])  # 23 returns: the first hour has no hour before it
    assert math.isnan(p["rv"][1])  # an hour is missing
    third = (t >= T0 + 2 * D) & (t < T0 + 3 * D)
    i = np.flatnonzero(third)
    r = c[i] - c[i - 1]
    assert p["rv"][2] == pytest.approx(float(np.sum(r * r)))
    assert p["close"][2] == pytest.approx(h["close"][-1])
    assert p["close"][0] == pytest.approx(h["close"][23])
    assert math.isnan(p["close"][1]) is False  # the day's last hour is there
    assert bt.daily(h.head(1))["rv"].shape == (0,)


def panel(n_days: int, rv: float = 1e-4, holes: tuple[int, ...] = ()) -> dict[str, np.ndarray]:
    v = np.full(n_days, rv)
    v[list(holes)] = np.nan
    return {"day": T0 + D * np.arange(n_days, dtype=np.int64), "rv": v, "close": np.ones(n_days)}


def test_har_rows() -> None:
    p = panel(40)
    p["rv"] = 1e-4 * (1 + np.arange(40) / 10)
    times = np.array([T0 + 22 * D, T0 + 21 * D, T0 + 33 * D, T0 + 34 * D], dtype=np.int64)
    x, y = bt.har_rows(p, times)
    rv = p["rv"]
    assert x[0] == pytest.approx([math.log(rv[21]), math.log(rv[17:22].mean()), math.log(rv[0:22].mean())])
    assert y[0] == pytest.approx(rv[22:29].sum())
    assert np.isnan(x[1]).all()  # only 21 days of history
    assert np.isfinite(y[2])  # days 33..39
    assert np.isnan(y[3])  # day 40 does not exist
    holey = panel(40, holes=(25,))
    assert np.isnan(bt.har_rows(holey, times[:1])[1][0])
    assert np.isnan(bt.har_rows(p, times[:1], end_ms=T0 + 28 * D)[1][0])  # the horizon reaches end_ms
    assert np.isfinite(bt.har_rows(p, times[:1], end_ms=T0 + 29 * D)[1][0])


def test_ridge_and_qlike() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 2))
    y = 1.0 + 2.0 * x[:, 0] - x[:, 1] + rng.normal(0, 0.1, 500)
    m = bt.fit_ridge(x, y, 0.0)
    np.testing.assert_allclose(
        bt.predict_ridge(m, x),
        np.column_stack([np.ones(500), x])
        @ np.linalg.lstsq(np.column_stack([np.ones(500), x]), y, rcond=None)[0],
        atol=1e-9,
    )
    assert m[3] == pytest.approx(0.01, rel=0.2)
    flat = bt.fit_ridge(x, y, 1e6)
    np.testing.assert_allclose(bt.predict_ridge(flat, x), y.mean(), atol=1e-3)  # the intercept is not shrunk
    ridge = bt.fit_ridge(x, y, 0.3)  # the augmented least squares equals the normal equations
    z = np.column_stack([np.ones(500), (x - x.mean(0)) / x.std(0)])
    pen = 0.3 * 500 * np.eye(3)
    pen[0, 0] = 0.0
    np.testing.assert_allclose(ridge[2], np.linalg.solve(z.T @ z + pen, z.T @ y), atol=1e-10)
    bad = np.column_stack([x, np.zeros(500), x[:, 0]])  # a constant and a duplicated column
    for lam in (0.0, 0.1):
        m2 = bt.fit_ridge(bad, y, lam)  # no singular system
        assert np.all(np.isfinite(m2[2]))
    np.testing.assert_allclose(
        bt.predict_ridge(bt.fit_ridge(bad, y, 0.0), bad), bt.predict_ridge(m, x), atol=1e-8
    )
    assert bt.qlike(np.array([2.0]), np.array([2.0]))[0] == pytest.approx(0.0)
    assert bt.qlike(np.array([1.0]), np.array([2.0]))[0] == pytest.approx(0.5 - math.log(0.5) - 1)


def test_walk_forward_var() -> None:
    y2021 = be.year_start_ms(2021)
    t = np.concatenate([y2021 - D * np.arange(40, 0, -1), y2021 + D * np.arange(10)]).astype(np.int64)
    x = np.arange(len(t), dtype=float)[:, None]
    logy = 0.5 * x[:, 0]
    logy[34:40] = 100.0  # the last 6 days before 2021: their horizon reaches into 2021
    f = bt.walk_forward_var(t, x, logy, 0.0, years=(2021,))
    assert np.isnan(f[:40]).all()
    np.testing.assert_allclose(np.log(f[40:]), 0.5 * x[40:, 0], atol=1e-6)  # exact fit without them: s2 = 0
    noisy = 0.5 * x[:, 0] + np.random.default_rng(0).normal(0, 0.3, len(t))
    g = bt.walk_forward_var(t, x, noisy, 0.0, years=(2021,))
    m = bt.fit_ridge(x[:34], noisy[:34], 0.0)
    np.testing.assert_allclose(g[40:], np.exp(bt.predict_ridge(m, x[40:]) + m[3] / 2))  # lognormal mean


def test_drawdown_performance_portfolio() -> None:
    assert bt.max_drawdown(np.array([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
    assert bt.max_drawdown(np.array([-0.2, 0.1])) == pytest.approx(-0.2)
    assert bt.max_drawdown(np.array([0.1, 0.1])) == 0.0
    r = np.array([0.01, -0.02, 0.03])
    perf = bt.performance(r, np.array([1.0, 0.5, 0.0]))
    assert perf["sharpe"] == pytest.approx(r.mean() / r.std() * math.sqrt(365))
    assert perf["annual_return"] == pytest.approx(r.mean() * 365)
    assert perf["exposure"] == pytest.approx(0.5)
    pos = np.array([[1.0, 1.0], [1.0, np.nan], [0.0, 1.0]])
    ret = np.array([[0.1, -0.1], [0.2, 0.5], [0.3, 0.1]])
    net, expo = bt.portfolio(pos, ret, cost=0.01)
    # day 1: weights 0.5/0.5 bought (turnover 1); day 2: 1.0/0 (turnover 1); day 3: 0/0.5 (turnover 1.5)
    np.testing.assert_allclose(net, [0.0 - 0.01, 0.2 - 0.01, 0.05 - 0.015])
    np.testing.assert_allclose(expo, [1.0, 1.0, 0.5])


def test_cash_share_and_masks() -> None:
    days = T0 + D * np.arange(800, dtype=np.int64)  # 2020-01-01 .. 2022-03
    rng = np.random.default_rng(3)
    da = rng.uniform(0, 1, (800, 2))
    vol = rng.uniform(0, 1, (800, 2))
    g = {"days": days, "da": da, "vol": vol}
    chaos, volf = bt.flat_masks(g, "q80")
    y21 = (days >= be.year_start_ms(2021)) & (days < be.year_start_ms(2022))
    thr = np.quantile(da[days < be.year_start_ms(2021), 0], 0.8)
    np.testing.assert_array_equal(chaos[y21, 0], da[y21, 0] > thr)
    vthr = np.quantile(vol[days < be.year_start_ms(2021), 1], 0.8)
    np.testing.assert_array_equal(volf[y21, 1], vol[y21, 1] > vthr)
    assert not chaos[days < be.year_start_ms(2021)].any()  # no test-year cash before 2021
    pdf, vpdf = bt.flat_masks(g, "pdf")
    np.testing.assert_array_equal(pdf[y21, 0], da[y21, 0] > 0.85)
    share = np.mean(da[days < be.year_start_ms(2021), 0] > 0.85)
    vt = np.quantile(vol[days < be.year_start_ms(2021), 0], 1 - share)
    np.testing.assert_array_equal(vpdf[y21, 0], vol[y21, 0] > vt)
    g["da"] = np.where(da > 0.5, 0.5, da)  # never above 0.85: no cash for either filter
    none, vnone = bt.flat_masks(g, "pdf")
    assert not none.any()
    assert not vnone.any()
    cash = np.array([[True, False], [False, False], [True, True]])
    pos = np.array([[1.0, 0.0], [1.0, 1.0], [np.nan, 1.0]])
    np.testing.assert_allclose(bt._cash_share(cash, pos), [0.5, 0.5])


def test_block_bootstrap() -> None:
    rng = np.random.default_rng(2)
    a = rng.normal(0.001, 0.02, 400)
    months = np.repeat(np.arange(13), 31)[:400]
    same = bt.block_bootstrap(a, a, months, 50, 1)
    assert same["sharpe"] == {"diff": 0.0, "lo": 0.0, "hi": 0.0}
    b = a * 0.5
    res = bt.block_bootstrap(a, b, months, 200, 1)
    assert res["max_drawdown"]["diff"] == pytest.approx(bt.max_drawdown(a) - bt.max_drawdown(b))
    assert res["max_drawdown"]["lo"] <= res["max_drawdown"]["diff"] <= res["max_drawdown"]["hi"]
    assert res["sharpe"]["diff"] == pytest.approx(0.0, abs=1e-12)  # scaling keeps the Sharpe ratio


@pytest.fixture(scope="module")
def small(tmp_path_factory: pytest.TempPathFactory) -> tuple[pl.DataFrame, Path]:
    proc = tmp_path_factory.mktemp("proc")
    make_processed(proc, {"AUSDT": 1, "BUSDT": 2}, 640)  # 2020-01-01 .. 2021-10
    return be.build_features(["AUSDT", "BUSDT"], proc, 1, window=48), proc


def test_vol_target(small: tuple[pl.DataFrame, Path]) -> None:
    df, proc = small
    res = bt.vol_target(df, proc, boots=30)
    c = res["bars"]["4h"]
    assert c["decisions"] > 100
    assert set(c["qlike"]) == {str(x) for x in bt.RIDGES}
    for name, a, b in bt.GAINS:
        ba, bb = c["best_ridge"][a], c["best_ridge"][b]
        assert c[name]["gain"] == pytest.approx(c["qlike"][str(ba)][a] - c["qlike"][str(bb)][b])
        assert c["qlike"][str(ba)][a] == min(c["qlike"][str(lam)][a] for lam in bt.RIDGES)
    t, xh, xb, xf, _ = bt.vol_rows(df, proc, "4h")
    assert np.all(np.diff(t) >= 0)
    assert xh.shape[1] == 3
    assert xb.shape[1] == 13
    assert xf.shape[1] == 16
    assert np.all(t + 7 * D <= be.DEV_END_MS)
    assert "framework_over_har" in bt.compact_vol(res)


def test_filter_target(small: tuple[pl.DataFrame, Path]) -> None:
    df, proc = small
    res = bt.filter_target(df, proc, draws=5, boots=20)
    c = res["bars"]["4h"]
    assert c["days"] > 200
    for base in ("hold", "trend"):
        for rule in ("pdf", "q80", "q90"):
            r = c[base][rule]
            assert 0.0 <= r["chaos_sharpe_rank_among_random"] <= 1.0
            diff = r["chaos"]["sharpe"] - r["vol"]["sharpe"]
            assert r["chaos_minus_vol"]["sharpe"]["diff"] == pytest.approx(diff, abs=1e-9)
            assert r["chaos"]["exposure"] <= c[base]["none"]["exposure"] + 1e-12
    assert c["hold"]["none"]["exposure"] == pytest.approx(1.0)
    assert c["trend"]["none"]["exposure"] < 1.0
    g = bt.filter_grids(df, proc, "4h")
    i = int(np.searchsorted(g["days"], be.year_start_ms(2021) + 10 * D))
    h = be.hourly(proc / "AUSDT.parquet")
    close = h["close"].to_numpy()
    tt = h["open_time"].to_numpy()
    d = int(g["days"][i])
    c0, c1 = close[tt == d - H][0], close[tt == d + D - H][0]
    assert g["ret"][i, 0] == pytest.approx(c1 / c0 - 1)  # the day after the decision
    closes = {int(x): c for x, c in zip(tt, close, strict=True)}
    checked = 0
    for k in range(len(g["days"])):  # the trend uses only closes up to the decision
        if np.isnan(g["trend"][k, 0]):
            continue
        dk = int(g["days"][k])
        past = np.array([closes[dk - H - j * D] for j in range(bt.SMA_DAYS)])
        assert g["trend"][k, 0] == float(past[0] > past.mean())
        checked += 1
    assert checked > 200
    row = df.filter((pl.col("symbol") == "AUSDT") & (pl.col("bar") == "4h") & (pl.col("t_ms") == d))
    assert g["da"][i, 0] == pytest.approx(row[bt.DA][0])
    d0 = c["diagnostics"]
    assert d0["windows"] > 0
    assert -1.0 <= d0["spearman_with_vol_pooled"] <= 1.0
    out = bt.compact_filter(res)
    assert "chaos - vol" in out
    assert "rotated median" in out
    for base in ("hold", "trend"):
        assert 0.0 <= c[base]["q80"]["chaos_sharpe_rank_among_rotated"] <= 1.0


def test_rotate_keeps_spells_and_share() -> None:
    rng = np.random.default_rng(0)
    cash = np.zeros((30, 2), dtype=bool)
    cash[5:9, 0] = True
    cash[20:22, 1] = True
    seen = set()
    for _ in range(20):
        r = bt.rotate(cash, rng)
        assert r.sum(axis=0).tolist() == [4, 2]
        col = np.flatnonzero(r[:, 0])
        assert len(col) == 4
        inside = set(col.tolist())
        assert sum((c + 1) % 30 in inside for c in inside) == 3  # one spell of 4 days (circularly)
        seen.add(int(col[0]))
    assert len(seen) > 5  # the spells move


def test_terciles() -> None:
    r = np.concatenate([np.arange(90.0), 10 * np.arange(90.0)])
    sym = np.repeat([0, 1], 90)
    train = np.tile(np.arange(90) < 60, 2)
    y = bt.terciles(r, sym, train)
    assert np.bincount(y[:60]).tolist() == [20, 20, 20]  # balanced on each symbol's own training rows
    assert np.bincount(y[90:150]).tolist() == [20, 20, 20]
    assert np.all(y[60:90] == 2)  # later rows above the training range
    few = bt.terciles(r, sym, np.tile(np.arange(90) < 30, 2))
    assert np.all(few == -1)  # fewer than 60 training rows


def test_direction_target(small: tuple[pl.DataFrame, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    df, proc = small
    monkeypatch.setattr(bt, "MIN_TRAIN_PER_SYMBOL", 30)
    t, sym, xb, _, r = bt.direction_rows(df, proc, "1d", 7)
    assert set(np.unique(sym)) == {0, 1}
    h = be.hourly(proc / "AUSDT.parquet")
    close = dict(zip(h["open_time"].to_numpy().tolist(), h["close"].to_numpy(), strict=True))
    j = int(np.flatnonzero(sym == 0)[10])
    d = int(t[j])
    assert r[j] == pytest.approx(math.log(close[d + 7 * D - H] / close[d - H]))  # decision close to 7 days on
    assert np.all(t + 7 * D <= be.DEV_END_MS)
    res = bt.direction_target(df, proc, boots=20)
    c = res["cells"]["1d 1d"]
    assert c["decisions"] > 50
    assert sum(c["class_shares"]) == c["decisions"]
    for m in bt.DIRECTION_MODELS:
        best = c["ridge"][str(c["best_ridge"][m])][m]
        assert best["log_loss"] == min(c["ridge"][str(lam)][m]["log_loss"] for lam in be.L2_GRID)
        assert c[f"{m}_accuracy_over_chance"]["gain"] == pytest.approx(best["accuracy"] - 1 / 3)
    acc = {m: c["ridge"][str(c["best_ridge"][m])][m]["accuracy"] for m in bt.DIRECTION_MODELS}
    assert c["framework_minus_stats_accuracy"]["gain"] == pytest.approx(acc["framework"] - acc["stats"])
    assert c["constant"]["log_loss"] == pytest.approx(
        math.log(3), abs=0.05
    )  # training shares are about a third each
    assert "target 7" in bt.compact_direction(res)
    p, labels = bt.walk_forward_direction(t, sym, xb, r, 7, 0.1, years=(2021,))
    test = labels >= 0
    assert np.all(t[test] >= be.year_start_ms(2021))
    np.testing.assert_allclose(p[test].sum(axis=1), 1.0)
    train = t + 7 * D <= be.year_start_ms(2021)
    want = bt.terciles(r, sym, train)
    np.testing.assert_array_equal(labels[test], want[test])  # labels cut at the training terciles


def test_main(small: tuple[pl.DataFrame, Path], tmp_path: Path) -> None:
    df, proc = small
    feats = tmp_path / "f.parquet"
    df.write_parquet(feats)
    out = tmp_path / "v.json"
    assert bt.main(["vol", str(feats), str(proc), "--boots", "10", "--out", str(out)]) == 0
    assert "bars" in json.loads(out.read_text())
    out2 = tmp_path / "f.json"
    assert (
        bt.main(["filter", str(feats), str(proc), "--boots", "10", "--draws", "3", "--out", str(out2)]) == 0
    )
    assert json.loads(out2.read_text())["cost"] == bt.COST
    out3 = tmp_path / "d.json"
    assert bt.main(["direction", str(feats), str(proc), "--boots", "10", "--out", str(out3)]) == 0
    assert "cells" in json.loads(out3.read_text())
    late = tmp_path / "late.parquet"
    df.with_columns(pl.lit(be.DEV_END_MS).alias("t_ms")).write_parquet(late)
    with pytest.raises(SystemExit, match="holdout"):
        bt.main(["vol", str(late), str(proc)])
