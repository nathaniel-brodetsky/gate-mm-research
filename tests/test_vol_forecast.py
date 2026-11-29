"""Volatility forecasts: daily RV and maker days by hand, HAR recovers its slopes, losses, screen, CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from mmlab.evaluation.h003 import MAKER_FEE
from mmlab.risk import vol_forecast as vf
from test_h003 import tob, trades

DAY = 86_400


def test_daily_rv_by_hand() -> None:
    book = pl.concat(
        [
            tob([(0.0, 99.0, 101.0, 1.0, 1.0), (DAY + 12 * 3600, 100.0, 102.0, 1.0, 1.0)]),
            tob([(2 * DAY, 100.0, 102.0, 1.0, 1.0)], valid=False),  # day 2: no valid book from its start
        ]
    )
    rv = vf.daily_rv(book, "2026-08-01", "2026-08-04")
    assert rv.shape == (3,)
    assert rv[0] == 0.0  # the first grid point has no mid yet; the other 1,439 changes are 0
    assert rv[1] == pytest.approx(math.log(101 / 100) ** 2)  # one change, at 12:00 of day 1
    assert math.isnan(rv[2])  # the invalid book hides the day
    g = 1_785_542_400 + 2 * DAY
    m = vf.mid_at(book, np.array([g, g + 1], dtype=np.int64))
    assert m[0] == 101.0  # the invalid state is available only from 0.1 s after the day starts
    assert math.isnan(m[1])


def test_daily_rv_counts_a_day_with_a_missing_first_point() -> None:
    book = tob([(-60.0, 99.0, 101.0, 1.0, 1.0), (3600.0, 101.0, 103.0, 1.0, 1.0)])
    rv = vf.daily_rv(book, "2026-08-01", "2026-08-02")
    assert rv[0] == pytest.approx(math.log(102 / 100) ** 2)


def test_daily_maker_by_hand() -> None:
    book = tob([(0.0, 98.0, 102.0, 1.0, 1.0), (3 * DAY, 98.0, 102.0, 1.0, 1.0)])
    tr = trades([(3600.0, 102.0, 1), (3700.0, 98.0, -1), (DAY + 3600.0, 102.0, 1)])
    vol, pnl = vf.daily_maker(tr, book, "2026-08-01", "2026-08-04")
    assert vol.tolist() == [200.0, 102.0, 0.0]
    assert pnl[0] == pytest.approx(102 * (0.02 - MAKER_FEE) + 98 * (0.02 - MAKER_FEE))
    assert pnl[2] == 0.0


def test_features_and_simple_forecasts() -> None:
    rv = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0])
    lag, w5, w22 = vf.features(rv, 7)
    assert lag == pytest.approx(math.log(7.0))
    assert w5 == pytest.approx(math.log((4 + 5 + 6 + 7) / 4))  # the NaN day is skipped
    assert w22 == pytest.approx(math.log((1 + 2 + 4 + 5 + 6 + 7) / 6))
    assert all(math.isnan(v) for v in vf.features(rv, 0))
    assert math.isnan(vf.forecast("yesterday", rv, 3))  # yesterday unknown
    assert vf.forecast("yesterday", rv, 4) == 4.0
    assert vf.forecast("week", rv, 7) == pytest.approx((1 + 2 + 4 + 5 + 6 + 7) / 6)
    assert math.isnan(vf.forecast("har", rv, 7, None, "P"))


def test_fit_har_recovers_the_slopes() -> None:
    rng = np.random.default_rng(1)
    beta = np.array([0.4, 0.3, 0.2])
    panel = {}
    for p, level in (("A", -10.0), ("B", -7.0)):
        logrv = np.full(400, level)
        for d in range(22, 400):
            x = [
                logrv[d - 1],
                np.log(np.mean(np.exp(logrv[d - 5 : d]))),
                np.log(np.mean(np.exp(logrv[d - 22 : d]))),
            ]
            logrv[d] = level * (1 - beta.sum()) + beta @ x + rng.normal(0, 0.3)
        panel[p] = np.exp(logrv)
    har = vf.fit_har(panel, range(30, 400))
    assert har["beta"] == pytest.approx(beta, abs=0.12)
    assert har["s2"] == pytest.approx(0.09, rel=0.2)
    hand = {"beta": [0.5, 0.25, 0.25], "means": {"A": [-9.0, -9.5, -9.0, -8.5]}, "s2": 0.2}
    xh = np.array(vf.features(panel["A"], 300))
    expect = math.exp(-9.0 + float(np.dot([0.5, 0.25, 0.25], xh - np.array([-9.5, -9.0, -8.5]))) + 0.1)
    assert vf.forecast("har", panel["A"], 300, hand, "A") == pytest.approx(expect)
    assert math.isnan(vf.forecast("har", panel["A"], 300, hand, "B"))
    f = vf.forecast("har", panel["A"], 300, har, "A")
    assert f > 0
    assert abs(math.log(f) - math.log(panel["A"][300])) < 1.5


def test_qlike_auc_pause() -> None:
    rv = np.array([1.0, 2.0, 4.0, np.nan])
    assert vf.qlike(rv, rv) == pytest.approx(0.0)
    assert vf.qlike(rv, 2 * rv) == pytest.approx(0.5 - math.log(0.5) - 1)
    assert vf.qlike(rv, np.full(4, np.nan)) is None
    s = np.array([0.1, 0.4, 0.35, 0.8, np.nan])
    y = np.array([False, False, True, True, True])
    assert vf.auc(s, y) == pytest.approx(0.75)
    assert vf.auc(s, np.zeros(5, dtype=bool)) is None
    vol, pnl = np.array([1.0, 1.0, 2.0]), np.array([0.01, -0.03, 0.02])
    assert vf.pause_gain(vol, pnl, np.array([False, True, False])) == pytest.approx(0.03 / 3 - 0.0 / 4)
    assert vf.pause_gain(vol, pnl, np.ones(3, dtype=bool)) is None


def _pair(qh: float, qy: float, qw: float, gh: float, gy: float) -> dict[str, Any]:
    def m(q: float, g: float) -> dict[str, Any]:
        return {"qlike": q, "auc_heavy": 0.6, "pause_gain_bp": g, "paused_days": 3}

    return {"har": m(qh, gh), "yesterday": m(qy, gy), "week": m(qw, 0.0), "ex_post": {"pause_gain_bp": 3.0}}


def test_screen_and_the_rule() -> None:
    better = {f"P{i}": _pair(0.5, 1.0, 0.8, 2.0, 0.2) for i in range(10)}
    d = vf.screen(better, boots=500)["decision"]
    assert d["baseline"] == "week"  # lower median QLIKE than yesterday
    assert d["median_ratio"] == pytest.approx(0.625)
    assert d["interval"][1] < 1
    assert d["har_beats_simple"] is True
    assert d["extra_pause_gain_bp"] == pytest.approx(2.0)  # against week's 0
    assert d["worth_to_a_maker"] is True
    small = {f"P{i}": _pair(0.5, 1.0, 0.8, 0.5, 0.2) for i in range(10)}
    assert vf.screen(small, boots=500)["decision"]["worth_to_a_maker"] is False
    mixed = {f"P{i}": _pair(0.4 if i < 5 else 0.96, 1.0, 0.8, 5.0, 0.2) for i in range(10)}
    m = vf.screen(mixed, boots=2000)["decision"]
    assert m["median_ratio"] < 1  # half the pairs at 0.5, half at 1.2
    assert m["interval"][1] >= 1
    assert m["har_beats_simple"] is False
    worse = {f"P{i}": _pair(0.9, 1.0, 0.8, 5.0, 0.2) for i in range(10)}
    assert vf.screen(worse, boots=500)["decision"]["har_beats_simple"] is False


def _dataset(root: Path, n_days: int = 92) -> Path:
    ds = root / "ds"
    for sub in ("tob", "trades"):
        (ds / sub).mkdir(parents=True)
    rng = np.random.default_rng(3)
    for name in ("A_USDT", "B_USDT"):
        vol = np.exp(np.cumsum(rng.normal(0, 0.3, n_days)) - 6)  # persistent daily volatility
        rows, mid = [], 100.0
        for d in range(n_days):
            for k in range(0, DAY, 600):  # a book every 10 minutes
                mid *= math.exp(rng.normal(0, vol[d]))
                rows.append((float(d * DAY + k), mid * 0.999, mid * 1.001, 1.0, 1.0))
        tob(rows).write_parquet(ds / "tob" / f"{name}.parquet")
        trd = [
            (float(d * DAY + 3600 * h + 30), 100.0, 1 if h % 2 else -1)
            for d in range(n_days)
            for h in range(1, 23, 3)
        ]
        trades(trd).write_parquet(ds / "trades" / f"{name}.parquet")
    return ds


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ds = _dataset(tmp_path)
    uni = tmp_path / "u.json"
    uni.write_text(json.dumps({"research": {"0": ["A_USDT", "B_USDT", "NONE_USDT"]}, "holdout": {}}))
    out = tmp_path / "r" / "vf.json"
    assert vf.main([str(ds), "--universe", str(uni), "--workers", "1", "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    assert doc["missing"] == ["NONE_USDT"]
    assert doc["test"] == ["2026-10-01", "2026-10-31"]
    assert doc["pairs"]["A_USDT"]["test_days"] == 31
    assert len(doc["har"]["beta"]) == 3
    assert doc["screen"]["har"]["qlike"] is not None
    assert "decision" in doc["screen"]
    text = capsys.readouterr().out
    assert "HAR slopes" in text
    assert "decision: HAR /" in text
    assert vf.main([str(ds), "--universe", str(uni), "--end", "2026-11-02", "--out", str(out)]) == 2


def test_evaluate_marks_the_worst_days_as_heavy() -> None:
    n = 92
    rng = np.random.default_rng(5)
    days = {}
    for p in ("A", "B"):
        pnl = rng.normal(0, 1.0, n)
        pnl[[70, 75, 80]] = -50.0  # three of October's days are the worst
        days[p] = {"rv": np.exp(rng.normal(-8, 0.5, n)).tolist(), "vol": [100.0] * n, "pnl": pnl.tolist()}
    res = vf.evaluate(days, "2026-08-01", "2026-08-23", "2026-10-01")
    a = res["pairs"]["A"]
    assert a["test_days"] == 31
    assert 3 <= a["heavy_test_days"] <= 10  # 10% of 92 days: the three planted ones and a few more
    assert all(m in a for m in (*vf.MODELS, "ex_post"))
    days["A"]["rv"][79] = 0.0  # yesterday's forecast of day 80 is 0: no model is scored on day 80
    days["A"]["rv"][85] = float("nan")  # day 85 has no RV
    res2 = vf.evaluate(days, "2026-08-01", "2026-08-23", "2026-10-01")
    again = res2["pairs"]["A"]
    assert again["qlike_days"] == 31 - 3  # day 80, day 85 and day 86 (yesterday unknown)
    rv = np.array(days["A"]["rv"])
    fs = {m: np.array([vf.forecast(m, rv, d, res2["har"], "A") for d in range(61, 92)]) for m in vf.MODELS}
    common = np.isfinite(rv[61:])
    for f in fs.values():
        common &= np.isfinite(f) & (f > 0)
    assert again["week"]["qlike"] == pytest.approx(vf.qlike(rv[61:][common], fs["week"][common]))
