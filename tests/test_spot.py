from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from mmlab.mftda import sources as so
from mmlab.mftda import spot as sp

W = 64
P0 = sp.PERIOD[0]


def times(n: int, start: int = P0 - so.STEP_MS) -> np.ndarray:
    return start + so.STEP_MS * np.arange(n, dtype=np.int64)


def test_period() -> None:
    assert np.datetime64(sp.PERIOD[0], "ms") == np.datetime64("2018-06-01T00:00")
    assert np.datetime64(sp.PERIOD[1], "ms") == np.datetime64("2020-01-01T00:00")
    full = times((sp.PERIOD[1] - sp.PERIOD[0]) // so.STEP_MS + 1)
    assert sp.whole_windows(full) == list(range(10))


def test_whole_windows_and_breaks() -> None:
    period = (P0, P0 + so.STEP_MS * (1 + 4 * W))
    t = times(4 * W + 2)
    assert sp.whole_windows(t, period, W) == [0, 1, 2, 3]
    gap = np.delete(t, [W + 10, W + 11])  # two bars missing inside the second window
    assert sp.whole_windows(gap, period, W) == [0, 2, 3]
    assert sp.breaks(gap) == [(int(t[W + 9]), 2)]
    assert sp.breaks(t) == []
    late = t[2:]  # the bar before the first window is missing: its first return cannot be made
    assert sp.whole_windows(late, period, W) == [1, 2, 3]
    assert sp.whole_windows(t[: 2 * W], period, W) == [0]
    r = np.ones(len(t))
    ok = np.r_[False, np.ones(len(t) - 1, dtype=bool)]
    assert sorted(so.window_starts(t, ok, r, period, W)) == sp.whole_windows(t, period, W)  # the same grid


def test_report_and_main(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sp, "PERIOD", (P0, P0 + so.STEP_MS * (1 + 3 * W)))
    data = tmp_path / "d"
    data.mkdir()
    t = times(3 * W + 2)
    pl.DataFrame({"open_time": t, "close": np.ones(len(t))}).write_parquet(data / "AUSDT.parquet")
    cut = np.delete(t, [5])
    pl.DataFrame({"open_time": cut, "close": np.ones(len(cut))}).write_parquet(data / "BUSDT.parquet")
    out = tmp_path / "w.csv"
    assert sp.main(["windows", str(data), "--window", str(W), "--out", str(out)]) == 0
    assert out.read_text().splitlines() == [
        "symbol,bars,breaks,missing_bars,whole_windows",
        f"AUSDT,{3 * W + 1},0,0,0 1 2",
        f"BUSDT,{3 * W},1,1,1 2",
    ]
    printed = capsys.readouterr().out
    assert "symbols whole per calendar window: 0: 1, 1: 2, 2: 2" in printed
    assert "at least 6 whole symbols: 0 of 3" in printed
    assert "whole windows in all: 5" in printed
    bad = np.r_[t[:3], t[2], t[3:]]
    pl.DataFrame({"open_time": bad, "close": np.ones(len(bad))}).write_parquet(data / "CUSDT.parquet")
    with pytest.raises(ValueError, match="strictly increasing"):
        sp.report(sorted(data.glob("*.parquet")), sp.PERIOD, W)
    with pytest.raises(SystemExit, match="no parquet"):
        sp.main(["windows", str(tmp_path / "none"), "--out", str(out)])


def interval(lo: float, hi: float) -> dict[str, float]:
    return {"median": (lo + hi) / 2, "lo": lo, "hi": hi}


def good() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    src = {
        "medians": {"gauss": 0.19},
        "differences": {
            "temporal": interval(0.05, 0.15),
            "nonlinear": interval(0.05, 0.15),
            "tails": interval(0.2, 0.3),
            "order_minus_distribution": interval(-0.3, -0.1),
        },
    }
    fac = {
        "F2_own_above_noise": 0.7,
        "F1_factor_minus_own": interval(-0.01, 0.03),
        "median_abs_correlation": 0.2,
    }
    act = {"A1_own_minus_after": interval(0.02, 0.05), "A2_after_above_noise": 0.4, "removed_fraction": 0.4}
    return src, fac, act


def test_score() -> None:
    src, fac, act = good()
    s = sp.score(src, fac, act, True, True)
    assert all(s["predictions"][f"P{i}"] is True for i in range(1, 12))
    assert s["verdict"] == "confirmed on spot"
    assert s["not_scored"] == {}

    src["medians"]["gauss"] = 0.24  # P1: outside 0.16 to 0.23
    src["differences"]["order_minus_distribution"] = interval(-0.1, 0.01)  # P5: the interval reaches 0
    s = sp.score(src, fac, act, True, True)
    assert s["predictions"]["P1"] is False
    assert s["predictions"]["P5"] is False
    assert s["verdict"] == "not confirmed: P1, P5 failed"

    src, fac, act = good()
    fac["F1_factor_minus_own"] = interval(0.05, 0.07)  # P7 and P11 are reported beside, not in the verdict
    act["removed_fraction"] = None
    s = sp.score(src, fac, act, True, True)
    assert s["predictions"]["P7"] is False
    assert s["predictions"]["P11"] is False
    assert s["verdict"] == "confirmed on spot"

    s = sp.score(src, None, None, True, True)  # too few calendar windows
    assert [s["predictions"][f"P{i}"] for i in range(6, 12)] == [None] * 6
    assert s["verdict"] == "not settled: P6, P8, P9, P10 not scored"
    assert "too few" in s["not_scored"]["P6"]
    s = sp.score(src, fac, act, True, False)  # the activity planted check failed
    assert s["predictions"]["P6"] is True
    assert s["predictions"]["P9"] is None
    assert "planted" in s["not_scored"]["P10"]
    act["A2_after_above_noise"] = 0.05
    assert sp.score(src, fac, act, True, True)["verdict"] == "not confirmed: P10 failed"


def test_confirm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    w, n = 1024, 4
    period = (P0, P0 + so.STEP_MS * (1 + n * w))
    monkeypatch.setattr(sp, "PERIOD", period)
    monkeypatch.setattr(so, "WEEK_SLOTS", 4)
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(3)
    common = rng.standard_normal(n * w + 40)
    for i in range(7):
        r = common + rng.standard_normal(len(common))
        t = (
            P0 - 20 * so.STEP_MS + so.STEP_MS * np.arange(len(r) + 1, dtype=np.int64)
        )  # bars before the period too
        close = 100 * np.exp(np.r_[0.0, np.cumsum(0.001 * r)])
        keep = np.ones(len(t), dtype=bool)
        if i == 0:
            keep[20 + w + 50] = False  # one symbol misses a bar of the second window
        pl.DataFrame({"open_time": t[keep], "close": close[keep]}).write_parquet(data / f"S{i}USDT.parquet")
    real = json.loads(Path("results/mftda/calibration.json").read_text())
    real["config"]["window"] = w
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({k: real[k] for k in ("config", "table", "curve")}))

    series, starts = sp.load(data / "S0USDT.parquet", period, w)
    assert sorted(starts) == [0, 2, 3]
    assert len(series) == n * w
    single, market = sp.tasks(sorted(data.glob("*.parquet")), period, w, 1)
    assert len(single) == 7 * n - 1
    assert [m[1] for m in market] == [0, 1, 2, 3]
    assert [len(m[2]) for m in market] == [7, 6, 7, 7]
    assert "S0USDT" not in market[1][2]

    out = tmp_path / "res.json"
    args = ["confirm", str(data), "--calibration", str(cal), "--window", str(w), "--planted-windows", "2"]
    assert sp.main([*args, "--boots", "50", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["sources"]["windows"] == 27
    assert res["sources"]["calendar_windows"] == 4
    assert res["config"]["market_windows"] == 4
    assert res["factor"]["calendar_windows"] == 4
    assert len(res["rows"]) == 27
    assert len(res["factor_windows"]) == 4 == len(res["activity_windows"])
    assert set(res["score"]["predictions"]) == {f"P{i}" for i in range(1, 12)}
    # Gaussian noise with one common part: no width of its own, so the picture is not confirmed on it
    assert res["score"]["predictions"]["P4"] is False
    assert res["score"]["verdict"].startswith(("not confirmed", "not settled"))
    assert "verdict:" in capsys.readouterr().out

    monkeypatch.setattr(sp, "MIN_CALENDAR", 5)  # fewer calendar windows than the rule asks for
    assert sp.main([*args, "--boots", "50"]) == 0
    assert "too few calendar windows" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="calibration is for windows"):
        sp.main(["confirm", str(data), "--calibration", str(cal), "--window", "512"])
