from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from mmlab.mftda import cascades as ca
from mmlab.mftda import intraday as it
from mmlab.mftda import sources as so

T0 = 1577836800000  # 2020-01-01T00:00Z
W = 1024


def write(path: Path, r: NDArray[np.float64], drop: slice | None = None) -> None:
    """A 5-minute file whose returns from the second bar on are r."""
    t = T0 + so.STEP_MS * np.arange(len(r) + 1, dtype=np.int64)
    close = 100 * np.exp(np.r_[0.0, np.cumsum(0.001 * r)])
    if drop is not None:
        keep = np.ones(len(t), dtype=bool)
        keep[drop] = False
        t, close = t[keep], close[keep]
    pl.DataFrame({"open_time": t, "close": close}).write_parquet(path)


@pytest.fixture
def short_periods(monkeypatch: pytest.MonkeyPatch) -> dict[str, tuple[int, int]]:
    mid = T0 + so.STEP_MS * (1 + 6 * W)
    periods = {"explore": (T0, mid), "confirm": (mid, mid + so.STEP_MS * (1 + 3 * W))}
    monkeypatch.setattr(so, "PERIODS", periods)
    return periods


def test_gaussianise() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_t(3, 4096)
    g = so.gaussianise(x)
    assert np.array_equal(np.argsort(g), np.argsort(x))
    assert float(np.mean(g)) == pytest.approx(0.0, abs=1e-12)
    assert float(np.std(g)) == pytest.approx(1.0, abs=0.01)
    np.testing.assert_allclose(so.gaussianise(x**3), g)
    np.testing.assert_allclose(so.gaussianise(np.zeros(4)), so.gaussianise(np.arange(4.0)))


def test_week_slot_and_rhythm() -> None:
    n = 3 * so.WEEK_SLOTS
    t = T0 + so.STEP_MS * np.arange(n, dtype=np.int64)
    assert so.week_slot(np.array([0, so.STEP_MS, so.STEP_MS * so.WEEK_SLOTS], dtype=np.int64)).tolist() == [
        0,
        1,
        0,
    ]
    size = (1.0 + (so.week_slot(t) % 5)).astype(np.float64)
    r = np.asarray(size * np.where(np.arange(n) % 2 == 0, 1.0, -1.0), dtype=np.float64)
    ok = np.ones(n, dtype=bool)
    np.testing.assert_allclose(so.rhythm(t, r, ok, int(t[-1]) + 1)[so.week_slot(t)], size)
    r2 = r.copy()
    r2[2 * so.WEEK_SLOTS :] *= 10.0  # the third week is not read
    np.testing.assert_allclose(
        so.rhythm(t, r2, ok, int(t[2 * so.WEEK_SLOTS])), so.rhythm(t, r, ok, int(t[-1]) + 1)
    )
    ok2 = ok.copy()
    ok2[so.week_slot(t) == 7] = False  # a slot with no return gets the mean of the others
    filled = so.rhythm(t, r, ok2, int(t[-1]) + 1)
    assert filled[7] == pytest.approx(np.mean(np.delete(filled, 7)))
    with pytest.raises(ValueError, match="no return"):
        so.rhythm(t, r, np.zeros(n, dtype=bool), int(t[-1]) + 1)


def test_window_starts(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    r = rng.standard_normal(4 * 64)
    r[64:128] = 0.0  # the second window is stale
    p = tmp_path / "A.parquet"
    write(p, r, drop=slice(150, 152))  # two bars missing inside the third window
    t, logc = it.bars(p, 5)
    ret, ok = it.returns(t, logc, so.STEP_MS)
    period = (T0, T0 + so.STEP_MS * (1 + 4 * 64))
    starts = so.window_starts(t, ok, ret, period, 64)
    assert sorted(starts) == [0, 3]
    assert starts[0] == 1
    np.testing.assert_allclose(ret[starts[0] : starts[0] + 64], 0.001 * r[:64])
    i3 = starts[3]
    assert t[i3] == T0 + so.STEP_MS * (1 + 3 * 64)
    assert so.window_starts(t, ok, ret, (T0, T0 + so.STEP_MS * 64), 64) == {}


def test_widths_and_clustered_median() -> None:
    rng = np.random.default_rng(3)
    w = so.widths(ca.returns(rng, W, 0.75), rng)
    assert set(w) == set(so.KINDS)
    assert all(v > 0 for v in w.values())
    v = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
    cl = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    m = so.clustered_median(v, cl, 400, np.random.default_rng(4))
    assert m["median"] == pytest.approx(6.5)
    assert m["lo"] == pytest.approx(2.0)
    assert m["hi"] == pytest.approx(11.0)
    one = so.clustered_median(v, np.zeros(6, dtype=np.int64), 50, np.random.default_rng(4))
    assert one["lo"] == one["hi"] == one["median"]
    assert so.inside(np.array([0.0, 0.5, 2.0]), np.linspace(0.0, 1.0, 101)) == pytest.approx(1 / 3)


def analysed(lo: float, golden: float, p55: float, p70: float) -> dict[str, Any]:
    d = {"median": lo + 0.1, "lo": lo, "hi": lo + 0.2}
    return {
        "differences": {k: d for k in ("temporal", "nonlinear", "tails", "order_minus_distribution")},
        "gauss_inside": {"p50": 0.0, "p55": p55, "golden": golden, "p70": p70},
    }


def test_decide() -> None:
    d = so.decide({"explore": analysed(0.1, 0.9, 0.1, 0.0), "confirm": analysed(0.1, 0.85, 0.2, 0.1)})
    assert d["temporal"] == {"explore": True, "confirm": True, "stands": True}
    assert d["main_source"] == "order in time"
    assert d["golden"]["verdict"] == "consistent with the golden cascade"
    d = so.decide({"explore": analysed(0.1, 0.9, 0.6, 0.0), "confirm": analysed(-0.1, 0.85, 0.2, 0.1)})
    assert d["tails"] == {"explore": True, "confirm": False, "stands": False}
    assert d["main_source"] is None
    assert d["golden"]["verdict"] == "not distinguishable from its neighbours"
    d = so.decide({"explore": analysed(-0.3, 0.9, 0.1, 0.0), "confirm": analysed(-0.3, 0.7, 0.1, 0.0)})
    assert d["main_source"] == "distribution"
    assert d["golden"]["verdict"] == "rejected"
    assert d["golden"]["G1"] == {"explore": True, "confirm": False}


def test_main(tmp_path: Path, short_periods: dict[str, tuple[int, int]]) -> None:
    data = tmp_path / "data"
    data.mkdir()
    n = 9 * W + 8
    for i, name in enumerate(("AUSDT", "BUSDT", "CUSDT")):
        rng = np.random.default_rng(10 + i)
        r = np.concatenate([ca.returns(rng, W, 0.8) for _ in range(10)])[:n]
        write(data / f"{name}.parquet", r, drop=slice(2 * W + 5, 2 * W + 7) if i == 2 else None)
    out = tmp_path / "s.json"
    args = [str(data), "--window", str(W), "--per-reference", "12", "--boots", "100", "--out", str(out)]
    assert so.main(args) == 0
    res = json.loads(out.read_text())
    ex, co = res["results"]["explore"], res["results"]["confirm"]
    assert (ex["windows"], ex["calendar_windows"], ex["contracts"]) == (17, 6, 3)  # C misses its third window
    assert (co["windows"], co["calendar_windows"]) == (9, 3)
    assert len(res["rows"]) == 26
    c_rows = [row for row in res["rows"] if row["contract"] == "CUSDT" and row["period"] == "explore"]
    assert {row["window"] for row in c_rows} == {0, 1, 3, 4, 5}
    assert ex["differences"]["temporal"]["median"] > 0  # a strong cascade is wider than its shuffle
    assert set(res["references"]) == set(res["references_as_drawn"]) == set(so.REFERENCES)
    assert set(ex["real_inside_raw"]) == set(so.REFERENCES)
    assert set(res["decision"]) == {"temporal", "nonlinear", "tails", "main_source", "golden"}
    first = out.read_text()
    assert so.main(args) == 0
    assert out.read_text() == first
    with pytest.raises(SystemExit, match="no parquet"):
        so.main([str(tmp_path / "data" / "none")])
