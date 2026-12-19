from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from mmlab.mftda import cascades as ca
from mmlab.mftda import factor as fa
from mmlab.mftda import sources as so

T0 = 1577836800000  # 2020-01-01T00:00Z
W = 1024


def write(path: Path, r: NDArray[np.float64], drop: slice | None = None) -> None:
    t = T0 + so.STEP_MS * np.arange(len(r) + 1, dtype=np.int64)
    close = 100 * np.exp(np.r_[0.0, np.cumsum(0.001 * r)])
    if drop is not None:
        keep = np.ones(len(t), dtype=bool)
        keep[drop] = False
        t, close = t[keep], close[keep]
    pl.DataFrame({"open_time": t, "close": close}).write_parquet(path)


@pytest.fixture
def short_periods(monkeypatch: pytest.MonkeyPatch) -> None:
    mid = T0 + so.STEP_MS * (1 + 3 * W)
    monkeypatch.setattr(
        so, "PERIODS", {"explore": (T0, mid), "confirm": (mid, mid + so.STEP_MS * (1 + 2 * W))}
    )


def test_standardise_and_decompose() -> None:
    rng = np.random.default_rng(1)
    c = rng.standard_normal(4000)
    u = rng.standard_normal((5, 4000))
    z = fa.standardise(3.0 + 2.0 * (c[None, :] + u))
    np.testing.assert_allclose(np.mean(z, axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.std(z, axis=1), 1.0)
    factor, own, r2 = fa.decompose(z)
    np.testing.assert_allclose(factor, np.mean(z, axis=0))
    for i in range(5):
        others = np.mean(np.delete(z, i, axis=0), axis=0)
        assert (
            abs(float(np.corrcoef(own[i], others)[0, 1])) < 1e-12
        )  # orthogonal to the factor it was regressed on
        assert abs(float(np.corrcoef(own[i], u[i])[0, 1])) > 0.85  # and close to what was the contract's own
    # one common part of variance 1, own parts of variance 1, four others averaged: R^2 = 1 / (2 * 1.25)
    np.testing.assert_allclose(r2, 0.4, atol=0.04)
    with pytest.raises(ValueError, match="constant"):
        fa.standardise(np.ones((2, 8)))
    with pytest.raises(ValueError, match="two series"):
        fa.decompose(z[:1])


def test_abs_correlation() -> None:
    rng = np.random.default_rng(2)
    vol = np.exp(0.8 * np.repeat(rng.standard_normal(40), 100))
    shared = vol[None, :] * rng.standard_normal((4, 4000))  # independent signs, one volatility
    alone = rng.standard_normal((4, 4000))
    assert fa.abs_correlation(shared) > 0.2
    assert abs(fa.abs_correlation(alone)) < 0.05
    assert abs(float(np.corrcoef(shared[0], shared[1])[0, 1])) < 0.1


def test_planted_tasks() -> None:
    todo = fa.planted_tasks(3, W, 2)
    assert [t[0] for t in todo] == ["planted_A"] * 2 + ["planted_B"] * 2 + ["planted_C"] * 2
    assert todo[0][3].shape == (fa.PLANTED_CONTRACTS, W)
    np.testing.assert_array_equal(todo[0][3], fa.planted_tasks(3, W, 2)[0][3])
    x = fa.planted_market(np.random.default_rng(1), 2**14, 0.5, 0.5)
    c = np.asarray(np.corrcoef(x), dtype=np.float64)
    assert float(np.mean(c[np.triu_indices(c.shape[0], 1)])) == pytest.approx(fa.PLANTED_RHO, abs=0.03)


def test_window_rows_and_workers() -> None:
    todo = fa.planted_tasks(5, W, 1)
    one = fa.compute(todo, 1)
    assert one == fa.compute(todo, 2)
    w = one[0]
    assert (w["period"], w["window"], w["contracts"]) == ("planted_A", 0, fa.PLANTED_CONTRACTS)
    assert set(w["rows"][0]) == {"contract", "series_gauss", "series_raw", "own_gauss", "own_raw", "r2"}
    assert 0.2 < w["rows"][0]["r2"] < 0.7


def win(period: str, k: int, factor: float, own: float, series: float) -> dict[str, Any]:
    rows = [{"contract": f"C{i}", "series_gauss": series, "series_raw": 0.5, "own_gauss": own + 0.001 * i,
             "own_raw": 0.4, "r2": 0.5} for i in range(6)]  # fmt: skip
    return {"period": period, "window": k, "contracts": 6, "factor_gauss": factor, "factor_raw": 0.3,
            "abs_correlation": 0.2, "rows": rows}  # fmt: skip


def test_analyse_and_decide() -> None:
    grid = [0.5, 0.6, 0.7]
    medians = np.array([0.1, 0.2, 0.3])
    wins = [win("explore", k, 0.30, 0.20, 0.25) for k in range(8)] + [
        win("confirm", k, 0.28, 0.20, 0.25) for k in range(5)
    ]
    wins += [win("planted_A", k, 0.2, 0.08, 0.1) for k in range(3)]
    wins += [win("planted_B", k, 0.1, 0.17, 0.1) for k in range(3)]
    wins += [win("planted_C", k, 0.2, 0.2, 0.2) for k in range(3)]
    res = {
        n: fa.analyse(wins, n, 0.154, grid, medians, 200, 1)
        for n in ("explore", "confirm", "planted_A", "planted_B", "planted_C")
    }
    ex = res["explore"]
    assert (ex["calendar_windows"], ex["rows"]) == (8, 48)
    assert ex["median_gauss"]["factor"] == pytest.approx(0.30)
    assert ex["as_share"]["factor"] == pytest.approx(0.7)
    assert ex["as_share"]["series"] == pytest.approx(0.65)
    assert ex["F1_factor_minus_own"]["median"] == pytest.approx(0.30 - 0.2025)
    assert ex["F1_factor_minus_own"]["lo"] > 0
    assert ex["F2_own_above_noise"] == 1.0
    assert ex["F3_series_minus_own"]["median"] == pytest.approx(0.25 - 0.2025)
    planted = fa.planted_check(res, 0.154)
    assert planted == {"A": True, "B": True, "C": True, "holds": True}
    d = fa.decide(res, planted)
    assert d == {"planted_check_holds": True, "F1_wider": "factor", "F2_own_part_multifractal": True,
                 "F3_market_out_narrows": True, "interpreted": True}  # fmt: skip
    res["planted_B"]["median_gauss"]["factor"] = 0.2
    assert fa.planted_check(res, 0.154)["holds"] is False
    with pytest.raises(ValueError, match="no calendar window"):
        fa.analyse(wins, "missing", 0.154, grid, medians, 10, 1)


def test_main(tmp_path: Path, short_periods: None) -> None:
    data = tmp_path / "data"
    data.mkdir()
    n = 5 * W + 8
    common = ca.returns(np.random.default_rng(99), 8 * W, 0.55)[:n]
    for i in range(7):
        rng = np.random.default_rng(20 + i)
        r = common + rng.standard_normal(n)
        write(data / f"C{i}USDT.parquet", r, drop=slice(W + 5, W + 7) if i < 1 else None)
    cal = tmp_path / "cal.json"
    table = {"binomial/0.50": {"gauss": {"q975": 0.2}}}
    cal.write_text(json.dumps({"config": {"window": W, "shares": [0.5, 0.6, 0.7]}, "table": table,
                               "curve": {"binomial": [0.1, 0.2, 0.3]}}))  # fmt: skip
    out = tmp_path / "f.json"
    args = [
        str(data),
        "--calibration",
        str(cal),
        "--window",
        str(W),
        "--planted-windows",
        "2",
        "--boots",
        "50",
    ]
    args += ["--out", str(out)]
    assert fa.main(args) == 0
    res = json.loads(out.read_text())
    assert res["results"]["explore"]["calendar_windows"] == 3
    assert res["results"]["confirm"]["calendar_windows"] == 2
    assert [w["contracts"] for w in res["windows"] if w["period"] == "explore"] == [
        7,
        6,
        7,
    ]  # one misses the second
    assert set(res["results"]) == {"explore", "confirm", "planted_A", "planted_B", "planted_C"}
    assert 0.25 < res["results"]["explore"]["median_r2"] < 0.6
    assert set(res["decision"]) == {"planted_check_holds", "F1_wider", "F2_own_part_multifractal",
                                    "F3_market_out_narrows", "interpreted"}  # fmt: skip
    first = out.read_text()
    assert fa.main([*args, "--workers", "2"]) == 0
    assert out.read_text() == first
    with pytest.raises(SystemExit, match="calibration is for windows"):
        fa.main([str(data), "--calibration", str(cal), "--window", "2048"])
    with pytest.raises(SystemExit, match="no parquet"):
        fa.main([str(tmp_path / "none")])
