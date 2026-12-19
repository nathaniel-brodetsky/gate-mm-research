from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from mmlab.mftda import activity as ac
from mmlab.mftda import sources as so

T0 = 1577836800000  # 2020-01-01T00:00Z
W = 1024


def write(path: Path, r: NDArray[np.float64]) -> None:
    t = T0 + so.STEP_MS * np.arange(len(r) + 1, dtype=np.int64)
    close = 100 * np.exp(np.r_[0.0, np.cumsum(0.001 * r)])
    pl.DataFrame({"open_time": t, "close": close}).write_parquet(path)


def test_moving_mean() -> None:
    x = np.arange(10.0)
    np.testing.assert_array_equal(ac.moving_mean(x, 1), x)
    m = ac.moving_mean(x, 3)
    np.testing.assert_allclose(m[1:-1], x[1:-1])
    assert m[0] == pytest.approx(0.5)
    assert m[-1] == pytest.approx(8.5)
    m4 = ac.moving_mean(x, 4)  # two before, the position, one after
    assert m4[5] == pytest.approx(np.mean(x[3:7]))
    np.testing.assert_allclose(ac.moving_mean(np.ones(50), 12), 1.0)


def test_divided() -> None:
    rng = np.random.default_rng(1)
    sigma = np.exp(np.repeat(rng.standard_normal(64), 64))
    own = sigma[None, :] * rng.standard_normal((6, 4096))
    d = ac.divided(own)
    before = float(np.corrcoef(np.abs(own[0]), np.abs(own[1]))[0, 1])
    after = float(np.corrcoef(np.abs(d[0]), np.abs(d[1]))[0, 1])
    assert before > 0.2
    assert abs(after) < 0.08  # the shared volatility is gone
    np.testing.assert_allclose(ac.divided(3.0 * own), d)  # a common scale changes nothing
    solo = own.copy()
    solo[0] *= 100.0
    np.testing.assert_allclose(ac.divided(solo)[0], 100.0 * d[0])  # a row's own size is not in its divisor
    zero = np.ones((3, 40))
    zero[1:, :20] = 0.0
    assert np.all(np.isfinite(ac.divided(zero, 1)))
    with pytest.raises(ValueError, match="two series"):
        ac.divided(own[:1])
    with pytest.raises(ValueError, match="all zero"):
        ac.divided(np.vstack([np.ones(8), np.zeros(8)]))


def test_planted_tasks_and_workers() -> None:
    todo = ac.planted_tasks(2, W, 1)
    assert [t[0] for t in todo] == ["planted_S", "planted_B", "planted_N"]
    assert todo[0][3].shape == (10, W)
    one = ac.compute(todo, 1)
    assert one == ac.compute(todo, 2)
    assert set(one[0]["rows"][0]) == {"contract", "own", "after"}
    with pytest.raises(ValueError, match="power of two"):
        ac.shared_market(np.random.default_rng(1), 1000, 0.6)
    flat = ac.shared_market(np.random.default_rng(3), 2**13, 0.5)
    assert float(np.var(flat)) == pytest.approx(1.0, abs=0.05)


def win(period: str, k: int, own: float, after: float) -> dict[str, Any]:
    rows = [{"contract": f"C{i}", "own": own + 0.001 * i, "after": after} for i in range(6)]
    return {"period": period, "window": k, "contracts": 6, "rows": rows}


def results(real: tuple[float, float], confirm: tuple[float, float]) -> dict[str, Any]:
    wins = [win("explore", k, *real) for k in range(8)] + [win("confirm", k, *confirm) for k in range(5)]
    wins += [win("planted_S", k, 0.19, 0.09) for k in range(4)]
    wins += [win("planted_B", k, 0.16, 0.165) for k in range(4)]
    wins += [win("planted_N", k, 0.09, 0.09) for k in range(4)]
    names = ("explore", "confirm", "planted_S", "planted_B", "planted_N")
    return {n: ac.analyse(wins, n, 0.154, 0.095, 200, 1) for n in names}


def test_analyse_and_decide() -> None:
    res = results((0.19, 0.10), (0.20, 0.11))
    ex = res["explore"]
    assert (ex["calendar_windows"], ex["rows"]) == (8, 48)
    assert ex["A1_own_minus_after"]["median"] == pytest.approx(0.0925)
    assert ex["A2_after_above_noise"] == 0.0
    assert ex["removed_fraction"] == pytest.approx((0.1925 - 0.10) / (0.1925 - 0.095))
    planted = ac.planted_check(res)
    assert planted == {"S": True, "B": True, "N": True, "holds": True}
    assert ac.decide(res, planted)["verdict"] == "the width is the shared activity"
    assert ac.decide(results((0.19, 0.17), (0.20, 0.18)), planted)["verdict"] == "partly"
    assert (
        ac.decide(results((0.19, 0.20), (0.20, 0.21)), planted)["verdict"]
        == "the width is the contract's own"
    )
    d = ac.decide(results((0.19, 0.10), (0.20, 0.18)), planted)
    assert d["verdict"] == "not settled"
    assert d["per_period"] == {"explore": "the width is the shared activity", "confirm": "partly"}
    res["planted_B"]["A1_own_minus_after"]["median"] = 0.05
    bad = ac.planted_check(res)
    assert bad["holds"] is False
    assert ac.decide(res, bad)["interpreted"] is False
    assert results((0.09, 0.09), (0.09, 0.09))["explore"]["removed_fraction"] is None
    with pytest.raises(ValueError, match="no calendar window"):
        ac.analyse([], "explore", 0.154, 0.095, 10, 1)


def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mid = T0 + so.STEP_MS * (1 + 2 * W)
    monkeypatch.setattr(so, "PERIODS", {"explore": (T0, mid), "confirm": (mid, mid + so.STEP_MS * (1 + W))})
    monkeypatch.setattr(so, "WEEK_SLOTS", 4)
    data = tmp_path / "data"
    data.mkdir()
    n = 3 * W + 8
    market = ac.shared_market(np.random.default_rng(5), 4 * W, 0.6)[:6, :n]
    for i in range(6):
        write(data / f"C{i}USDT.parquet", market[i])
    cal = tmp_path / "cal.json"
    table = {"binomial/0.50": {"gauss": {"q975": 0.25, "median": 0.15}}}
    cal.write_text(json.dumps({"config": {"window": W}, "table": table}))
    out = tmp_path / "a.json"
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
    assert ac.main(args) == 0
    res = json.loads(out.read_text())
    assert res["results"]["explore"]["calendar_windows"] == 2
    assert res["results"]["confirm"]["rows"] == 6
    assert set(res["results"]) == {"explore", "confirm", "planted_S", "planted_B", "planted_N"}
    assert len(res["windows"]) == 3
    assert set(res["decision"]) == {"planted_check_holds", "per_period", "verdict", "interpreted"}
    first = out.read_text()
    assert ac.main([*args, "--workers", "2"]) == 0
    assert out.read_text() == first
    with pytest.raises(SystemExit, match="calibration is for windows"):
        ac.main([str(data), "--calibration", str(cal), "--window", "2048"])
    with pytest.raises(SystemExit, match="no parquet"):
        ac.main([str(tmp_path / "none")])
