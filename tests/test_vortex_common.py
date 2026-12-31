from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.mftda import vortex_calib5 as v5
from mmlab.mftda import vortex_common as co
from mmlab.mftda import vortex_venue as vv
from mmlab.mftda import vortex_wide as vw
from test_vortex_calib5 import grid_counts


def counts(a: float, moves: int, seed: int) -> Any:
    p, pi = v5.reversible_chain(grid_counts())
    rng = np.random.default_rng(seed)
    q = v5.plant(p, a)
    return v5.move_counts(v5.simulate(q, v5.draw_starts(pi, 1, rng), moves, rng)[0])


def test_days_and_contracts_are_new() -> None:
    d = set(vv.days(vv.TEST_STEP, co.OFFSET))
    assert len(d) == 25
    assert not d & {*vv.days(vv.TEST_STEP), *vv.days(vv.FIT_STEP, vv.FIT_OFFSET), "2023-08-15"}
    read = json.loads(co.STEP11.read_text())["markets"]
    assert not set(co.NEW) & set(read)
    assert len(set(co.NEW)) == 16


def test_the_template_is_like_each_of_the_eight() -> None:
    old = json.loads(co.STEP11.read_text())["markets"]
    t = co.template(old)
    like = {m: np.corrcoef(vw.clean_z(r["bybit"]["counts"]), t)[0, 1] for m, r in old.items()}
    assert min(like[m] for m in co.EIGHT) > 0.9
    assert like["NEAR_USDT"] < co.LIKE  # the exception of step 11


def test_rank_test(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(co, "PERMUTATIONS", 1999)
    x = list(range(10))
    up = co.rank_test(x, x, 1)
    assert up["rho"] == pytest.approx(1.0)
    assert up["p"] < 0.002
    assert co.rank_test(x, x[::-1], 1)["p"] == pytest.approx(1.0)


def made(like: float = 0.9, area: float = 50.0, p: float = 0.0001, spread: float = 0.99) -> dict[str, Any]:
    return {
        "enters": True,
        "like": like,
        "spread_one_tick": spread,
        "turn": {"area": area, "p": p},
        "cyclic": {"p": 0.0001},
    }


def test_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(co, "PERMUTATIONS", 999)
    ms: dict[str, Any] = {m: made() for m in co.NEW}
    s = co.score(ms)
    assert (s["R1"], s["R2"], s["R3"], s["R4"]) == (True, True, True, None)  # all tight: R4 is not testable
    assert s["outcome"] == "a common flow is confirmed"
    s = co.score(ms | {m: made(like=0.2) for m in co.NEW[:6]})
    assert (s["R2"], s["R3"], s["outcome"]) == (False, True, "common to a part of the contracts")
    s = co.score(ms | {m: made(area=-50.0) for m in co.NEW[:12]})
    assert (s["R3"], s["outcome"]) == (False, "no common flow")
    s = co.score(ms | {m: made(like=0.1 * i, spread=0.1 * i) for i, m in enumerate(co.NEW[:6])})
    assert (s["tight"], s["R4"]) == (10, True)
    s = co.score(ms | {m: {"enters": False} for m in co.NEW[:9]})
    assert (s["entered"], s["outcome"]) == (7, "not tested")


def test_run_goes_on_from_its_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def day(task: Any) -> dict[str, Any]:
        symbol, d, _, _, grid = task
        if symbol == "XLMUSDT":
            return {"day": d, "ok": False, "error": "missing"}
        out: dict[str, Any] = {"day": d, "ok": True, "tick": "0.1", "level5": 4.0, "bytes": 1}
        if grid is None:
            x = np.random.default_rng(1).uniform(-1, 1, 500).astype(np.float32)
            return out | {"best": x, "band": dict.fromkeys(vv.WIDTHS, x)}
        assert d in vv.days(vv.TEST_STEP, co.OFFSET)
        seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(symbol + d))
        return out | {"counts": counts(0.7, 3000, seed), "spread": 0.99, "zero": 0.0}

    monkeypatch.setattr(vv, "_day", day)
    monkeypatch.setattr(vv, "FLIPS", 199)
    monkeypatch.setattr(co, "NEW", ("ADA_USDT", "XLM_USDT"))
    monkeypatch.setattr(co, "MIN_TIGHT", 1)
    old = {m: {"bybit": {"counts": counts(0.7, 60_000, i).tolist()}} for i, m in enumerate(co.EIGHT)}
    res = co.run(tmp_path, tmp_path / "parts", step11=old)
    json.dumps(res)
    assert res["markets"]["ADA_USDT"]["like"] > 0.7
    assert not res["markets"]["XLM_USDT"]["enters"]
    assert res["score"]["outcome"] == "a common flow is confirmed"
    assert "does not enter" in co.report(res)

    def fail(*a: Any, **k: Any) -> Any:
        raise AssertionError("a finished contract is not read again")

    monkeypatch.setattr(vv, "bybit", fail)
    assert json.dumps(co.run(tmp_path, tmp_path / "parts", step11=old)) == json.dumps(res)
    with pytest.raises(ValueError, match="contract was read"):
        co.run(tmp_path, tmp_path / "parts", step11=old | {"ADA_USDT": {}})
