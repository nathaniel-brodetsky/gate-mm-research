from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.data_ingestion import bybit_book_file as bb
from mmlab.mftda import vortex_common as co
from mmlab.mftda import vortex_sign as sg
from mmlab.mftda import vortex_tick as tk
from mmlab.mftda import vortex_turn as vt
from mmlab.mftda import vortex_venue as vv
from test_vortex_common import counts
from test_vortex_venue import DAY, stream, write_day


def test_days_and_contracts_are_new() -> None:
    assert len(sg.OLD) == len(sg.NEW) == 40
    assert len({*sg.OLD, *sg.NEW}) == 80
    assert not {f"{m}_USDT" for m in sg.NEW} & {*vt.MARKETS, *co.NEW}
    fit, test = sg.split_days()
    assert (len(fit), len(test)) == (4, 20)
    assert not set(fit) & set(test)
    last = max(max(tk.split_days(d)[0] + tk.split_days(d)[1]) for m in sg.OLD for d in tk.periods(m))
    assert last < min(fit + test)


def test_predicted() -> None:
    assert sg.predicted(2.0, 0.99) == 1
    assert sg.predicted(2.0, 0.90) == 0
    assert sg.predicted(5.0, 0.99) == 0
    assert sg.predicted(7.0, 0.99) == sg.predicted(20.0, 0.5) == -1


def made(sign: int, area: float, p: float = 0.0001, far: float = 30.0) -> dict[str, Any]:
    bp = {1: 2.0, 0: 5.0, -1: 12.0}[sign]
    return {
        "enters": True,
        "predicted": sign,
        "tick_bp": bp,
        "spread_one_tick": 0.99,
        "turn": {"area": area, "p": p},
        "turn_far": {"area": far, "p": 0.0001},
    }


def test_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sg, "PERMUTATIONS", 999)
    ms = {m: made(1, 50.0 + i) for i, m in enumerate((*sg.OLD[:8], *sg.NEW[:8]))}
    ms |= {m: made(-1, -20.0 - i) for i, m in enumerate((*sg.OLD[8:16], *sg.NEW[8:16]))}
    ms |= {m: {"enters": False} for m in sg.NEW[16:]}
    s = sg.score(ms)
    assert [s[f"T{i}"] for i in range(1, 6)] == [True] * 5
    assert s["outcome"] == "the tick and the spread set the direction"
    assert s["entered"] == 32
    weak = {m: made(-1, -20.0, 0.2) for m in sg.OLD[8:16]}
    s = sg.score(ms | weak)
    assert (s["T1"], s["T2"]) == (True, False)
    assert s["outcome"] == "the direction goes with the tick and the spread in part"
    wrong = {m: made(-1, 20.0) for m in sg.NEW[8:12]}
    s = sg.score(ms | wrong)
    assert (s["T1"], s["T3"]) == (False, False)
    assert s["outcome"] == "the tick and the spread do not set the direction"
    assert s["classes"]["negative"]["wrong"] == list(sg.NEW[8:12])
    near = {m: made(1, 50.0, far=-30.0) for m in sg.OLD[:8]}
    s = sg.score(ms | near)  # the sign goes with the distance of the band and not with the tick
    assert (s["T1"], s["T5"]) == (True, False)
    gone = {m: {"enters": False} for m in sg.OLD[:8]}
    assert sg.score(ms | gone)["outcome"] == "not tested"


def test_run_goes_on_from_its_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def day(task: Any) -> dict[str, Any]:
        symbol, d, _, _, grid = task
        if symbol == "BATUSDT":
            return {"day": d, "ok": False, "error": "missing"}
        fine = symbol == "APEUSDT"
        out: dict[str, Any] = {"day": d, "ok": True, "tick": "1", "level5": 4.0, "spread": 0.99}
        out["tick_bp"] = 2.0 if fine else 12.0
        if grid is None:
            x = np.random.default_rng(1).uniform(-1, 1, 500).astype(np.float32)
            return out | {"best": x, "band": dict.fromkeys(vv.WIDTHS, x)}
        assert grid["far"]["width"] == sg.FAR
        seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(symbol + d))
        c = counts(0.7, 4000, seed)
        return out | {"counts": c if fine else c.T, "counts_far": c, "zero": 0.0}

    monkeypatch.setattr(vv, "_day", day)
    monkeypatch.setattr(vv, "FLIPS", 199)
    for k, v in {"OLD": ("APE", "VET"), "NEW": ("BAT",), "CLASS_MIN": 1}.items():
        monkeypatch.setattr(sg, k, v)
    res = sg.run(tmp_path, tmp_path / "parts")
    json.dumps(res)
    ape, vet, bat = (res["markets"][m] for m in ("APE", "VET", "BAT"))
    assert (ape["predicted"], vet["predicted"]) == (1, -1)
    assert ape["turn"]["area"] * vet["turn"]["area"] < 0
    assert vet["turn_far"]["area"] * vet["turn"]["area"] < 0
    assert (bat["enters"], bat["fit_skipped"]) == (False, {"missing": 4})
    assert "does not enter" in sg.report(res)

    def fail(*a: Any, **k: Any) -> Any:
        raise AssertionError("a finished contract is not read again")

    monkeypatch.setattr(sg, "contract", fail)
    assert json.dumps(sg.run(tmp_path, tmp_path / "parts")) == json.dumps(res)


def test_a_day_with_a_second_band(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = write_day(tmp_path / "d.zip", stream())

    def fake(url: str, dest: Path) -> bool:
        dest.parent.mkdir(parents=True)
        dest.write_bytes(src.read_bytes())
        return True

    monkeypatch.setattr(bb, "download", fake)
    task = ("XRPUSDT", DAY, str(tmp_path / "w"), "x")
    fit = vv._day((*task, None))
    assert 0.0 < fit["spread"] <= 1.0
    grid = vv.make_grid([fit])
    plain = vv._day((*task, grid))
    assert "counts_far" not in plain
    same = {"width": grid["width"], "band": grid["band"]}
    both = vv._day((*task, grid | {"far": same}))
    np.testing.assert_array_equal(both["counts"], plain["counts"])
    np.testing.assert_array_equal(both["counts_far"], plain["counts"])
    wide = vv._day((*task, grid | {"far": {"width": 20, "band": [-0.3, -0.1, 0.1, 0.3]}}))
    assert (wide["counts_far"] != plain["counts"]).any()
    assert wide["spread"] == fit["spread"]
