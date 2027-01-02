from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.data_ingestion import bybit_book_file as bb
from mmlab.mftda import vortex_reach as rc
from mmlab.mftda import vortex_sign as sg
from mmlab.mftda import vortex_speed as sp
from mmlab.mftda import vortex_tick as tk
from mmlab.mftda import vortex_turn as vt
from mmlab.mftda import vortex_venue as vv
from test_vortex_common import counts
from test_vortex_venue import DAY, stream, write_day


def test_days_are_new() -> None:
    fit, test = sp.split_days()
    assert (len(fit), len(test), len(sp.CONTRACTS)) == (4, 20, 120)
    seen = {*rc.split_days()[0], *rc.split_days()[1], *sg.split_days()[0], *sg.split_days()[1]}
    seen |= {d for m in rc.OLD[:40] for p in tk.periods(m) for part in tk.split_days(p) for d in part}
    assert not seen & {*fit, *test}


def path(kx: float, ky: float, g: float, seed: int, n: int = 400_000) -> tuple[Any, Any, Any, Any]:
    """The picture itself in steps of 100 ms, in five classes, with a change of price now and then."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 3)) * np.sqrt(0.2 * np.array([g, 0.2 * kx, 0.2 * ky]))
    v = np.zeros((n, 3))
    z = x = y = 0.0
    for i in range(n):
        z, x, y = (
            z - 0.1 * g * z + w[i, 0],
            x + 0.1 * kx * (z - x) + w[i, 1],
            y + 0.1 * ky * (z - y) + w[i, 2],
        )
        v[i] = z, x, y
    cls = [np.searchsorted(np.quantile(v[:, k], (0.2, 0.4, 0.6, 0.8)), v[:, k]) - 2.0 for k in (1, 2)]
    price = 1000 + np.cumsum(rng.random(n) < 0.002)
    return np.arange(n) * 100, np.column_stack([price, price + 1]), cls[0], cls[1]


@pytest.mark.parametrize(("kx", "ky"), [(2.0, 0.4), (0.4, 2.0)])
def test_the_speeds_tell_the_sign_of_the_area(kx: float, ky: float) -> None:
    ts, price, x, y = path(kx, ky, 0.3, 3)
    s = vv.lag_sums(ts, price, x, y)
    fitted = sp.fit_model(*sp.correlations([s]))
    quick = 1 if kx > ky else -1
    assert sp.said(fitted) == quick
    c = vv.quiet_moves(((x + 2) * 5 + y + 2).astype(np.int64), price)
    flips = np.ones((3, 1))
    assert np.sign(vt.turn_test(c[None], flips)["area"]) == quick


def test_the_sums_do_not_know_the_direction_of_time() -> None:
    ts, price, x, y = path(1.0, 0.3, 0.5, 5, 20_000)
    a = vv.lag_sums(ts, price, x, y)
    # the grid leaves out the last message, so the reversed day starts one step later
    b = vv.lag_sums(ts[:-1], price[:-1][::-1], x[:-1][::-1], y[:-1][::-1])
    c = vv.lag_sums(ts[:-1], price[:-1], x[:-1], y[:-1])
    assert a["n"][0] == c["n"][0] + 1
    for k in ("n", "xx", "yy", "xy"):
        np.testing.assert_allclose(b[k], c[k], rtol=0, atol=10)  # pairs at the edges of pieces
    q = 1.0 + np.column_stack([x, y]) ** 2
    assert vv.refresh(ts, price, q)[0] == pytest.approx(vv.refresh(ts, price[::-1], q[::-1])[0])


def test_pairs_stay_within_one_price() -> None:
    ts = np.arange(50) * 100
    price = np.column_stack([np.repeat([10, 11], 25), np.repeat([11, 12], 25)])
    s = vv.lag_sums(ts, price, np.ones(50), np.ones(50))
    assert s["n"][:4] == [49, 47, 45, 39]
    back = price.copy()
    back[25:] = 10, 11
    back[24] = 9, 11  # gone for one message and back again
    assert vv.lag_sums(ts, back, np.ones(50), np.ones(50))["n"][1] < 48


def made(i: int, tick: float, right: bool = True, lean: float = 0.0) -> dict[str, Any]:
    area = 60.0 - 25.0 * np.log(tick) + lean
    sign = (1 if area > 0 else -1) * (1 if right else -1)
    s = {"best": float(np.exp(area / 30.0)), "band": 1.0, "pressure": 0.1}
    return {
        "enters": True,
        "tick_bp": tick,
        "fit_tick_bp": tick,
        "tick_class": rc.tick_class(tick),
        "speeds": {"model": s},
        "said": dict.fromkeys(sp.KINDS, sign),
        "turn": {"area": area, "p": 0.0001},
        "skipped": {},
        "fit_skipped": {},
    }


def test_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sp, "PERMUTATIONS", 999)
    rng = np.random.default_rng(0)
    ticks = np.r_[np.linspace(0.5, 3.4, 30), np.linspace(3.6, 6.9, 14), np.linspace(7.5, 40, 40)]
    lean = rng.normal(0, 25, len(ticks))
    ms = {f"m{i}": made(i, float(t), lean=float(e)) for i, (t, e) in enumerate(zip(ticks, lean, strict=True))}
    s = sp.score(ms)
    assert [s[f"V{i}"] for i in range(1, 5)] == [True] * 4
    assert s["outcome"] == "the quicker one leads"
    some = ms | {f"m{i}": made(i, float(ticks[i]), i % 5 > 0, float(lean[i])) for i in range(len(ticks))}
    s = sp.score(some)
    assert (s["V1"], s["outcome"]) == (False, "the quicker one leads in part")
    wrong = {m: r | {"said": dict.fromkeys(sp.KINDS, -r["said"]["model"])} for m, r in ms.items()}
    assert sp.score(wrong)["outcome"] == "the speeds do not tell who leads"
    only = {m: r for m, r in ms.items() if r["turn"]["area"] > 0}
    assert sp.score(only)["outcome"] == "not tested"
    json.dumps(s)
    assert "said" in sp.report({"markets": ms, "score": s})


def test_partial_rank_takes_the_tick_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sp, "PERMUTATIONS", 999)
    rng = np.random.default_rng(1)
    z = rng.normal(size=200)
    a, b = z + 0.3 * rng.normal(size=200), z + 0.3 * rng.normal(size=200)
    assert abs(sp.partial_rank(a, b, z, 1)["rho"]) < 0.2
    common = rng.normal(size=200)
    r = sp.partial_rank(z + common, z + common + 0.3 * rng.normal(size=200), z, 1)
    assert r["rho"] > 0.7
    assert r["p"] <= 0.01


def test_a_contract_and_its_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lags = {
        "k" if q else "s": vv.lag_sums(*path(2.0 if q else 0.3, 0.3 if q else 2.0, 0.3, 7, 60_000))
        for q in (0, 1)
    }

    def day(task: Any) -> dict[str, Any]:
        symbol, d, _, _, grid = task
        quick = symbol == "APEUSDT"
        out: dict[str, Any] = {
            "day": d,
            "ok": True,
            "tick": "1",
            "level5": 4.0,
            "spread": 0.99,
            "tick_bp": 2.0,
        }
        if grid is None:
            x = np.random.default_rng(1).uniform(-1, 1, 500).astype(np.float32)
            return out | {"best": x, "band": dict.fromkeys(vv.WIDTHS, x)}
        if "speed" in grid:
            turn = {"best": [10.0, 1.0], "band": [1.0, 1.0]}
            return out | {"lags": lags["k" if quick else "s"], "turnover": turn}
        c = counts(0.7, 4000, sum(ord(ch) * (i + 1) for i, ch in enumerate(symbol + d)))
        return out | {"counts": c if quick else c.T, "zero": 0.0}

    monkeypatch.setattr(vv, "_day", day)
    monkeypatch.setattr(vv, "FLIPS", 199)
    monkeypatch.setattr(sp, "PERMUTATIONS", 99)
    monkeypatch.setattr(sp, "CONTRACTS", ("APE", "VET"))
    res = sp.run(tmp_path, tmp_path / "parts")
    ape, vet = res["markets"]["APE"], res["markets"]["VET"]
    assert (ape["said"]["model"], vet["said"]["model"]) == (1, -1)
    assert ape["said"]["turnover"] == 1
    assert ape["turn"]["area"] * vet["turn"]["area"] < 0
    assert res["score"]["outcome"] == "not tested"
    monkeypatch.setattr(sp, "contract", None)
    assert json.dumps(sp.run(tmp_path, tmp_path / "parts")) == json.dumps(res)


def test_a_day_gives_its_sums(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = write_day(tmp_path / "d.zip", stream())

    def fake(url: str, dest: Path) -> bool:
        dest.parent.mkdir(parents=True)
        dest.write_bytes(src.read_bytes())
        return True

    monkeypatch.setattr(bb, "download", fake)
    task = ("XRPUSDT", DAY, str(tmp_path / "w"), "x")
    grid = vv.make_grid([vv._day((*task, None))])
    plain = vv._day((*task, grid))
    assert "lags" not in plain
    r = vv._day((*task, grid | {"speed": True}))
    assert r["ok"], r.get("error")
    np.testing.assert_array_equal(r["counts"], plain["counts"])
    assert len(r["lags"]["n"]) == len(vv.LAGS)
    assert r["turnover"]["best"][1] > 0
