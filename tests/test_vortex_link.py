from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.data_ingestion import bybit_book_file as bb
from mmlab.mftda import vortex_link as vl
from mmlab.mftda import vortex_reach as rc
from mmlab.mftda import vortex_sign as sg
from mmlab.mftda import vortex_speed as sp
from mmlab.mftda import vortex_tick as tk
from mmlab.mftda import vortex_venue as vv
from test_vortex_common import counts
from test_vortex_venue import DAY, stream, write_day


def test_days_are_new() -> None:
    fit, test = vl.split_days()
    assert (len(fit), len(test), len(vl.CONTRACTS)) == (4, 20, 120)
    seen = {d for m in (rc, sg, sp) for part in m.split_days() for d in part}
    seen |= {d for m in rc.OLD[:40] for p in tk.periods(m) for part in tk.split_days(p) for d in part}
    assert not seen & {*fit, *test}
    assert date.fromisoformat(max(fit + test)) < date(2023, 5, 6) - timedelta(days=7)


def book(
    chase_add: float = 0.0,
    chase_take: float = 0.0,
    follow_add: float = 0.0,
    follow_take: float = 0.0,
    pressure: float = 0.0,
    busy: float = 0.15,
    n: int = 300_000,
    seed: int = 1,
) -> tuple[Any, Any, Any, Any]:
    """Queues at the best prices and in the band, in messages. Volume comes at a steady rate and goes in
    proportion to what stands; each of the four can lean with the imbalance of the other place. A message
    holds each of the eight events with probability busy."""
    rng = np.random.default_rng(seed)
    e = rng.exponential(size=(n, 8)) * (rng.random((n, 8)) < busy) / 0.5
    w = rng.normal(size=n) * 0.2
    q = np.zeros((n, 4))
    ch = np.zeros((n, 4))
    bb_, ba, db, da = 10.0, 10.0, 30.0, 30.0
    z = 0.0
    for i in range(n):
        q[i] = bb_, ba, db, da
        x, y = (bb_ - ba) / (bb_ + ba), (db - da) / (db + da)
        z = 0.98 * z + w[i]
        up, down, far_up, far_down = chase_add * y, chase_take * y, follow_add * x, follow_take * x
        lean = np.clip(pressure * z, -0.9, 0.9)
        ba_, da_ = (1 + lean, 1 - lean)
        k = e[i]
        bb_ += 0.5 * k[0] * (ba_ + up) - bb_ * 0.05 * k[1] * (1 - down)
        ba += 0.5 * k[2] * (da_ - up) - ba * 0.05 * k[3] * (1 + down)
        add_b, take_b = 0.9 * k[4] * (ba_ + far_up), db * 0.03 * k[5] * (1 - far_down)
        add_a, take_a = 0.9 * k[6] * (da_ - far_up), da * 0.03 * k[7] * (1 + far_down)
        db, da = db + add_b - take_b, da + add_a - take_a
        bb_, ba, db, da = (max(v, 0.2) for v in (bb_, ba, db, da))
        if i + 1 < n:
            ch[i + 1] = add_b, take_b, add_a, take_a
    price = np.tile([100, 101], (n, 1)).astype(np.int64)
    return price, q[:, :2], q[:, 2:], ch


def both(**kw: float) -> tuple[dict[str, float], float, float]:
    price, best, band, ch = book(**kw)  # type: ignore[arg-type]
    o = vl.by_orders([vv.order_sums(price, best, band, ch)])
    cls = [
        np.searchsorted(np.quantile(v, (0.2, 0.4, 0.6, 0.8)), v)
        for v in (vv.imbalance(*best.T), vv.imbalance(*band.T))
    ]
    return o, *vl.links(vv.quiet_moves((cls[0] * 5 + cls[1]).astype(np.int64), price))


@pytest.mark.parametrize("name", ["added", "removed"])
def test_orders_tell_who_makes_a_link(name: str) -> None:
    other = "removed" if name == "added" else "added"
    o, beta, alpha = both(**{"chase_add" if name == "added" else "chase_take": 0.6})
    # the best price follows the band and the band does not look at the best price
    assert beta > 10
    assert abs(alpha) < 0.2 * beta
    assert o[f"beta_{name}"] > 5 * abs(o[f"beta_{other}"])
    o, beta, alpha = both(**{"follow_add" if name == "added" else "follow_take": 0.6})
    assert alpha > 10
    assert abs(beta) < 0.2 * alpha
    assert o[f"alpha_{name}"] > 5 * abs(o[f"alpha_{other}"])


def test_messages_with_many_orders_blur_the_answer_and_do_not_turn_it() -> None:
    # only the net change of a level within a message is seen
    o, _, _ = both(chase_add=0.6, busy=1.0, n=150_000)
    assert o["beta_added"] > 1.5 * o["beta_removed"] > 0
    o, _, _ = both(chase_take=0.6, busy=1.0, n=150_000)
    assert o["beta_removed"] > 1.5 * o["beta_added"] > 0


def test_no_link_and_flight() -> None:
    o, beta, alpha = both()
    assert max(abs(beta), abs(alpha)) < 4
    one, _, _ = both(chase_add=0.6)
    assert max(abs(v) for v in o.values()) < 0.1 * one["beta_added"]
    _, beta, alpha = both(chase_add=0.6, follow_take=-0.6)
    assert beta > 10
    assert alpha < -10


def test_split_is_exact() -> None:
    price, best, band, ch = book(n=2000)
    s = vv.order_sums(price, best, band, ch)
    x, y = vv.imbalance(*best.T), vv.imbalance(*band.T)
    assert (band > 0.2).all()
    c = np.array(s["cross"])
    assert c[0, 0] + c[0, 1] == pytest.approx(x[-1] - x[0])
    assert c[0, 2] + c[0, 3] == pytest.approx(y[-1] - y[0])
    assert c[1, 0] + c[1, 1] == pytest.approx(x[:-1] @ np.diff(x))


def test_ages() -> None:
    ts = np.arange(0, 200_000, 100)
    price = np.column_stack([np.where(ts < 100_000, 5, 6), np.full(len(ts), 9)])
    rng = np.random.default_rng(0)
    x = rng.normal(size=len(ts))
    age = ts - 100_000
    y = np.where(age >= 60_000, x, -x)
    r = vl.by_age([vv.age_sums(ts, price, x, y)])
    assert r["seconds"] == pytest.approx([1.0, 9.0, 50.0, 39.9])
    assert r["rho"] == pytest.approx([-1.0, -1.0, -1.0, 1.0])
    still = vl.by_age([vv.age_sums(ts, np.full((len(ts), 2), 5), x, y)])
    assert still["rho"] == [None] * 4


def test_a_day_gives_the_changes_of_the_band(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = write_day(tmp_path / "d.zip", stream())
    for w in (3, 6):
        r = vv.read_day(src, w)
        plain = vv.read_day(src)
        assert "change" not in plain
        np.testing.assert_array_equal(r["price"], plain["price"])
        k = vv.WIDTHS.index(w)
        still = (np.diff(r["price"], axis=0) == 0).all(axis=1)
        ch = r["change"][1:][still]
        assert ch.sum() > 0
        assert (ch >= 0).all()
        np.testing.assert_allclose(ch[:, 0] - ch[:, 1], np.diff(r["bands_b"][:, k])[still], atol=1e-6)
        np.testing.assert_allclose(ch[:, 2] - ch[:, 3], np.diff(r["bands_a"][:, k])[still], atol=1e-6)

    def fake(url: str, dest: Path) -> bool:
        dest.parent.mkdir(parents=True)
        dest.write_bytes(src.read_bytes())
        return True

    monkeypatch.setattr(bb, "download", fake)
    task = ("XRPUSDT", DAY, str(tmp_path / "w"), "x")
    grid = vv.make_grid([vv._day((*task, None))])
    day = vv._day((*task, grid | {"orders": True}))
    assert day["ok"], day.get("error")
    np.testing.assert_array_equal(day["counts"], vv._day((*task, grid))["counts"])
    assert np.shape(day["orders"]["gram"]) == (vv.POWERS, vv.POWERS)
    assert len(day["ages"]) == len(vv.AGES)


def made(tick: float, beta: float, alpha: float, added: bool = True, grows: bool = True) -> dict[str, Any]:
    return {
        "enters": True,
        "tick_bp": tick,
        "tick_class": rc.tick_class(tick),
        "beta": beta,
        "alpha": alpha,
        "se": [1.0, 1.0],
        "orders": {
            "beta_added": 1.0 if added else 0.1,
            "beta_removed": 0.1 if added else 1.0,
            "alpha_added": 0.0,
            "alpha_removed": 0.0,
        },
        "ages": {"seconds": [1e3] * 4, "rho": [0.0, 0.1, 0.1, 0.2 if grows else -0.2]},
        "turn": {"area": alpha - beta, "p": 0.001},
    }


def test_score() -> None:
    rng = np.random.default_rng(0)
    ticks = np.r_[np.linspace(0.5, 3.4, 40), np.linspace(3.6, 6.9, 30), np.linspace(7.5, 40, 40)]
    lean = {"small": 50.0, "between": 20.0, "large": 0.0}
    b, a = rng.normal(17, 8, len(ticks)), rng.normal(0, 15, len(ticks))

    def books(shift: float = 0.0, **kw: bool) -> dict[str, Any]:
        rows = zip(ticks.tolist(), b.tolist(), a.tolist(), strict=True)
        return {
            f"m{i}": made(t, u, v + lean[rc.tick_class(t)] + shift, **kw) for i, (t, u, v) in enumerate(rows)
        }

    s = vl.score(books())
    assert [s[f"W{i}"] for i in range(1, 5)] == [True] * 4
    assert (s["outcome"], s["beta_made_by"]) == ("the tick changes one link", "added volume")
    json.dumps(s)
    s = vl.score(books(added=False, grows=False))
    assert (s["W3"], s["W4"], s["beta_made_by"]) == (False, False, "removed volume")
    s = vl.score(books(-40.0))  # the band flees from the best price
    assert not s["W2"]
    assert s["outcome"].endswith("not only as said")
    flat = {m: r | {"alpha": 20.0 + (i * 7) % 11} for i, (m, r) in enumerate(books().items())}
    assert vl.score(flat)["outcome"] == "the picture of one link fails"
    few = {m: r for m, r in books().items() if r["tick_class"] != "large"}
    assert vl.score(few)["outcome"] == "not tested"
    assert "beta" in vl.report({"markets": books(), "score": s})


def test_a_contract_and_its_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    price, best, band, ch = book(chase_add=0.6, n=5000)
    orders = vv.order_sums(price, best, band, ch)
    x = vv.imbalance(*best.T)
    price[2000:] += 1
    ages = vv.age_sums(np.arange(5000) * 100, price, x, x)

    def day(task: Any) -> dict[str, Any]:
        symbol, d, _, _, grid = task
        out: dict[str, Any] = {"day": d, "ok": True, "tick": "1", "level5": 4.0, "spread": 1, "tick_bp": 2.0}
        if grid is None:
            v = np.random.default_rng(1).uniform(-1, 1, 500).astype(np.float32)
            return out | {"best": v, "band": dict.fromkeys(vv.WIDTHS, v)}
        assert grid["orders"]
        c = counts(0.7, 4000, sum(ord(k) * (i + 1) for i, k in enumerate(symbol + d)))
        return out | {
            "counts": c if symbol == "APEUSDT" else c.T,
            "zero": 0.0,
            "orders": orders,
            "ages": ages,
        }

    monkeypatch.setattr(vv, "_day", day)
    monkeypatch.setattr(vv, "FLIPS", 199)
    monkeypatch.setattr(vl, "CONTRACTS", ("APE", "VET"))
    res = vl.run(tmp_path, tmp_path / "parts")
    ape, vet = res["markets"]["APE"], res["markets"]["VET"]
    for r in (ape, vet):
        assert np.sign(r["alpha"] - r["beta"]) == np.sign(r["turn"]["area"])
        assert min(r["se"]) > 0
    assert ape["turn"]["area"] * vet["turn"]["area"] < 0
    assert res["score"]["outcome"] == "not tested"
    assert "APE" in vl.report(res)
    monkeypatch.setattr(vl, "contract", None)
    assert json.dumps(vl.run(tmp_path, tmp_path / "parts")) == json.dumps(res)
