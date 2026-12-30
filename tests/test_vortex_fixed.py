from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.data_ingestion.gate_orderbook_file import BookEvent, iter_orderbook_file
from mmlab.mftda import vortex_calib5 as v5
from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_depth as vd
from mmlab.mftda import vortex_fixed as vf
from mmlab.mftda import vortex_shock as sh
from mmlab.orderbook.l2 import L2Book
from test_vortex_calib5 import grid_counts
from test_vortex_census import H0, synth_file, write_hours

HOUR = int(H0.timestamp()) * 1_000_000


def book_events(rows: list[tuple[int, str, str, str, int]]) -> list[BookEvent]:
    """Rows (slot, side, action, price, size) after a snapshot 95..99 x 101..105 of ten contracts each."""
    out = [
        BookEvent(HOUR, "bid" if p < 100 else "ask", "set", Decimal(p), Decimal(10), 1, 0)
        for p in (95, 96, 97, 98, 99, 101, 102, 103, 104, 105)
    ]
    for i, (k, side, action, px, q) in enumerate(rows):
        s: Any = side
        a: Any = action
        out.append(BookEvent(HOUR + k * vc.STEP_US, s, a, Decimal(px), Decimal(q), i + 2, 1))
    return out


def test_levels_behind_the_best() -> None:
    b = L2Book()
    for p in (99, 98, 95):
        b.set_level("bid", Decimal(p), Decimal(p))
    for p in (101, 103, 104):
        b.set_level("ask", Decimal(p), Decimal(p))
    assert b.behind("bid", Decimal(3)) == [(Decimal(1), Decimal(98))]
    assert b.behind("bid", Decimal(4)) == [(Decimal(4), Decimal(95)), (Decimal(1), Decimal(98))]
    assert b.behind("ask", Decimal(2)) == [(Decimal(2), Decimal(103))]
    assert L2Book().behind("ask", Decimal(2)) == []


def test_a_price_that_leaves_and_returns_inside_a_batch_is_hidden() -> None:
    rows = [
        (10, "bid", "take", "99", 10),  # the best bid empties and is back in the same batch
        (10, "bid", "make", "99", 4),
        (20, "bid", "take", "97", 10),  # a deep level goes: the best stands still
        (30, "ask", "take", "101", 10),  # the best ask leaves for good
        (40, "ask", "make", "102", 5),  # the new best is the anchor now: nothing hidden
        (50, "bid", "make", "100", 1),  # a better bid flickers
        (50, "bid", "take", "100", 1),
    ]
    b = vf.book_slots(book_events(rows), HOUR)
    assert b["clean"]
    assert np.flatnonzero(b["stirred"]).tolist() == [10, 30, 50]
    k = vf.kinds_of(b["bid"], b["ask"], b["stirred"])
    assert np.flatnonzero(k == 0).tolist() == [29]  # the step of slot 30
    assert np.flatnonzero(k == 1).tolist() == [9, 49]
    assert b["qb"][9:11].tolist() == [10.0, 4.0]


def test_the_band_does_not_renumber_when_a_level_goes() -> None:
    b = vf.book_slots(book_events([(20, "bid", "make", "94", 70), (30, "bid", "take", "97", 10)]), HOUR)
    # levels 2 to 5: 98 97 96 95, then 98 96 95 94 (the large order far behind comes in)
    assert b["db"][[29, 30]].tolist() == [40.0, 100.0]
    # 1 to 3 ticks behind 99: 98 97 96, then 98 96
    assert b["bands_b"][[29, 30], 0].tolist() == [30.0, 20.0]
    assert b["bands_b"][[19, 20], 1].tolist() == [40.0, 110.0]  # 1 to 6 ticks
    far = vf.variant_imbalance(b, "far", 6)
    assert far[29] == pytest.approx((80 - 10) / (80 + 10))  # 95 and 94 against 105
    with pytest.raises(ValueError, match="nope"):
        vf.variant_imbalance(b, "nope", 6)


def test_slots_agree_with_the_depth_reader(tmp_path: Path) -> None:
    p = synth_file(tmp_path)
    ref = vd.depth_states(iter_orderbook_file(p, "futures"), HOUR)
    got = vf.book_slots(iter_orderbook_file(p, "futures"), HOUR)
    for k in ("bid", "ask", "qb", "qa", "db", "da"):
        np.testing.assert_allclose(got[k], ref[k])
    moved = (np.diff(ref["bid"]) != 0) | (np.diff(ref["ask"]) != 0)
    assert got["stirred"][1:][moved].all()  # a visible move is always seen in the rows


def test_split_kinds_counts_every_move_once() -> None:
    s = np.array([3, 3, 7, 7, 3, 9])
    c = vf.split_kinds(s, np.array([0, 0, 1, 1, 2, 0]))
    assert (c[1, 3, 7], c[2, 7, 3], c[0, 3, 9]) == (1, 1, 1)
    assert c.sum() == 3


def chain(q: Any, pi: Any, seed: int, hours: int = 40, moves: int = 4000) -> Any:
    rng = np.random.default_rng(seed)
    seq = v5.simulate(q, v5.draw_starts(pi, hours, rng), moves, rng)
    return np.array([vf.split_kinds(s, rng.integers(0, 3, moves + 1)) for s in seq])


def test_analyse_and_the_verdict() -> None:
    p, pi = v5.reversible_chain(grid_counts())
    flips = sh.sign_flips(40, 499, np.random.default_rng(1))
    still = vf.analyse(chain(p, pi, 2), flips)
    turned = vf.analyse(chain(v5.plant(p, 0.7), pi, 3), flips)
    assert still["clean_cyclic"]["p"] > 0.01
    assert turned["clean_cyclic"]["p"] == pytest.approx(1 / 500)
    assert turned["price_share_flow"] == pytest.approx(1 / 3, abs=0.1)

    def v(band: dict[str, Any], rank: dict[str, Any]) -> str:
        return str(vf.verdict({"variants": {"band": band, "rank": rank}})["verdict"])

    assert v(turned, turned) == "V"
    assert v(still, turned) == "R"
    assert v(turned, still) == "nothing to explain"
    small = {"clean_cyclic": {"p": 0.002, "rms": 0.01}}
    large = {"clean_cyclic": {"p": 0.2, "rms": 0.04}}
    ref = {"quiet_cyclic": {"p": 0.001, "rms": 0.05}}
    assert v(small, ref) == "R with a remainder"
    assert v(large, ref) == "undecided"


def test_run_end_to_end_on_synthetic_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_hours(tmp_path / "h.csv", 60)
    made: dict[int, Path] = {}

    def fake_fetch(ref: Any, root: Path) -> Path:
        i = len(made) % 4
        if i not in made:
            made[i] = synth_file(tmp_path, seed=i, steps=3000)
        return made[i]

    monkeypatch.setattr(vf, "fetch", fake_fetch)
    monkeypatch.setattr(vf, "FLIPS", 199)
    real = vf.book_slots
    monkeypatch.setattr(vf, "book_slots", lambda ev, h: real(ev, HOUR))
    cuts = [-0.5, -0.1, 0.1, 0.5]
    kw: dict[str, Any] = {"edges": {key: {"edges_best": cuts} for key in vc.MARKETS}}
    res = vf.run(tmp_path, tmp_path / "h.csv", every=20, fit_offset=1, offsets=(3, 7), read_before=(1,), **kw)
    json.dumps(res)
    assert set(res["score"]) == {f"M{i}" for i in range(1, 8)}
    for m in res["markets"].values():
        assert m["skipped"] == {}
        assert m["hours"] >= 4
        assert m["grid"]["width"] in vf.WIDTHS
    assert "verdict" in vf.report(res)
    with pytest.raises(ValueError, match="read before"):
        vf.run(tmp_path, tmp_path / "h.csv", every=20, fit_offset=1, offsets=(1,), read_before=(1,), **kw)
    with pytest.raises(ValueError, match="development"):
        vf._hour(("BTC_USDT", "2023-09-01T00", str(tmp_path), "file://x", None))
