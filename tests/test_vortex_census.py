from __future__ import annotations

import csv
import gzip
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from _gate_synth import SynthMarket
from mmlab.data_ingestion.gate_orderbook_file import iter_orderbook_file
from mmlab.mftda import vortex_census as vc
from mmlab.orderbook.l2 import L2Book

H0 = datetime(2022, 3, 5, 12, tzinfo=UTC)


def test_tick_of_is_the_gcd_of_the_prices() -> None:
    b = L2Book()
    for p in ("100.5", "100.0", "99.5"):
        b.set_level("bid", Decimal(p), Decimal(1))
    for p in ("101.5", "103.0"):
        b.set_level("ask", Decimal(p), Decimal(1))
    assert vc.tick_of(b) == Decimal("0.5")
    c = L2Book()
    c.set_level("bid", Decimal("2000.01"), Decimal(1))
    c.set_level("ask", Decimal("2000.02"), Decimal(1))
    c.set_level("ask", Decimal("2000.04"), Decimal(1))
    assert vc.tick_of(c) == Decimal("0.01")
    d = L2Book()  # a thin book gives a multiple of the tick: why the census checks the tick across hours
    d.set_level("bid", Decimal("2000.01"), Decimal(1))
    d.set_level("ask", Decimal("2000.04"), Decimal(1))
    assert vc.tick_of(d) == Decimal("0.03")
    with pytest.raises(ValueError, match="empty"):
        vc.tick_of(L2Book())


def test_steps_round_clip_and_bin() -> None:
    bid = np.array([100, 100, 101, 101, 99, 99, 99])
    ask = np.array([101, 102, 102, 104, 103, 103, 103])
    qb = np.array([1.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0])
    qa = np.array([1.0, 3.0, 1.0, 1.0, 0.0, 3.0, 2.0])
    dm, sp, imb = vc.steps(bid, ask, qb, qa)
    # mid 100.5 101 101.5 102.5 101 101 101: changes +0.5 +0.5 +1 -1.5 0 0 (ties go away from zero)
    assert dm.tolist() == [2 + 1, 2 + 1, 2 + 1, 2 - 2, 2, 2]
    assert sp.tolist() == [1, 0, 2, 2, 2, 2]  # spreads 2 1 3 4(clipped) 4 4
    np.testing.assert_allclose(imb, [-0.5, 0.5, 0.0, 0.0, -0.5, 0.0])


def test_edges_and_state_ids_have_equal_frequency() -> None:
    rng = np.random.default_rng(1)
    imb = rng.uniform(-1, 1, 50_000)
    e = vc.edges_of(imb)
    ids = vc.state_ids(np.full(len(imb), 2), np.full(len(imb), 1), imb, e)
    ib = vc.coords(ids)[2]
    np.testing.assert_allclose(np.bincount(ib, minlength=5) / len(ib), 0.2, atol=0.01)
    assert set(vc.coords(ids)[0].tolist()) == {2}
    assert np.min(ids) >= 0
    assert np.max(ids) < vc.NSTATE


def test_window_stats_on_a_known_sequence() -> None:
    s = np.array([0, 0, 1, 1, 0, 2, 2, 2, 1, 0], dtype=np.int64)
    w = vc.window_stats(s)
    assert w["steps"] == 9
    assert w["moves"] == 5  # 0>1, 1>0, 0>2, 2>1, 1>0
    assert w["self_share"] == pytest.approx(4 / 9)
    assert w["states"] == 3
    assert w["pairs_und"] == 3  # {0,1} crossed 3 times, {0,2} once, {1,2} once
    assert w["pairs_dir"] == 4  # 0>1, 1>0, 0>2, 2>1
    assert w["both_ways"] == pytest.approx(1 / 3)
    assert w["once"] == pytest.approx(2 / 3)
    assert w["twice"] == 0.0
    assert w["five_plus"] == 0.0


def test_windows_do_not_overlap_and_stay_inside_the_hour() -> None:
    n = vc.SLOTS - 1
    for w_s in vc.WINDOWS_S:
        ws = list(vc.windows(n, w_s))
        assert ws[0][0] == vc.HEAD_S * 10
        assert all(b - a == w_s * 10 for a, b in ws)
        assert all(ws[i][1] == ws[i + 1][0] for i in range(len(ws) - 1))
        assert ws[-1][1] <= n
    assert len(list(vc.windows(n, 900))) == 3


def test_locality_counts_moves_only() -> None:
    def sid(a: int, b: int, c: int) -> int:
        return int(np.ravel_multi_index((a, b, c), vc.SHAPE))

    s = np.array([sid(2, 1, 2), sid(2, 1, 2), sid(2, 1, 3), sid(3, 1, 3), sid(3, 1, 0), sid(3, 2, 0)])
    lo = vc.locality([s])
    # moves: (0,0,+1) L1, (+1,0,0) L1, (0,0,-3) outside, (0,+1,0) L1
    assert lo["moves"] == 4
    assert lo["share_l1"] == pytest.approx(3 / 4)
    assert lo["share_linf"] == pytest.approx(3 / 4)
    assert lo["share_imb_jump"] == pytest.approx(1 / 4)
    assert lo["outside_linf"][0]["change"] == [0, 0, -3]


def test_diagonal_moves_are_outside_the_l1_rule_only() -> None:
    a = int(np.ravel_multi_index((2, 1, 2), vc.SHAPE))
    b = int(np.ravel_multi_index((3, 2, 2), vc.SHAPE))
    lo = vc.locality([np.array([a, b])])
    assert lo["share_l1"] == 0.0
    assert lo["share_linf"] == 1.0


def test_plateau() -> None:
    assert vc.plateau({"30-60": 0.9, "60-120": 0.5, "120-300": 0.05, "300-600": 0.02}) == "120"
    assert vc.plateau({"30-60": 0.9, "60-120": 0.05, "120-300": 0.3}) is None


def synth_file(tmp: Path, seed: int = 3, steps: int = 20000) -> Path:
    rows = SynthMarket("futures", seed=seed).hour(int(H0.timestamp()), steps=steps)
    p = tmp / f"book{seed}.csv.gz"
    with gzip.open(p, "wt") as fh:
        fh.write("\n".join(rows) + "\n")
    return p


def test_hour_states_from_a_synthetic_file(tmp_path: Path) -> None:
    p = synth_file(tmp_path)
    hs = vc.hour_states(iter_orderbook_file(p, "futures"), int(H0.timestamp()) * 1_000_000)
    assert hs["clean"]
    assert Decimal(hs["tick"]) == Decimal("0.00000001")
    assert len(hs["bid"]) == vc.SLOTS
    assert (hs["ask"] > hs["bid"]).all()
    assert (hs["qb"] > 0).all()
    dm, sp, imb = vc.steps(hs["bid"], hs["ask"], hs["qb"], hs["qa"])
    assert len(dm) == len(sp) == len(imb) == vc.SLOTS - 1
    assert np.min(dm) >= 0
    assert np.max(dm) <= 4
    assert np.max(sp) <= 2
    assert np.abs(imb).max() <= 1.0


def test_hour_task_reads_a_file_and_rejects_held_out_hours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = synth_file(tmp_path)
    monkeypatch.setattr(vc, "fetch", lambda ref, root: p)
    r = vc._hour(("BTC_USDT", "2022-03-05T12", str(tmp_path / "root"), "file://x"))
    assert r["ok"]
    assert r["dm"].dtype == np.int8
    assert len(r["imb"]) == vc.SLOTS - 1
    monkeypatch.setattr(vc, "fetch", lambda ref, root: None)
    assert vc._hour(("BTC_USDT", "2022-03-05T12", str(tmp_path / "root"), "file://x"))["error"] == "missing"
    with pytest.raises(ValueError, match="development"):
        vc._hour(("BTC_USDT", "2023-09-01T00", str(tmp_path / "root"), "file://x"))
    with pytest.raises(ValueError, match="development"):
        vc._hour(("BTC_USDT", "2021-07-31T23", str(tmp_path / "root"), "file://x"))


def write_hours(path: Path, n: int) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["market", "hour", "period", "good"])
        for m in vc.MARKETS:
            for i in range(n):
                good = "true" if i % 7 else "false"
                w.writerow([m, f"2022-01-{1 + i // 24:02d}T{i % 24:02d}", "development", good])
        w.writerow(["BTC_USDT", "2023-09-01T00", "holdout", "true"])


def test_good_hours_and_pick(tmp_path: Path) -> None:
    write_hours(tmp_path / "h.csv", 48)
    hs = vc.good_hours(tmp_path / "h.csv", "BTC_USDT")
    assert hs == sorted(hs)
    assert len(hs) == 48 - 7  # i = 0, 7, ..., 42 are not good
    assert "2023-09-01T00" not in hs
    assert vc.pick(hs, 1, 10) == hs[1::10]


def fake_hour(task: tuple[str, str, str, str]) -> dict[str, Any]:
    market, hour, _, _ = task
    rng = np.random.default_rng(abs(hash((market, hour))) % 2**32)
    n = vc.SLOTS - 1
    dm = np.clip(2 + np.round(rng.normal(0, 0.6, n)), 0, 4).astype(np.int8)
    sp = rng.choice([0, 1, 2], n, p=[0.7, 0.25, 0.05]).astype(np.int8)
    imb = np.cumsum(rng.normal(0, 0.05, n)).clip(-1, 1).astype(np.float32)
    return {"market": market, "hour": hour, "ok": True, "tick": "0.1", "dm": dm, "sp": sp, "imb": imb}


def test_run_end_to_end_on_fake_hours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_hours(tmp_path / "h.csv", 48)
    monkeypatch.setattr(vc, "_hour", fake_hour)
    res = vc.run(tmp_path, tmp_path / "h.csv", every=6, offsets=(1, 4))
    assert set(res["markets"]) == set(vc.MARKETS)
    for m in res["markets"].values():
        assert m["fit_hours"] >= 5
        assert m["census_hours"] >= 5
        assert m["tick"] == "0.1"
        assert m["tick_share"] == 1.0
        assert sum(m["bin_share_census"]) == pytest.approx(1.0)
        w = m["windows"]["300"]
        assert w["windows"] == m["census_hours"] * 11
        assert w["pairs_und"]["median"] > 0
        assert set(m["elasticity"]) == {"30-60", "60-120", "120-300", "300-600", "600-900"}
    json.dumps(res)  # serialisable
    assert set(res["score"]) >= {"C1", "C2", "C3", "C4", "C5", "C6", "C7", "plateau"}
    assert vc.report(res)


def test_fit_and_census_hours_are_disjoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_hours(tmp_path / "h.csv", 48)
    seen: list[tuple[str, str]] = []

    def spy(task: tuple[str, str, str, str]) -> dict[str, Any]:
        seen.append((task[0], task[1]))
        return fake_hour(task)

    monkeypatch.setattr(vc, "_hour", spy)
    vc.run(tmp_path, tmp_path / "h.csv", every=6, offsets=(1, 4))
    assert seen
    assert len(seen) == len(set(seen))  # no hour is read twice, so none is in both sets
    with pytest.raises(AssertionError):
        vc.run(tmp_path, tmp_path / "h.csv", every=6, offsets=(1, 1))


def test_score_reads_the_bands() -> None:
    def market(
        self_share: float, pairs: float, linf: float, l1: float, once: float, e: float
    ) -> dict[str, Any]:
        return {
            "self_share_hours": {"median": self_share},
            "windows": {"300": {"pairs_und": {"median": pairs}, "once": {"median": once}}},
            "locality": {"share_linf": linf, "share_l1": l1},
            "elasticity": {"300-600": e, "600-900": e},
            "tick_share": 1.0,
            "bin_share_census": [0.2] * 5,
        }

    good = market(0.7, 300, 0.8, 0.4, 0.4, 0.3)
    res = {"markets": {"BTC_USDT": good, "ETH_USDT": dict(good)}}
    s = vc.score(res)
    assert all(s[k] for k in ("C1", "C2", "C3", "C4", "C5", "C6", "C7"))
    assert not s["step2_lattice_is_the_real_graph"]
    bad = market(0.3, 3000, 0.99, 0.95, 0.1, 0.05)
    s2 = vc.score({"markets": {"BTC_USDT": bad, "ETH_USDT": dict(bad)}})
    assert not any(s2[k] for k in ("C1", "C2", "C3", "C4", "C5"))
    assert s2["step2_lattice_is_the_real_graph"]
