from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_shape as vs
from test_vortex_census import fake_hour, write_hours


def test_jump_chain_drops_stays() -> None:
    s = np.array([3, 3, 3, 5, 5, 3, 3, 4], dtype=np.int64)
    seq, idx = vs.jump_chain(s)
    assert seq.tolist() == [3, 5, 3, 4]
    assert idx.tolist() == [0, 3, 5, 7]


def test_shape_ids_cover_the_grid() -> None:
    edges = np.array([-0.5, -0.1, 0.1, 0.5])
    sp = np.array([0, 1, 2, 2], dtype=np.int64)
    imb = np.array([-0.9, 0.0, 0.0, 0.9])
    ids = vs.shape_ids(sp, imb, edges)
    assert ids.tolist() == [0 * 5 + 0, 1 * 5 + 2, 2 * 5 + 2, 2 * 5 + 4]
    assert vs.NSTATE == 15
    assert vs.PAIRS_UND == 105


def test_jump_stats_on_a_known_chain() -> None:
    seq = np.array([0, 1, 0, 2, 1, 0], dtype=np.int64)
    w = vs.jump_stats(seq)
    assert w["moves"] == 5
    assert w["states"] == 3
    assert w["pairs_und"] == 3  # {0,1} three times, {0,2} once, {1,2} once
    assert w["pairs_dir"] == 4  # 0>1, 1>0, 0>2, 2>1
    assert w["both_ways"] == pytest.approx(1 / 3)
    assert w["once"] == pytest.approx(2 / 3)
    assert w["returns"] == pytest.approx(1 / 4)  # only 0,1,0 returns among 4 triples
    assert np.isnan(vs.jump_stats(np.array([0, 1], dtype=np.int64))["returns"])


def test_move_windows() -> None:
    assert vs.move_windows(450, 200) == [(0, 201), (200, 401)]
    assert vs.move_windows(150, 200) == []


def test_pairs_dir_count_is_distinct_directed() -> None:
    w = vs.jump_stats(np.array([0, 1, 0, 1, 0], dtype=np.int64))
    assert w["pairs_dir"] == 2
    assert w["pairs_und"] == 1
    assert w["both_ways"] == 1.0
    assert w["five_plus"] == 0.0


def test_run_end_to_end_on_fake_hours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_hours(tmp_path / "h.csv", 48)
    monkeypatch.setattr(vc, "_hour", fake_hour)
    res = vs.run(tmp_path, tmp_path / "h.csv", every=6, offsets=(1, 4))
    assert set(res["markets"]) == set(vc.MARKETS)
    for m in res["markets"].values():
        assert m["census_hours"] >= 5
        assert 0 < m["stay_share"] < 1
        assert 0 <= m["chatter_share"] <= 1
        assert m["share_linf"] >= m["share_l1"]
        assert sum(m["spread_share"]) == pytest.approx(1.0)
        assert set(m["move_windows"]) == {"100", "200", "400", "800"}
        assert m["time_windows"]["300"]["windows"] > 0
    json.dumps(res)
    assert set(res["score"]) == {"D1", "D2", "D3", "D4", "D5", "D6", "D7"}
    assert vs.report(res)


def test_score_reads_the_bands() -> None:
    def market(
        moves: float, pairs: float, once: float, both: float, chat: float, price: float, inv: float
    ) -> dict[str, Any]:
        return {
            "time_windows": {"300": {"moves": {"median": moves}, "pairs_und": {"median": pairs}}},
            "move_windows": {"200": {"once": {"median": once}, "both_ways": {"median": both}}},
            "chatter_share": chat,
            "price_share_of_moves": price,
            "mid_changes_invisible": inv,
        }

    good = market(100, 40, 0.2, 0.7, 0.4, 0.3, 0.3)
    s = vs.score({"markets": {"BTC_USDT": good, "ETH_USDT": dict(good)}})
    assert all(s.values())
    bad = market(900, 90, 0.6, 0.3, 0.1, 0.9, 0.0)
    s2 = vs.score({"markets": {"BTC_USDT": bad, "ETH_USDT": dict(bad)}})
    assert not any(s2.values())
