from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.data_ingestion.gate_orderbook_file import iter_orderbook_file
from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_depth as vd
from mmlab.mftda import vortex_shape as vs
from test_vortex_census import H0, synth_file, write_hours

EDGES = np.array([-0.5, -0.1, 0.1, 0.5])


def fake_depth_hour(task: tuple[str, str, str, str]) -> dict[str, Any]:
    market, hour, _, _ = task
    rng = np.random.default_rng(abs(hash((market, hour))) % 2**32)
    n = vc.SLOTS - 1
    imb = np.cumsum(rng.normal(0, 0.05, n)).clip(-1, 1)
    deep = (0.6 * imb + np.cumsum(rng.normal(0, 0.03, n))).clip(-1, 1)
    return {
        "market": market,
        "hour": hour,
        "ok": True,
        "tick": "0.1",
        "dm": np.full(n, 2, dtype=np.int8),
        "sp": np.zeros(n, dtype=np.int8),
        "imb": imb.astype(np.float32),
        "deep": deep.astype(np.float32),
    }


def test_depth_states_agree_with_the_census_on_the_top_of_the_book(tmp_path: Path) -> None:
    p = synth_file(tmp_path)
    hour_us = int(H0.timestamp()) * 1_000_000
    ref = vc.hour_states(iter_orderbook_file(p, "futures"), hour_us)
    hs = vd.depth_states(iter_orderbook_file(p, "futures"), hour_us)
    assert hs["clean"]
    for k in ("bid", "ask", "qb", "qa"):
        np.testing.assert_array_equal(hs[k], ref[k])
    assert (hs["db"] >= 0).all()
    assert (hs["da"] >= 0).all()
    assert hs["db"].sum() > 0  # the synthetic book has levels below the best
    imb = vd.deep_imbalance(hs["db"], hs["da"])
    assert len(imb) == vc.SLOTS - 1
    assert np.abs(imb).max() <= 1.0


def test_deep_imbalance_is_zero_where_both_sides_are_empty() -> None:
    db = np.array([0.0, 3.0, 0.0, 1.0])
    da = np.array([0.0, 1.0, 2.0, 0.0])
    np.testing.assert_allclose(vd.deep_imbalance(db, da), [0.5, -1.0, 1.0])
    np.testing.assert_allclose(vd.deep_imbalance(np.zeros(3), np.zeros(3)), [0.0, 0.0])


def test_the_hour_task_reads_a_file_and_rejects_held_out_hours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = synth_file(tmp_path)
    monkeypatch.setattr(vd, "fetch", lambda ref, root: p)
    r = vd._hour(("BTC_USDT", "2022-03-05T12", str(tmp_path / "root"), "file://x"))
    assert r["ok"]
    assert r["deep"].dtype == np.float32
    assert len(r["deep"]) == len(r["imb"]) == vc.SLOTS - 1
    with pytest.raises(ValueError, match="development"):
        vd._hour(("BTC_USDT", "2023-09-01T00", str(tmp_path / "root"), "file://x"))


def test_depth_ids_and_the_two_readings() -> None:
    rng = np.random.default_rng(4)
    n = 4000
    r = {
        "imb": np.cumsum(rng.normal(0, 0.05, n)).clip(-1, 1).astype(np.float32),
        "deep": np.cumsum(rng.normal(0, 0.05, n)).clip(-1, 1).astype(np.float32),
    }
    plain = vd.depth_ids("plain", r, EDGES, EDGES)
    assert np.min(plain) >= 0
    assert np.max(plain) < vd.NSTATE
    held = vd.depth_ids("hyst10", r, EDGES, EDGES)
    assert np.sum(held[1:] != held[:-1]) <= np.sum(plain[1:] != plain[:-1])
    with pytest.raises(ValueError, match="nope"):
        vd.bins_for("nope", r["imb"].astype(np.float64), EDGES)


def test_lag_corr_finds_a_known_shift() -> None:
    rng = np.random.default_rng(5)
    x = np.cumsum(rng.normal(size=3000))
    y = np.r_[np.zeros(3), x[:-3]]  # y(t + 3) = x(t)
    c = vd.lag_corr(x, y)
    assert vd.LAGS[int(np.nanargmax(c))] == 3
    assert max(c) > 0.99
    assert np.isnan(vd.lag_corr(np.ones(50), x[:50])[0])


def test_hour_census_counts_moves_by_coordinate() -> None:
    # bins of the two imbalances: (0,0) (1,0) (1,1) (0,0) (2,2) (2,2) (2,1)
    b1 = np.array([0, 1, 1, 0, 2, 2, 2])
    b2 = np.array([0, 0, 1, 0, 2, 2, 1])
    centres = np.array([-0.8, -0.3, 0.0, 0.3, 0.8])[: len(EDGES) + 1]
    n = 6500
    reps = n // len(b1) + 1
    r = {"imb": centres[np.tile(b1, reps)[:n]], "deep": centres[np.tile(b2, reps)[:n]]}
    h = vd.hour_census(r, "plain", EDGES, EDGES)
    assert h["n_moves"] > 0
    assert h["moves_both"] <= h["moves_best"]
    assert h["moves_both"] <= h["moves_deep"]
    assert h["l1_le1"] <= h["linf_le1"] <= h["n_moves"]
    assert sum(h["visits"]) == h["n_moves"] + 1


def test_jump_stats_default_is_the_15_state_count() -> None:
    seq = np.array([0, 1, 0, 2, 1, 1][:5], dtype=np.int64)
    assert vs.jump_stats(seq) == vs.jump_stats(seq, vs.NSTATE)


def test_run_end_to_end_on_fake_hours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_hours(tmp_path / "h.csv", 48)
    monkeypatch.setattr(vd, "_hour", fake_depth_hour)
    res = vd.run(tmp_path, tmp_path / "h.csv", every=6, offsets=(1, 4))
    for m in res["markets"].values():
        assert set(m["variants"]) == set(vd.VARIANTS)
        assert m["variants"]["plain"]["effective_states"] > 1.0
        assert len(m["lag_corr"]["mean"]) == len(vd.LAGS)
        assert m["lag_corr"]["hours"] >= 5
    json.dumps(res)
    assert set(res["score"]) == {f"G{i}" for i in range(1, 9)}
    assert vd.report(res)


def test_score_reads_the_bands() -> None:
    def plain(ret: float, pairs: float, deep: float, both: float, eff: float, l1: float) -> dict[str, Any]:
        return {
            "chatter_share": ret,
            "effective_states": eff,
            "share_l1": l1,
            "share_move_deep": deep,
            "share_move_both": both,
            "time_windows": {"300": {"pairs_und": {"median": pairs}}},
        }

    ok = {"variants": {"plain": plain(0.40, 40.0, 0.3, 0.1, 12.0, 0.7)}}
    s = vd.score({"markets": {"BTC_USDT": ok, "ETH_USDT": ok}})
    assert [k for k, v in s.items() if not v] == ["G7"]  # returns 0.40 is not below 0.25
    low = {"variants": {"plain": plain(0.2, 40.0, 0.3, 0.1, 12.0, 0.7)}}
    s2 = vd.score({"markets": {"BTC_USDT": low, "ETH_USDT": low}})
    assert s2["G7"]
    assert not s2["G1"]
    few = {"variants": {"plain": plain(0.40, 20.0, 0.1, 0.3, 5.0, 0.4)}}
    s3 = vd.score({"markets": {"BTC_USDT": few, "ETH_USDT": few}})
    assert not any(s3[k] for k in ("G3", "G4", "G5", "G6", "G8"))
    assert s3["G2"]
