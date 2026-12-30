from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_filter as vf
from mmlab.mftda import vortex_shape as vs
from test_vortex_census import fake_hour, write_hours

EDGES = np.array([-0.5, -0.1, 0.1, 0.5])


def test_hysteresis_removes_chatter_at_an_edge_and_keeps_real_moves() -> None:
    chatter = np.array([0.09, 0.11, 0.09, 0.11, 0.09, 0.11])  # around the edge at 0.1
    plain = np.searchsorted(EDGES, chatter, side="right")
    assert len(set(plain.tolist())) == 2
    held = vf.hysteresis_bins(chatter, EDGES, 0.04)
    assert len(set(held.tolist())) == 1
    real = np.array([0.0, 0.0, 0.2, 0.2, 0.0])  # crosses 0.1 by 0.1 and comes back
    h = vf.hysteresis_bins(real, EDGES, 0.04)
    assert h.tolist() == [2, 2, 3, 3, 2]


def test_hysteresis_with_zero_margin_is_the_plain_bin() -> None:
    rng = np.random.default_rng(2)
    x = rng.uniform(-1, 1, 5000)
    np.testing.assert_array_equal(vf.hysteresis_bins(x, EDGES, 0.0), np.searchsorted(EDGES, x, side="right"))


def test_hysteresis_returns_to_a_far_bin() -> None:
    x = np.array([-0.9, -0.9, 0.9, 0.9])
    assert vf.hysteresis_bins(x, EDGES, 0.04).tolist() == [0, 0, 4, 4]


def test_debounce_ignores_a_single_step() -> None:
    s = np.array([1, 1, 2, 1, 1, 3, 3, 1], dtype=np.int64)
    assert vf.debounce(s).tolist() == [1, 1, 1, 1, 1, 1, 3, 3]
    assert vf.debounce(np.array([4], dtype=np.int64)).tolist() == [4]


def test_ids_for_variants_and_unknown() -> None:
    rng = np.random.default_rng(3)
    n = 2000
    r = {
        "sp": rng.choice([0, 1, 2], n).astype(np.int8),
        "imb": np.cumsum(rng.normal(0, 0.05, n)).clip(-1, 1).astype(np.float32),
    }
    plain = vf.ids_for("plain", r, EDGES)
    assert np.max(plain) < vs.NSTATE
    for v in ("hyst10", "hyst15", "debounce2"):
        ids = vf.ids_for(v, r, EDGES)
        assert len(ids) == n
        assert np.sum(ids[1:] != ids[:-1]) <= np.sum(plain[1:] != plain[:-1])
    with pytest.raises(ValueError, match="nope"):
        vf.ids_for("nope", r, EDGES)
    assert vf.MARGINS["hyst10"] == pytest.approx(0.04)
    assert vf.MARGINS["hyst15"] == pytest.approx(0.06)


def test_refactored_census_keeps_the_plain_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_hours(tmp_path / "h.csv", 48)
    monkeypatch.setattr(vc, "_hour", fake_hour)
    hs = vc.good_hours(tmp_path / "h.csv", "BTC_USDT")
    rows = [fake_hour(("BTC_USDT", h, "", "")) for h in hs]
    fit, cen = rows[:8], rows[8:16]
    a = vs.census_market(fit, cen)
    b = vs.census_market(fit, cen, ids_fn=lambda r, e: vf.ids_for("plain", r, e))
    assert a["chatter_share"] == b["chatter_share"]
    assert a["move_windows"] == b["move_windows"]
    assert sum(a["visit_share"]) == pytest.approx(1.0)
    assert 1.0 <= a["effective_states"] <= vs.NSTATE


def test_invisible_stats_counts_parallel_shifts() -> None:
    n = vc.SLOTS - 1
    sp = np.zeros(n, dtype=np.int8)  # one tick everywhere
    imb = np.zeros(n, dtype=np.float32)
    dm = np.full(n, 2, dtype=np.int8)
    dm[1000], dm[2000], dm[3000] = 3, 1, 3  # three changes of the mid with the shape as it was
    sp[2990:3010] = 2  # a spread of 3 ticks or more around the third (the shape is as it was there)
    r = {"sp": sp, "imb": imb, "dm": dm}
    st = vf.invisible_stats([r], EDGES)
    assert st["invisible"] == 3
    assert st["at_spread_le2"] == pytest.approx(2 / 3)
    assert st["up_share"] == pytest.approx(2 / 3)


def test_run_end_to_end_on_fake_hours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_hours(tmp_path / "h.csv", 48)
    monkeypatch.setattr(vc, "_hour", fake_hour)
    res = vf.run(tmp_path, tmp_path / "h.csv", every=6, offsets=(1, 4))
    for m in res["markets"].values():
        assert set(m["variants"]) == set(vf.VARIANTS)
        assert m["variants"]["plain"]["chatter_share"] >= m["variants"]["debounce2"]["chatter_share"] - 1.0
        assert m["invisible_plain"]["invisible"] > 0
    json.dumps(res)
    assert set(res["score"]) == {"F1", "F2", "F3", "F4", "F5"}
    assert vf.report(res)


def test_score_reads_the_bands() -> None:
    def variant(ret: float, once: float = 0.2, both: float = 0.7, eff: float = 6.0) -> dict[str, Any]:
        return {
            "chatter_share": ret,
            "effective_states": eff,
            "move_windows": {"200": {"once": {"median": once}, "both_ways": {"median": both}}},
        }

    good = {
        "variants": {
            "plain": variant(0.5),
            "hyst10": variant(0.40),
            "hyst15": variant(0.35),
            "debounce2": variant(0.2),
        }
    }
    s = vf.score({"markets": {"BTC_USDT": good, "ETH_USDT": good}})
    assert all(s.values())
    bad = {
        "variants": {
            "plain": variant(0.5, eff=12.0),
            "hyst10": variant(0.2),
            "hyst15": variant(0.4),
            "debounce2": variant(0.4, once=0.5, both=0.3),
        }
    }
    s2 = vf.score({"markets": {"BTC_USDT": bad, "ETH_USDT": bad}})
    assert not any(s2.values())
