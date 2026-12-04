from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mmlab.mftda import binance_boost as bb
from mmlab.mftda import binance_explore as be
from mmlab.mftda import binance_targets as bt
from mmlab.topology.regime_lab import auc

sys.path.insert(0, str(Path(__file__).parent))
from test_binance_explore import make_processed

D = be.DAY_MS


def test_inner_split_keeps_validation_labels_out_of_training() -> None:
    t = (be.year_start_ms(2020) + D * np.repeat(np.arange(100), 3)).astype(np.int64)
    inner, val = bb.inner_split(t, 7)
    cut = int(np.min(t[val]))
    assert val.sum() == pytest.approx(0.2 * len(t), abs=3)
    assert np.all(t[val] >= cut)
    assert np.all(t[inner] + 7 * D <= cut)  # no inner label reaches into the validation days
    assert not np.any(inner & val)
    assert (~inner & ~val).sum() == 3 * 6  # the embargo: days whose 7-day label crosses the cut


def test_params_and_losses() -> None:
    assert bb.params(2, 3, 1)["objective"] == "binary:logistic"
    p3 = bb.params(3, 2, 1)
    assert p3["objective"] == "multi:softprob"
    assert p3["num_class"] == 3
    assert "subsample" not in p3
    assert "colsample_bytree" not in p3
    y = np.array([1, 0])
    np.testing.assert_allclose(bb.binary_loss(np.array([0.8, 0.8]), y), [-np.log(0.8), -np.log(0.2)])
    p = np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]])
    np.testing.assert_allclose(bb.class_loss(p, np.array([2, 0])), [-np.log(0.5), -np.log(0.6)])
    assert bb.lowest({0.1: np.array([2.0]), 1.0: np.array([1.0])}) == 1.0
    assert bb.candidate({"gain": 0.006, "lo": 0.001})
    assert not bb.candidate({"gain": 0.004, "lo": 0.001})
    assert not bb.candidate({"gain": 0.02, "lo": -0.001})
    assert bb.CELLS_IN_FAMILY == 10
    assert pytest.approx(0.995) == bb.LEVEL


def _xor(n_days: int, per_day: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = (be.year_start_ms(2020) + D * np.repeat(np.arange(n_days), per_day)).astype(np.int64)
    x = rng.uniform(-1, 1, (len(t), 3))
    y = ((x[:, 0] * x[:, 1]) > 0).astype(np.int64)  # an interaction no linear model can see
    return t, x, y


def test_boosting_finds_an_interaction_that_a_linear_model_cannot(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bb, "MAX_ROUNDS", 300)
    t, x, y = _xor(1096, 4, 1)  # 2020-2022
    p, mask, chosen = bb.walk_forward_binary(t, x, y, 1, 7, years=(2021, 2022))
    assert np.all(~mask[t < be.year_start_ms(2021)])
    assert mask[t >= be.year_start_ms(2021)].all()
    assert set(chosen) == {"2021", "2022"}
    assert all(c["depth"] in bb.DEPTHS and c["rounds"] >= 1 for c in chosen.values())
    assert auc(p[mask], y[mask]) > 0.9
    lin, lmask = be.walk_forward(t, x, y, 1, years=(2021, 2022))
    assert auc(lin[lmask], y[lmask]) < 0.6
    again, _, _ = bb.walk_forward_binary(t, x, y, 1, 7, years=(2021, 2022))
    np.testing.assert_array_equal(again[mask], p[mask])  # no sampling: the same fit twice


def test_fit_needs_every_class_in_both_splits() -> None:
    t, x, _ = _xor(100, 2, 2)
    y = np.zeros(len(t), dtype=np.int64)
    y[:20] = 1  # ones only early: none in the validation days
    assert bb.fit(x, y, t, 1, 2, 1) is None


def test_direction_walk_forward_uses_training_terciles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bb, "MAX_ROUNDS", 100)
    monkeypatch.setattr(bb, "DEPTHS", (2,))
    monkeypatch.setattr(bt, "MIN_TRAIN_PER_SYMBOL", 30)
    rng = np.random.default_rng(3)
    n_days = 731  # 2020-2021
    t = (be.year_start_ms(2020) + D * np.repeat(np.arange(n_days), 2)).astype(np.int64)
    sym = np.tile(np.array([0, 1]), n_days).astype(np.int64)
    x = rng.standard_normal((len(t), 2))
    r = 0.5 * x[:, 0] + rng.standard_normal(len(t))
    p, labels, chosen = bb.walk_forward_direction(t, sym, x, r, 1, 5, years=(2021,))
    test = t >= be.year_start_ms(2021)
    want = bt.terciles(r, sym, t + D <= be.year_start_ms(2021))
    np.testing.assert_array_equal(labels[test], want[test])
    assert np.all(labels[~test] == -1)
    np.testing.assert_allclose(p[test].sum(1), 1.0, atol=1e-6)
    assert set(chosen) == {"2021"}
    s = bb.direction_scores(p[test], labels[test])
    assert s["accuracy"] > 0.4  # x[:, 0] carries the sign of r
    assert s["sign_balanced_accuracy"] > 0.6


@pytest.fixture(scope="module")
def small(tmp_path_factory: pytest.TempPathFactory) -> tuple[pl.DataFrame, Path]:
    proc = tmp_path_factory.mktemp("proc")
    make_processed(proc, {"AUSDT": 1, "BUSDT": 2}, 640)
    return be.build_features(["AUSDT", "BUSDT"], proc, 1, window=48), proc


def test_run_and_main(
    small: tuple[pl.DataFrame, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df, proc = small
    monkeypatch.setattr(bt, "MIN_TRAIN_PER_SYMBOL", 30)
    monkeypatch.setattr(bb, "MAX_ROUNDS", 60)
    monkeypatch.setattr(bb, "DEPTHS", (2,))
    res = bb.run(df, proc, boots=20)
    assert set(res["drawdown"]) == {f"{b} {d}d {f:.0%}" for b in be.BARS for d, f in be.CELLS}
    assert set(res["direction"]) == {f"{b} {d}d" for b in be.BARS for d in bt.DIRECTION_DAYS}
    done = [c for c in [*res["drawdown"].values(), *res["direction"].values()] if "models" in c]
    assert done
    for c in done:
        g, m = c["gain"], c["models"]
        assert g["gain"] == pytest.approx(m["stats"]["log_loss"] - m["both"]["log_loss"])
        assert isinstance(c["candidate"], bool)
        assert c["stats_linear"]["ridge"] in be.L2_GRID
    assert isinstance(res["candidates"], list)
    assert "candidates:" in bb.compact(res)
    feats = tmp_path / "f.parquet"
    df.write_parquet(feats)
    out = tmp_path / "b.json"
    assert bb.main([str(feats), str(proc), "--boots", "10", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["config"]["min_gain"] == bb.MIN_GAIN
    late = df.with_columns(pl.lit(be.DEV_END_MS).alias("t_ms"))
    with pytest.raises(ValueError, match="holdout"):
        bb.run(late, proc, boots=5)
