from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mmlab.mftda import binance_explore as be
from mmlab.mftda import binance_ratio as br
from mmlab.mftda import binance_targets as bt
from mmlab.topology.regime_lab import auc

sys.path.insert(0, str(Path(__file__).parent))
from test_binance_explore import make_processed


def test_log_ratio() -> None:
    xf = np.ones((4, len(be.FRAME_COLS)))
    xf[:, br.E_COL] = [2.0, 0.0, 3.0, 1.0]
    xf[:, br.DA_COL] = [0.5, 1.0, -1.0, 4.0]
    lr = br.log_ratio(xf)
    assert lr[0] == pytest.approx(math.log(4.0))
    assert math.isnan(lr[1])
    assert math.isnan(lr[2])
    assert lr[3] == pytest.approx(math.log(0.25))
    assert be.FRAME_COLS[br.E_COL] == "f_h1_entropy"
    assert be.FRAME_COLS[br.DA_COL] == "f_delta_alpha"
    assert be.BASE_COLS[br.VOL_COL] == "b_ewma_vol"


def test_designs() -> None:
    xb, xf, lr = np.zeros((3, 13)), np.ones((3, 16)), np.array([1.0, 2.0, 3.0])
    d = br.designs(xb, xf, lr)
    assert set(d) == set(br.MODELS)
    assert d["ratio"].shape == (3, 1)
    assert d["stats+ratio"].shape == (3, 14)
    np.testing.assert_array_equal(d["framework+ratio"][:, -1], lr)


def test_split_scores() -> None:
    p = np.array([[0.6, 0.1, 0.3], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7], [0.5, 0.2, 0.3]])
    y = np.array([0, 1, 2, 2])
    hit, ext, size = br.split_scores(p, y)
    np.testing.assert_array_equal(ext, [True, False, True, True])
    np.testing.assert_array_equal(hit[ext], [1.0, 1.0, 0.0])  # the last says down when it went up
    assert size == pytest.approx(auc(p[:, 0] + p[:, 2], ext.astype(np.int64)))


@pytest.fixture(scope="module")
def small(tmp_path_factory: pytest.TempPathFactory) -> tuple[pl.DataFrame, Path]:
    proc = tmp_path_factory.mktemp("proc")
    make_processed(proc, {"AUSDT": 1, "BUSDT": 2}, 640)
    return be.build_features(["AUSDT", "BUSDT"], proc, 1, window=48), proc


def test_run(small: tuple[pl.DataFrame, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    df, proc = small
    monkeypatch.setattr(bt, "MIN_TRAIN_PER_SYMBOL", 30)
    res = br.run(df, proc, boots=20)
    d = res["diagnostics"]["4h"]
    assert d["windows"] > 0
    assert -1 <= d["spearman_with_vol"] <= 1
    c = res["drawdown"]["4h 1d 5%"]
    assert c["decisions"] > 0
    assert set(c["log_loss"]) == {*br.MODELS, "constant"}
    for a, b in br.PAIRS:
        assert c[f"{a}_over_{b}"]["gain"] == pytest.approx(c["log_loss"][b] - c["log_loss"][a])
    t, y, _, xf, _ = be.cell_data(df, "4h", 1, 0.05)
    lr = br.log_ratio(xf)
    ok = np.isfinite(lr)
    test = (t[ok] >= be.year_start_ms(2021)) & (t[ok] < be.year_start_ms(2022))
    assert c["alone_auc"] == pytest.approx(auc(lr[ok][test], y[ok][test]))
    dc = res["direction"]["1d 1d"]
    assert dc["decisions"] > 0
    for m in br.MODELS:
        r = dc["models"][m]
        assert 0 <= r["sign_accuracy"] <= 1
        assert dc[f"{m}_sign_over_half"]["gain"] == pytest.approx(r["sign_accuracy"] - 0.5)
    acc = {m: dc["models"][m]["accuracy"] for m in br.MODELS}
    g = dc["stats+ratio_minus_stats_accuracy"]["gain"]
    assert g == pytest.approx(acc["stats+ratio"] - acc["stats"])
    out = br.compact(res)
    assert "sign among extremes" in out
    late = df.with_columns(pl.lit(be.DEV_END_MS).alias("t_ms"))
    with pytest.raises(ValueError, match="holdout"):
        br.run(late, proc, boots=5)


def test_entropy_variant(small: tuple[pl.DataFrame, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    df, proc = small
    monkeypatch.setattr(bt, "MIN_TRAIN_PER_SYMBOL", 30)
    xb, xf = np.zeros((3, 13)), np.ones((3, 16))
    xf[:, br.E_COL] = [1.0, 2.0, 4.0]
    xf[:, br.DA_COL] = [0.5, 0.5, 2.0]
    d = br.designs(xb, xf, br.log_ratio(xf), "entropy")
    assert set(d) == set(br.ENTROPY_MODELS)
    np.testing.assert_allclose(d["entropy"][:, 0], np.log([1.0, 2.0, 4.0]))
    np.testing.assert_allclose(d["pair"][:, 1], np.log([0.5, 0.5, 2.0]))
    assert d["stats+pair"].shape == (3, 15)
    res = br.run(df, proc, boots=10, variant="entropy")
    assert res["variant"] == "entropy"
    c = res["drawdown"]["4h 7d 10%"]
    assert set(c["log_loss"]) == {*br.ENTROPY_MODELS, "constant"}
    t, y, _, xf2, _ = be.cell_data(df, "4h", 7, 0.10)
    ok = np.isfinite(br.log_ratio(xf2))
    test = (t[ok] >= be.year_start_ms(2021)) & (t[ok] < be.year_start_ms(2022)) & (t[ok] + 7 * be.DAY_MS > 0)
    keep = test & np.isfinite(np.log(xf2[ok, br.E_COL]))
    assert c["alone_auc"] == pytest.approx(auc(np.log(xf2[ok, br.E_COL])[keep], y[ok][keep]))
    dc = res["direction"]["4h 1d"]
    assert "stats+pair_minus_stats_sign" in dc
    assert "pair_minus_constant_sign" not in dc
    out = br.compact(res)
    assert "log E(D) and log Delta alpha" in out
    assert "entropy alone AUC" in out


def test_main(small: tuple[pl.DataFrame, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    df, proc = small
    monkeypatch.setattr(bt, "MIN_TRAIN_PER_SYMBOL", 30)
    feats = tmp_path / "f.parquet"
    df.write_parquet(feats)
    out = tmp_path / "r.json"
    assert br.main([str(feats), str(proc), "--boots", "10", "--out", str(out)]) == 0
    assert set(json.loads(out.read_text())) == {"variant", "ridges", "diagnostics", "drawdown", "direction"}
    out2 = tmp_path / "e.json"
    assert br.main([str(feats), str(proc), "--boots", "10", "--variant", "entropy", "--out", str(out2)]) == 0
    assert json.loads(out2.read_text())["variant"] == "entropy"
