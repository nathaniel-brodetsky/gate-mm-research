from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mmlab.mftda import binance_explore as be
from mmlab.mftda import binance_hurst as bh
from mmlab.mftda import binance_targets as bt

sys.path.insert(0, str(Path(__file__).parent))
from test_binance_explore import make_processed

D = be.DAY_MS


def test_balanced_accuracy_and_calls() -> None:
    up = np.array([True, True, True, False])
    assert bh.balanced_accuracy(np.array([True, True, True, True]), up) == pytest.approx(0.5)  # always up
    assert bh.balanced_accuracy(np.array([False] * 4), up) == pytest.approx(0.5)  # always down
    assert bh.balanced_accuracy(up.copy(), up) == pytest.approx(1.0)
    assert bh.balanced_accuracy(np.array([True, False, False, False]), up) == pytest.approx(0.5 * (1 / 3 + 1))
    assert math.isnan(bh.balanced_accuracy(np.array([True]), np.array([True])))
    c = bh.calls(np.array([0.1, 0.1, -0.1, -0.1]), np.array([0.6, 0.4, 0.6, 0.4]))
    assert c["hurst"].tolist() == [True, False, False, True]  # persistent: follow; anti-persistent: fade
    assert c["momentum"].tolist() == [True, True, False, False]
    assert c["reversal"].tolist() == [False, False, True, True]
    assert be.FRAME_COLS[bh.H2_COL] == "f_h_q+2"
    assert be.BASE_COLS[bh.GAP_COL] == "b_ma_gap"


def test_groups_use_earlier_years() -> None:
    y21 = be.year_start_ms(2021)
    t = np.concatenate([y21 - D * np.arange(90, 0, -1), y21 + D * np.arange(200)]).astype(np.int64)
    structure = np.concatenate([np.arange(90.0), np.full(200, 45.0)])
    g = bh.groups(t, structure, 1, years=(2021,))
    assert np.all(g[:90] == -1)
    q1, q2 = np.quantile(structure[:89], [1 / 3, 2 / 3])  # day -1 is within 1 day of 2021: left out
    assert q1 < 45 <= q2
    assert np.all(
        g[90:] == 1
    )  # cut by the earlier days only (with the 200 test days, 45 would be the low cut)


def test_bootstrap_and_candidate() -> None:
    rng = np.random.default_rng(1)
    n = 3000
    up = rng.random(n) < 0.5
    grp = rng.integers(0, 3, n)
    perfect = np.where(grp == 2, up, rng.random(n) < 0.5)  # knows the move only with the most structure
    pred = {"hurst": perfect, "momentum": rng.random(n) < 0.5, "reversal": rng.random(n) < 0.5}
    months = np.repeat(np.arange(30), 100)
    b = bh.bootstrap_ba(pred, up, grp, months, 200, 1)
    assert b["most/hurst"]["value"] == pytest.approx(1.0)
    assert b["most/hurst"]["lo"] > 0.9
    assert b["least/hurst"]["value"] == pytest.approx(bh.balanced_accuracy(perfect[grp == 0], up[grp == 0]))
    assert bh.candidate(b)
    everywhere = dict(pred, hurst=up.copy())  # as good with little structure as with much: no candidate
    assert not bh.candidate(bh.bootstrap_ba(everywhere, up, grp, months, 200, 3))
    blind = {k: rng.random(n) < 0.5 for k in bh.RULES}
    assert not bh.candidate(bh.bootstrap_ba(blind, up, grp, months, 200, 2))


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
    res = bh.run(df, proc, boots=30)
    c = res["cells"]["4h 1d"]
    a, big = c["all"], c["large"]
    assert a["decisions"] > big["decisions"] > 0
    t0, sym0, _, _, r0 = bt.direction_rows(df, proc, "4h", 1)
    lm = bh.large_moves(t0, sym0, r0, 1, years=(2021,))
    y = bt.terciles(r0, sym0, t0 + D <= be.year_start_ms(2021))
    in21 = (t0 >= be.year_start_ms(2021)) & (t0 < be.year_start_ms(2022))
    np.testing.assert_array_equal(lm[in21], y[in21] != 1)  # outer terciles: down and up
    assert sum(g["decisions"] for g in a["groups"].values()) == a["decisions"]
    t, _, xb, xf, r = bt.direction_rows(df, proc, "4h", 1)
    grp = bh.groups(t, np.abs(xf[:, bh.H2_COL] - 0.5), 1)
    m = (grp >= 0) & (r != 0)
    pred = bh.calls(xb[:, bh.GAP_COL], xf[:, bh.H2_COL])
    want = bh.balanced_accuracy(pred["hurst"][m & (grp == 2)], r[m & (grp == 2)] > 0)
    assert a["balanced_accuracy"]["most/hurst"]["value"] == pytest.approx(want)
    assert isinstance(a["candidate"], bool)
    assert "most - least" in bh.compact(res)
    feats = tmp_path / "f.parquet"
    df.write_parquet(feats)
    out = tmp_path / "h.json"
    assert bh.main([str(feats), str(proc), "--boots", "10", "--out", str(out)]) == 0
    assert "cells" in json.loads(out.read_text())
    late = df.with_columns(pl.lit(be.DEV_END_MS).alias("t_ms"))
    with pytest.raises(ValueError, match="holdout"):
        bh.run(late, proc, boots=5)
