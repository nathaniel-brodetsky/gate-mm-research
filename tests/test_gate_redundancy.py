from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from mmlab.orderbook import gate_dataset as gd
from mmlab.orderbook import gate_redundancy as gr

DAY = gr.DAY_MS


def frame(n: int, seed: int, first: datetime = datetime(2021, 8, 1, tzinfo=UTC)) -> pl.DataFrame:
    """Rows a few minutes apart from first; one topological feature is linear in the plain statistics, one is
    quadratic in them, the rest are noise."""
    rng = np.random.default_rng(seed)
    t = int(first.timestamp() * 1000) + np.arange(n, dtype=np.int64) * (DAY // 200)
    cols = {c: rng.standard_normal(n) for c in (*gd.BASE, *gd.BASE_LONG, *gd.TWIN, *gd.TOPO)}
    cols["bid_walls_total"] = 2.0 * cols["tw_moves"] - cols["tw_sp_mean"] + 0.01 * rng.standard_normal(n)
    cols["top_h0_total"] = cols["tw_sp_std"] ** 2 + 0.01 * rng.standard_normal(n)
    market = np.where(np.arange(n) % 2, "ETH_USDT", "BTC_USDT")
    return pl.DataFrame({"t_ms": t, "market": market, **cols})


def test_expand_width() -> None:
    z = np.zeros((3, len(gd.TWIN)))
    assert gr.expand(z, False).shape == (3, 14)
    assert gr.expand(z, True).shape == (3, 14 + 105)


def test_families_cover_the_topology_once() -> None:
    every = [c for cs in gr.FAMILIES.values() for c in cs]
    assert sorted(every) == sorted(gd.TOPO)
    assert len(gr.FAMILIES["profile_total"]) == 4
    assert len(gr.FAMILIES["top_h1"]) == 4


def test_finds_linear_quadratic_and_noise() -> None:
    res = gr.measure(frame(6000, 1))
    lin, quad, noise = (res["features"][c] for c in ("bid_walls_total", "top_h0_total", "top_h1_total"))
    assert lin["twin"] > 0.99
    assert lin["reading"] == "activity"
    assert quad["twin"] < 0.05
    assert quad["twin2"] > 0.99
    assert quad["all2"] > 0.99
    assert -0.1 < noise["all2"] < 0.05
    assert noise["reading"] == "not activity"
    assert res["rows"] == 6000
    assert res["rows_by_market"] == {"BTC_USDT": 3000, "ETH_USDT": 3000}
    assert 0 < res["rows_fit_odd"] < 6000


def test_reads_no_held_out_row() -> None:
    dev = frame(3000, 2)
    late = frame(3000, 3, first=gd.DEV_END)
    res = gr.measure(pl.concat([dev, late]))
    assert res["rows"] == 3000


def test_rows_with_gaps_are_left_out() -> None:
    df = frame(3000, 4).with_columns(
        pl.when(pl.int_range(pl.len()) < 100)
        .then(None)
        .otherwise(pl.col("alpha_h1_total"))
        .alias("alpha_h1_total")
    )
    assert gr.measure(df)["rows"] == 2900


def test_cli(tmp_path: Path) -> None:
    data = tmp_path / "dev_twin.parquet"
    frame(3000, 5).write_parquet(data)
    out = tmp_path / "r" / "redundancy.json"
    assert gr.main(["--data", str(data), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert set(res["families"]) == set(gr.FAMILIES)
    assert res["features"]["bid_walls_total"]["reading"] == "activity"
