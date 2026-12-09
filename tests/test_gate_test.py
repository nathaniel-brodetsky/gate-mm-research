from __future__ import annotations

import json
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl

from mmlab.orderbook import gate_dataset as gd
from mmlab.orderbook import gate_test as gt


def frame(
    signal: str | None,
    seed: int,
    per_day: int = 40,
    first: datetime = datetime(2021, 8, 1, tzinfo=UTC),
    last: datetime = gd.DEV_END,
) -> pl.DataFrame:
    """Rows from 2021-08 to 2023-08 (or from first to last) for two markets; labels depend on one column
    when asked."""
    rng = np.random.default_rng(seed)
    start = int(first.timestamp() * 1000)
    end = int(last.timestamp() * 1000)
    t = np.arange(start, end, gt.DAY_MS // per_day, dtype=np.int64)
    n = len(t)
    cols = {c: rng.standard_normal(n) for c in (*gd.BASE, *gd.BASE_LONG, *gd.TOPO)}
    z = 2.0 * cols[signal] if signal else np.zeros(n)
    p = 1 / (1 + np.exp(-z))
    out = pl.DataFrame({"t_ms": t, "market": np.where(np.arange(n) % 2, "ETH_USDT", "BTC_USDT"), **cols})
    labels = {}
    for lab_ in gt.LABELS:
        u = rng.uniform(size=n)
        if lab_.startswith("dir_"):
            labels[lab_] = np.where(u < p * 0.9, 2.0, np.where(u < 0.9, 0.0, 1.0))
        else:
            labels[lab_] = (u < p).astype(np.float64)
    return out.with_columns([pl.Series(k, v) for k, v in labels.items()])


def test_quarters() -> None:
    assert gt.QUARTERS[0][1] == datetime(2022, 1, 1, tzinfo=UTC)
    assert gt.QUARTERS[3][2] == datetime(2023, 1, 1, tzinfo=UTC)
    assert gt.QUARTERS[-1][0] == "2023-Q3"
    assert gt.horizon_ms("fill_bid_60") == 60_000
    assert gt.classes("dir_86400") == 3


def test_planted_topology_is_found(tmp_path: Path) -> None:
    df = frame("alpha_h1_total", 1)
    df.write_parquet(tmp_path / "dev.parquet")
    res = gt.run(tmp_path / "dev.parquet", workers=1, boots=200, labels=("vol_60", "dir_300"))
    v = res["cells"]["vol_60"]
    assert v["candidate"]
    assert v["gain_by_group"]["alpha"] > 0.05
    assert abs(v["gain_by_group"]["profile"]) < 0.01
    assert set(v["gain_by_quarter"]) == {q for q, _, _ in gt.QUARTERS}
    assert set(v["gain_by_market"]) == {"BTC_USDT", "ETH_USDT"}
    assert v["models"]["both"]["auc"] > v["models"]["base"]["auc"]
    assert res["cells"]["dir_300"]["candidate"]
    assert res["cells"]["dir_300"]["classes"] == 3
    assert "vol_60" in gt.compact(res)


def test_nothing_planted_nothing_found(tmp_path: Path) -> None:
    df = frame(None, 2)
    df.write_parquet(tmp_path / "dev.parquet")
    res = gt.run(tmp_path / "dev.parquet", workers=1, boots=200, labels=("fill_bid_10", "vol_86400"))
    assert res["candidates"] == []
    for c in res["cells"].values():
        assert c["detectable_gain"] > 0


def test_purge_keeps_long_labels_out_of_training() -> None:
    df = frame(None, 3, per_day=4).with_columns(
        (pl.col("market") == "ETH_USDT").cast(pl.Float64).alias("eth")
    )
    c = gt.cell(df, "dir_86400", 100, 1)
    assert c["rows"] > 0
    assert c["dropped"] == 0


def test_twin_absorbs_a_topology_that_only_repeats_a_plain_statistic(tmp_path: Path) -> None:
    rng = np.random.default_rng(
        40
    )  # not the frame's own seed, or the planted columns repeat its base columns
    df = frame(None, 4)
    n = df.height
    tw = {c: rng.standard_normal(n) for c in gd.TWIN}
    df = df.with_columns([pl.Series(c, v) for c, v in tw.items()])
    p = 1 / (1 + np.exp(-2.0 * tw["tw_moves"]))
    df = df.with_columns(
        pl.Series("fill_bid_60", (rng.uniform(size=n) < p).astype(np.float64)),
        pl.Series("top_h0_total", tw["tw_moves"] + 0.3 * rng.standard_normal(n)),
    )
    df.write_parquet(tmp_path / "dev.parquet")
    plain = gt.run(tmp_path / "dev.parquet", workers=1, boots=200, labels=("fill_bid_60",))
    twin = gt.run(tmp_path / "dev.parquet", workers=1, boots=200, labels=("fill_bid_60",), twin=True)
    assert plain["cells"]["fill_bid_60"]["candidate"]  # without the plain statistic, topology seems to help
    c = twin["cells"]["fill_bid_60"]
    assert not c["candidate"]  # with it, the gain is gone
    assert abs(c["gain"]["gain"]) < 0.005
    assert c["twin_vs_base0"]["gain"] > 0.05
    assert twin["config"]["twin"]
    assert "plain statistics" in gt.compact(twin)


def test_held_out_periods() -> None:
    p = gt.HELD_OUT
    assert p[0][1] == gd.DEV_END
    assert p[-1][2] == gd.HOLD_END
    assert all(a[2] == b[1] for a, b in pairwise(p))


def held_out_files(tmp_path: Path, signal: str | None) -> tuple[Path, Path, int]:
    rng = np.random.default_rng(50)
    dev = frame(signal, 6, per_day=30)
    hold = frame(signal, 7, per_day=30, first=gd.DEV_END, last=gd.HOLD_END)
    inside = hold.height
    stray = frame(signal, 8, per_day=2, first=datetime(2023, 8, 20, tzinfo=UTC))  # development time
    late = frame(signal, 9, per_day=2, first=gd.HOLD_END, last=datetime(2024, 10, 20, tzinfo=UTC))
    parts = []
    for f in (dev, pl.concat([hold, stray, late])):
        parts.append(f.with_columns([pl.Series(c, rng.standard_normal(f.height)) for c in gd.TWIN]))
    parts[0].write_parquet(tmp_path / "dev.parquet")
    parts[1].write_parquet(tmp_path / "hold.parquet")
    return tmp_path / "dev.parquet", tmp_path / "hold.parquet", inside


def test_held_out_finds_a_planted_signal_in_its_months_only(tmp_path: Path) -> None:
    dev, hold, inside = held_out_files(tmp_path, "top_h0_total")
    res = gt.held_out(dev, hold, boots=200)
    c = res["cell"]
    assert res["config"]["hypothesis"] == "H-007"
    assert res["rows_read"]["held_out"] == inside  # the stray and late rows are not read
    assert c["rows"] == inside  # every held-out row is forecast, and nothing else
    assert set(c["gain_by_quarter"]) == {n for n, _, _ in gt.HELD_OUT}
    assert c["confirmed"]
    assert "candidate" not in c
    assert "CONFIRMED" in gt.compact_held_out(res)


def test_held_out_rejects_where_nothing_was_planted(tmp_path: Path) -> None:
    dev, hold, _ = held_out_files(tmp_path, None)
    out = tmp_path / "heldout.json"
    assert (
        gt.main(["--held-out", "--data", str(dev), "--hold", str(hold), "--out", str(out), "--boots", "200"])
        == 0
    )
    res = json.loads(out.read_text())
    assert not res["cell"]["confirmed"]
    assert abs(res["cell"]["gain"]["gain"]) < 0.005
