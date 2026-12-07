from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mmlab.mftda import binance_explore as be
from mmlab.mftda import networks as nw
from mmlab.mftda import takens as tk

H = tk.HOUR_MS
T0 = 1577836800000  # 2020-01-01T00:00Z
SYMS = ("AAAUSDT", "BBBUSDT")


def write_hourly(folder: Path, hours: int, seed: int, t0: int = T0, drop: tuple[int, ...] = ()) -> None:
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for s in SYMS:
        r = 0.004 * rng.standard_normal(hours)
        close = 100 * np.exp(np.cumsum(r))
        vol = np.exp(5 + 0.3 * rng.standard_normal(hours))
        keep = np.ones(hours, dtype=bool)
        keep[list(drop)] = False
        pl.DataFrame(
            {
                "open_time": t0 + H * np.arange(hours, dtype=np.int64),
                "open": close,
                "high": close * 1.002,
                "low": close * 0.998,
                "close": close,
                "volume": vol,
                "quote_volume": vol * close,
                "count": rng.integers(50, 500, hours),
                "taker_buy_volume": vol * rng.uniform(0.3, 0.7, hours),
            }
        ).filter(pl.Series(keep)).write_parquet(folder / f"{s}.parquet")


def henon(n: int, burn: int = 200) -> np.ndarray:
    x, y = 0.1, 0.0
    out = np.empty(n + burn)
    for i in range(n + burn):
        x, y = 1.0 - 1.4 * x * x + y, 0.3 * x
        out[i] = x
    return out[burn:]


def test_series_and_gaps(tmp_path: Path) -> None:
    write_hourly(tmp_path, 24 * 20, 1, drop=(300,))
    t, x = tk.hourly(tmp_path / "AAAUSDT.parquet", T0 + 24 * 30 * H)
    assert len(t) == 24 * 20
    assert x.shape == (len(t), len(tk.SERIES))
    assert np.isnan(x[0, 0])  # no return in the first hour
    assert np.isnan(x[300]).all()  # the missing hour
    assert np.isnan(x[301, 0])  # and the return after it
    np.testing.assert_allclose(x[1:300, 1], np.abs(x[1:300, 0]))
    np.testing.assert_allclose(x[1:300, 2], math.log(1.002 / 0.998))
    assert ((x[1:300, 5] > 0.29) & (x[1:300, 5] < 0.71)).all()


def test_decisions_need_full_window_and_midnight(tmp_path: Path) -> None:
    write_hourly(tmp_path, 24 * 20, 1, drop=(300,))
    t, x = tk.hourly(tmp_path / "AAAUSDT.parquet", T0 + 24 * 30 * H)
    ks = tk.decisions(t, x, T0 + 24 * 30 * H)
    assert len(ks) > 0
    assert (t[ks] % tk.DAY_MS == 0).all()
    for k in ks:
        assert np.isfinite(x[k - tk.WINDOW : k]).all()
    # hour 0 has no return, so the first window starts at hour 1: decision 257 hours in, at the next midnight
    assert t[ks[0]] == T0 + 264 * H
    late = tk.decisions(t, x, T0 + 24 * 12 * H)
    assert (t[late] < T0 + 24 * 12 * H).all()


def test_end_ms_cuts_the_data(tmp_path: Path) -> None:
    write_hourly(tmp_path, 24 * 20, 2)
    t, _ = tk.hourly(tmp_path / "AAAUSDT.parquet", T0 + 24 * 10 * H)
    assert t[-1] < T0 + 24 * 10 * H


def test_ami_excess_noise_and_memory() -> None:
    rng = np.random.default_rng(3)
    noise = np.mean([tk.ami_excess(rng.standard_normal(256), rng) for _ in range(200)], axis=0)
    assert np.abs(noise).max() < 0.01
    ar = np.empty(256)
    curves = []
    for _ in range(100):
        e = rng.standard_normal(256)
        ar[0] = e[0]
        for i in range(1, 256):
            ar[i] = 0.9 * ar[i - 1] + e[i]
        curves.append(tk.ami_excess(ar.copy(), rng))
    mean = np.mean(curves, axis=0)
    assert mean[0] > 0.3
    assert mean[0] > mean[4] > mean[19]


@pytest.mark.parametrize(
    ("curve", "delay", "rule"),
    [
        (np.full(24, 0.001), 1, "no dependence"),
        (np.concatenate([[0.3, 0.2, 0.1, 0.05, 0.04, 0.06], np.full(18, 0.07)]), 5, "first minimum"),
        (np.linspace(0.5, 0.01, 24), 16, "1/e"),
        (np.linspace(0.5, 0.4, 24), 24, "cap"),
    ],
)
def test_choose_delay(curve: np.ndarray, delay: int, rule: str) -> None:
    assert tk.choose_delay(curve) == (delay, rule)


def test_choose_delay_one_over_e_is_strict() -> None:
    curve = np.linspace(0.5, 0.01, 24)
    lag, _ = tk.choose_delay(curve)
    assert curve[lag - 1] < curve[0] / math.e <= curve[lag - 2]


def test_fnn_henon_against_noise() -> None:
    x = henon(256)
    x = (x - x.mean()) / x.std()
    share = tk.fnn(x, (1, 2, 3), delay=1)
    assert share[0] > 0.3
    assert share[1] < 0.05
    rng = np.random.default_rng(4)
    z = rng.standard_normal(256)
    noisy = tk.fnn(z, tk.DIMS, delay=1)
    assert (noisy > 0.1).all()


def test_fnn_keeps_neighbours_apart_in_time() -> None:
    # a slow sine: without the Theiler window every neighbour is the next hour and nothing is false
    x = np.sin(np.arange(256) / 40.0)
    x = (x - x.mean()) / x.std()
    assert tk.fnn(x, (2,), delay=1, theiler=1)[0] < 0.05
    assert math.isfinite(tk.fnn(x, (2,), delay=1, theiler=24)[0])


def test_choose_dim() -> None:
    assert tk.choose_dim(np.array([0.5, 0.2, 0.04, 0.01, 0.0, 0.0])) == (4, "false neighbours <= 5%")
    assert tk.choose_dim(np.array([0.5, 0.2, 0.15, 0.15, 0.25, 0.3])) == (4, "lowest share")
    assert tk.choose_dim(np.full(6, np.nan)) == (7, "no windows")


def test_select_end_to_end(tmp_path: Path) -> None:
    folder = tmp_path / "h"
    write_hourly(folder, 24 * 30, 5)
    end = T0 + 24 * 25 * H
    res = tk.select(folder, SYMS, end_ms=end, workers=1)
    assert set(res["series"]) == set(tk.SERIES)
    for s in res["series"].values():
        assert 1 <= s["delay"] <= tk.MAX_LAG
        assert s["dim"] in tk.DIMS
        assert len(s["ami_excess"]) == tk.MAX_LAG
    for c in res["contracts"].values():
        assert c["last_ms"] < end
        assert c["decisions"] == (end - (T0 + 264 * H)) // tk.DAY_MS
    assert res["series"]["ret"]["dim_rule"] == "lowest share"  # noise never gets to 5% false
    assert res["series"]["range"]["dim_rule"] == "no windows"
    assert res["series"]["range"]["windows"] == 0  # a constant range has no shape to embed
    json.dumps(res)
    assert "ret" in tk.compact(res)


# ---------------------------------------------------------------- step 2

PARAMS = {
    "ret": (7, 4),
    "absret": (7, 4),
    "range": (7, 4),
    "logvol": (7, 3),
    "logcount": (11, 3),
    "taker": (1, 3),
}


def test_columns() -> None:
    assert len(tk.base_columns()) == 37
    assert len(tk.takens_columns()) == 62
    assert tk.takens_columns(("ret",)) == [f"ret_{f}" for f in tk.PER]
    assert not set(tk.base_columns()) & set(tk.takens_columns())


def test_embedding_reads_step_one(tmp_path: Path) -> None:
    res = {"series": {s: {"delay": d, "dim": m} for s, (d, m) in PARAMS.items()}}
    (tmp_path / "e.json").write_text(json.dumps(res))
    assert tk.embedding(tmp_path / "e.json") == PARAMS


def test_embed() -> None:
    z = np.arange(20.0)
    pts = tk.embed(z, 3, 4)
    assert pts.shape == (12, 3)
    np.testing.assert_array_equal(pts[0], [0, 4, 8])
    np.testing.assert_array_equal(pts[-1], [11, 15, 19])


def test_corr_dim_line_and_plane() -> None:
    rng = np.random.default_rng(6)
    u = rng.uniform(size=400)
    line = np.column_stack([u, 2 * u, -u])
    plane = np.column_stack([rng.uniform(size=400), rng.uniform(size=400), np.zeros(400)])
    assert 0.8 < tk.corr_dim(line) < 1.2
    assert 1.6 < tk.corr_dim(plane) < 2.4
    assert math.isnan(tk.corr_dim(line[:10]))


def test_nn_error_determinism_against_noise() -> None:
    x = henon(256)
    z = (x - x.mean()) / x.std()
    assert tk.nn_error(z, 2, 1) < -2.0
    rng = np.random.default_rng(7)
    assert abs(tk.nn_error(rng.standard_normal(256), 3, 1)) < 0.5


def test_baselines_values() -> None:
    rng = np.random.default_rng(8)
    w = rng.standard_normal((256, len(tk.SERIES)))
    b = dict(zip(tk.base_columns(), tk.baselines(w), strict=True))
    assert b["b_logvol_mean"] == pytest.approx(w[:, 3].mean())
    assert b["b_taker_last24"] == pytest.approx(w[-24:, 5].mean() - w[:, 5].mean())
    assert b["b_ret_rv24"] == pytest.approx(math.sqrt(np.sum(w[-24:, 0] ** 2)))
    assert b["b_ret_ret168"] == pytest.approx(np.sum(w[-168:, 0]))
    v = w[:, 1] - w[:, 1].mean()
    assert b["b_absret_acf1"] == pytest.approx(np.sum(v[:-1] * v[1:]) / np.sum(v**2))


def test_takens_features_shape_and_constant_series() -> None:
    rng = np.random.default_rng(9)
    w = rng.standard_normal((256, len(tk.SERIES)))
    f = dict(zip(tk.takens_columns(), tk.takens_features(w, PARAMS), strict=True))
    assert all(math.isfinite(v) for v in f.values())
    assert f["logcount_h1_count"] >= 0
    w[:, 5] = 0.5  # a constant taker share has no shape
    g = dict(zip(tk.takens_columns(), tk.takens_features(w, PARAMS), strict=True))
    assert all(math.isnan(g[c]) for c in g if c.startswith(("taker_", "joint_")))
    assert all(math.isfinite(g[c]) for c in g if c.startswith("ret_"))


def test_features_rows_labels_and_cut(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tk, "takens_features", lambda w, p: list(np.arange(62.0) + w[-1, 0]))
    t0 = tk.TEST_END_MS - 24 * 40 * H
    write_hourly(tmp_path, 24 * 60, 10, t0=t0)  # 20 days run past the cut
    df = tk.features(tmp_path, PARAMS, SYMS, workers=1)
    assert df["t_ms"].to_numpy().max() < tk.TEST_END_MS
    assert set(df["symbol"]) == set(SYMS)
    t, x = tk.hourly(tmp_path / "AAAUSDT.parquet", tk.TEST_END_MS)
    assert t[-1] < tk.TEST_END_MS
    one = df.filter(pl.col("symbol") == "AAAUSDT").sort("t_ms")
    for row in one.iter_rows(named=True):
        k = int((row["t_ms"] - t[0]) // H)
        for days, fall in tk.CELLS:
            want = nw.labels(x[:, 0], k, days, fall)
            got = row[nw.label_name(days, fall)]
            assert (math.isnan(want) and math.isnan(got)) or want == got
    assert math.isnan(one["y_7d_10"][-1])  # no hour from 2026 is read


def frame(signal: bool, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    days = np.arange(be.year_start_ms(2020), be.year_start_ms(2026), tk.DAY_MS, dtype=np.int64)
    n = len(days)
    cols = {c: rng.standard_normal(n) for c in [*tk.base_columns(), *tk.takens_columns()]}
    z = 2.5 * cols["logvol_h1_total"] if signal else np.zeros(n)
    p = 1 / (1 + np.exp(-(z - 1.5)))
    out = pl.DataFrame({"t_ms": days, **cols, "symbol": ["X"] * n})
    for d, fall in tk.CELLS:
        out = out.with_columns(
            pl.Series(nw.label_name(d, fall), (rng.uniform(size=n) < p).astype(np.float64))
        )
    return out


def test_walk_finds_a_planted_signal() -> None:
    hit = tk.walk(frame(True, 11), "y_1d_5", 1, 300, 1)
    assert hit["candidate"]
    assert hit["gain_by_series"]["logvol"] > 0.05
    assert hit["gain_by_series"]["ret"] < 0.01
    assert set(hit["gain_by_year"]) == set(tk.TEST_YEARS)
    miss = tk.walk(frame(False, 12), "y_1d_5", 1, 300, 1)
    assert not miss["candidate"]
    assert miss["detectable_gain"] > 0
