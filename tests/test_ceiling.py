from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mmlab.mftda import binance_explore as be
from mmlab.mftda import ceiling as cl
from mmlab.mftda import networks as nw
from mmlab.mftda import takens as tk

H = tk.HOUR_MS
SYMS = ("AAAUSDT", "BBBUSDT")


def write_hourly(folder: Path, t0: int, hours: int, seed: int, sd: float = 0.004) -> None:
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for s in SYMS:
        r = sd * rng.standard_normal(hours)
        close = 100 * np.exp(np.cumsum(r))
        spread = np.abs(r) + 0.001
        vol = np.exp(5 + 0.3 * rng.standard_normal(hours))
        pl.DataFrame(
            {
                "open_time": t0 + H * np.arange(hours, dtype=np.int64),
                "open": close,
                "high": close * np.exp(spread),
                "low": close * np.exp(-spread),
                "close": close,
                "volume": vol,
                "quote_volume": vol * close,
                "count": rng.integers(50, 500, hours),
                "taker_buy_volume": vol * rng.uniform(0.3, 0.7, hours),
            }
        ).write_parquet(folder / f"{s}.parquet")


def naive(z: np.ndarray, k: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    w, d, pad = k["weights"], k["dilation"], k["padding"]
    ppv, mx = [], []
    for row in z:
        x = np.pad(row[k["channels"]], ((0, 0), (pad, pad)))
        n_out = x.shape[1] - (w.shape[1] - 1) * d
        out = [
            k["bias"] + sum(w[c, j] * x[c, i + j * d] for c in range(w.shape[0]) for j in range(w.shape[1]))
            for i in range(n_out)
        ]
        ppv.append(np.mean(np.array(out) > 0))
        mx.append(max(out))
    return np.array(ppv), np.array(mx)


def test_kernels() -> None:
    ks = cl.kernels(300, 6, 256, seed=1)
    assert len(ks) == 300
    for k in ks:
        lk = k["weights"].shape[1]
        assert lk in cl.LENGTHS
        assert 1 <= len(k["channels"]) <= 6
        assert len(set(k["channels"])) == len(k["channels"])
        assert abs(k["weights"].mean()) < 1e-12
        assert k["dilation"] >= 1
        assert (lk - 1) * k["dilation"] <= 255
        assert k["padding"] in (0, ((lk - 1) * k["dilation"]) // 2)
        assert -1 < k["bias"] < 1
    assert any(k["padding"] for k in ks)
    assert any(not k["padding"] for k in ks)
    assert {len(k["channels"]) for k in ks} >= {1, 2, 3}
    again = cl.kernels(300, 6, 256, seed=1)
    assert all(np.array_equal(a["weights"], b["weights"]) for a, b in zip(ks, again, strict=True))


def test_apply_kernel_matches_a_plain_loop() -> None:
    rng = np.random.default_rng(2)
    z = rng.standard_normal((3, 6, 60)).astype(np.float32)
    for k in cl.kernels(12, 6, 60, seed=3):
        ppv, mx = cl.apply_kernel(z, k)
        want_ppv, want_mx = naive(z.astype(np.float64), k)
        np.testing.assert_allclose(ppv, want_ppv)
        np.testing.assert_allclose(mx, want_mx, rtol=1e-4, atol=1e-4)


def test_rocket_in_chunks(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    z = rng.standard_normal((5, 6, 80)).astype(np.float32)
    np.save(tmp_path / "w.npy", z)
    one = cl.rocket(tmp_path / "w.npy", 10, workers=1, seed=5)
    two = cl.rocket(tmp_path / "w.npy", 10, workers=3, seed=5)
    assert one.shape == (5, 20)
    np.testing.assert_array_equal(one, two)
    k = cl.kernels(10, 6, 80, seed=5)[7]
    np.testing.assert_allclose(one[:, 14], cl.apply_kernel(z, k)[0])
    np.testing.assert_allclose(one[:, 15], cl.apply_kernel(z, k)[1])


def test_rows(tmp_path: Path) -> None:
    t0 = tk.TEST_END_MS - 24 * 40 * H
    write_hourly(tmp_path, t0, 24 * 60, 6)  # runs 20 days past the cut
    r = cl.rows(tmp_path, SYMS)
    n = len(r["t_ms"])
    assert n == sum(r["by_contract"].values()) > 0
    assert r["window"].shape == (n, 6, 256)
    assert r["base"].shape == (n, 37)
    assert (np.diff(r["t_ms"]) >= 0).all()
    assert r["t_ms"].max() < tk.TEST_END_MS
    np.testing.assert_allclose(r["window"].mean(axis=2), 0, atol=1e-5)
    np.testing.assert_allclose(r["window"].std(axis=2), 1, atol=1e-4)
    t, x = tk.hourly(tmp_path / "BBBUSDT.parquet", tk.TEST_END_MS)
    i = int(np.flatnonzero(r["symbol"] == "BBBUSDT")[3])
    k = int((r["t_ms"][i] - t[0]) // H)
    np.testing.assert_allclose(r["base"][i], tk.baselines(x[k - 256 : k]))
    for c, (days, fall) in enumerate(cl.CELLS):
        want = nw.labels(x[:, 0], k, days, fall)
        assert (math.isnan(want) and math.isnan(r["labels"][i, c])) or want == r["labels"][i, c]
    assert np.isnan(r["labels"][-1, 1])  # no hour from 2026 is read


def probs_for(signal: bool, seed: int) -> tuple[np.ndarray, np.ndarray, dict[tuple[str, int], np.ndarray]]:
    rng = np.random.default_rng(seed)
    t = np.arange(be.year_start_ms(2020), be.year_start_ms(2026), be.DAY_MS, dtype=np.int64)
    n = len(t)
    s = rng.standard_normal(n)
    p_true = 1 / (1 + np.exp(-(2.5 * s - 1.5)))
    y = (rng.uniform(size=n) < p_true).astype(np.float64)
    labels = np.column_stack([y, y, y])
    flat = np.full(n, y[: n // 3].mean())
    probs: dict[tuple[str, int], np.ndarray] = {}
    for c in range(3):
        for m in cl.MODELS:
            good = signal and m == "ridge_window"
            probs[(m, c)] = p_true.copy() if good else flat.copy()
        for arr in probs.values():
            arr[t < be.year_start_ms(2021)] = np.nan
    return t, labels, probs


def test_evaluate_finds_and_misses() -> None:
    t, labels, probs = probs_for(True, 7)
    res = cl.evaluate(t, labels, probs, 300, 1)
    cell = res["y_1d_5"]
    assert cell["ridge"]["candidate"]
    assert not cell["trees"]["candidate"]
    assert set(cell["ridge"]["gain_by_year"]) == set(cl.TEST_YEARS)
    t, labels, probs = probs_for(False, 8)
    res = cl.evaluate(t, labels, probs, 300, 1)
    assert not any(res[n][f]["candidate"] for n in res for f in cl.FAMILIES)


def test_run_end_to_end(tmp_path: Path) -> None:
    t0 = be.year_start_ms(2024) + 150 * be.DAY_MS
    write_hourly(tmp_path / "h", t0, 24 * 580, 9, sd=0.008)
    res = cl.run(tmp_path / "h", tmp_path / "work", SYMS, workers=1, fit_workers=1, boots=100, n_kernels=20)
    assert res["rows"] == sum(res["rows_by_contract"].values())
    assert np.load(tmp_path / "work" / "rocket.npy").shape == (res["rows"], 40)
    cell = res["cells"]["y_7d_10"]
    assert cell["decisions"] > 0
    for m in (*cl.MODELS, "constant"):
        assert math.isfinite(cell["models"][m]["log_loss"])
    assert set(cell["ridge"]["gain_by_year"]) == {2025}
    assert "ridge" in cl.compact(res)
