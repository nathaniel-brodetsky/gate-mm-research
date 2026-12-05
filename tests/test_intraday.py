from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mmlab.mftda import features as ft
from mmlab.mftda import intraday as it
from mmlab.mftda import shapes as sh

T0 = 1577836800000  # 2020-01-01T00:00Z


def five_minute_file(path: Path, n: int, seed: int, gap_at: int | None = None) -> None:
    rng = np.random.default_rng(seed)
    t = T0 + it.FIVE_MS * np.arange(n, dtype=np.int64)
    if gap_at is not None:
        t[gap_at:] += 3 * it.FIVE_MS  # three bars missing
    close = 100 * np.exp(np.cumsum(0.002 * rng.standard_t(3, n)))
    pl.DataFrame({"open_time": t, "close": close}).write_parquet(path)


def test_bars_and_returns(tmp_path: Path) -> None:
    p = tmp_path / "AUSDT.parquet"
    t = T0 + it.FIVE_MS * np.array([0, 1, 2, 3, 5, 6, 7], dtype=np.int64)  # bar 4 missing
    pl.DataFrame({"open_time": t, "close": np.exp(np.arange(7.0))}).write_parquet(p)
    t5, c5 = it.bars(p, 5)
    assert np.array_equal(t5, t)
    r, ok = it.returns(t5, c5, it.FIVE_MS)
    assert ok.tolist() == [False, True, True, True, False, True, True]
    assert r[1] == pytest.approx(1.0)
    t10, c10 = it.bars(p, 10)  # pairs from a 10-minute mark: (0,1), (2,3), (6,7); bar 5 has no partner
    assert ((t10 - T0) // it.FIVE_MS).tolist() == [0, 2, 6]
    assert c10.tolist() == pytest.approx([1.0, 3.0, 6.0])
    assert it.gaps(t5, it.FIVE_MS) == [{"after": "2020-01-01T00:15", "missing_bars": 1}]
    with pytest.raises(ValueError, match="15-minute"):
        it.bars(p, 15)


def test_filters_are_causal_and_do_what_they_say() -> None:
    rng = np.random.default_rng(1)
    r = rng.standard_normal(200)
    r[150] = 40.0  # a spike
    for f in it.FILTERS:
        y = it.apply_filter(f, r)
        z = r.copy()
        z[120:] = 0.0  # change the future
        assert np.allclose(it.apply_filter(f, z)[:120], y[:120]), f
    assert np.array_equal(it.apply_filter("none", r), r)
    e = it.apply_filter("ema", np.array([1.0, 0.0, 0.0]))
    assert e.tolist() == pytest.approx([0.5, 0.25, 0.125])
    m = it.apply_filter("median3", np.array([1.0, 5.0, 2.0, 9.0, 3.0]))
    assert m.tolist() == [1.0, 5.0, 2.0, 5.0, 3.0]
    c = it.apply_filter("clip", r)
    assert c[150] < 10.0  # clipped at five robust standard deviations
    assert np.array_equal(c[: it.MAD_BARS], r[: it.MAD_BARS])
    with pytest.raises(ValueError, match="unknown filter"):
        it.apply_filter("wavelet", r)


def test_stretches_avoid_gaps_stale_runs_and_overlap() -> None:
    span = it.WARM + it.WINDOW
    n = 20 * span
    t = T0 + it.FIVE_MS * np.arange(n, dtype=np.int64)
    r = np.random.default_rng(2).standard_normal(n)
    ok = np.ones(n, dtype=bool)
    ok[0] = False
    ok[3 * span + 10] = False  # a gap inside the 4th stretch
    r[5 * span : 6 * span] = 0.0  # a stale 6th stretch
    ends = it.sample_stretches(t, r, ok, it.FIVE_MS, 100, np.random.default_rng(3))
    assert len(ends) == 17  # 20 on the grid; the first (no return before it), the gap and the stale one go
    assert all((e + 1) % span == 0 for e in ends)
    assert not {span - 1, 4 * span - 1, 6 * span - 1} & set(ends)
    late = it.sample_stretches(t, r, ok, it.FIVE_MS, 100, np.random.default_rng(3), end_ms=int(t[2 * span]))
    assert late == [2 * span - 1]
    few = it.sample_stretches(t, r, ok, it.FIVE_MS, 5, np.random.default_rng(3))
    assert len(few) == 5
    assert few == sorted(few)
    assert few == it.sample_stretches(t, r, ok, it.FIVE_MS, 5, np.random.default_rng(3))


def test_features_layout() -> None:
    x = np.random.default_rng(4).standard_normal(it.WINDOW)
    v = it.features(x)
    assert len(v) == it.N_FEATURES == len(sh.STATS) + len(sh.TOPOLOGY) + len(ft.FRAMEWORK)
    assert np.allclose(v, it.features(7.0 * x + 3.0))  # standardised: no feature sees the scale


def test_pair_gain() -> None:
    d = np.array([1.0, 3.0, 0.0, 2.0])
    pair = np.array([0, 1, 0, 1])
    g = it.pair_gain(d, pair, 500, 1)
    assert g["gain"] == pytest.approx(1.5)
    assert g["lo"] >= 0.5  # pair means are 0.5 and 2.5
    assert g["hi"] <= 2.5
    assert g == it.pair_gain(d, pair, 500, 1)


def test_artifacts_and_decision() -> None:
    rng = np.random.default_rng(5)
    x = rng.standard_normal((40, len(it.FILTERS), len(it.KINDS), it.N_FEATURES))
    x[:, 1, 1, :] = x[:, 0, 1, :]  # ema: no shift on shuffles
    x[:, 2, 1, :] = x[:, 0, 1, :] + 3.0  # median3: a large shift
    x[:, 3, 1, :] = x[:, 0, 1, :] + 0.1  # clip: a small one
    art = it.artifacts(x)
    assert art["none"]["max_framework"] == 0.0
    assert art["ema"]["max_framework"] == 0.0
    assert art["median3"]["max_framework"] > it.ARTIFACT_MAX
    assert art["clip"]["max_framework"] < it.ARTIFACT_MAX

    def sep(gains: dict[str, float]) -> dict[str, dict[str, object]]:
        return {
            f: {"framework_gain": {"gain": g}, "framework_adds": g >= it.MIN_GAIN} for f, g in gains.items()
        }

    d = it.decide(art, sep({"none": 0.01, "ema": 0.025, "median3": 0.5, "clip": 0.02}))
    assert d == {"kept": ["none", "ema", "clip"], "chosen": "none", "framework_adds": False}
    d = it.decide(art, sep({"none": 0.01, "ema": 0.04, "median3": 0.5, "clip": 0.02}))
    assert (d["chosen"], d["framework_adds"]) == ("ema", True)


def test_run_and_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    proc = tmp_path / "B001_5m"
    proc.mkdir()
    span = it.WARM + it.WINDOW
    five_minute_file(proc / "AUSDT.parquet", 2 * 8 * span + 4, 6, gap_at=5 * span)
    five_minute_file(proc / "BUSDT.parquet", 2 * 8 * span + 4, 7)

    def cheap(x: np.ndarray) -> list[float]:  # the real features take half a second a window
        z = (x - x.mean()) / x.std()
        a = np.abs(z)
        base = [float(np.mean(z**3)), float(np.mean(a[1:] * a[:-1])), float(np.mean(z[1:] * z[:-1]))]
        return [base[k % 3] + 0.01 * k for k in range(it.N_FEATURES)]

    monkeypatch.setattr(it, "features", cheap)
    res = it.run(proc, workers=1, per_contract=6, boots=50)
    assert [g["missing_bars"] for g in res["gaps_5m"]["AUSDT"]] == [3]
    assert res["gaps_5m"]["BUSDT"] == []
    for bar in ("5m", "10m"):
        b = res["bars"][bar]
        assert b["windows"] > 0
        assert set(b["separation"]) == set(it.FILTERS)
        assert b["decision"]["chosen"] in b["decision"]["kept"]
        assert b["artifacts"]["none"]["max_framework"] == 0.0
    assert isinstance(res["continue"], bool)
    out = tmp_path / "r" / "filters.json"
    assert (
        it.main(
            [
                "filters",
                str(proc),
                "--out",
                str(out),
                "--workers",
                "1",
                "--per-contract",
                "4",
                "--boots",
                "20",
            ]
        )
        == 0
    )
    assert json.loads(out.read_text())["config"]["per_contract"] == 4
    assert "continue to step 3:" in capsys.readouterr().out
