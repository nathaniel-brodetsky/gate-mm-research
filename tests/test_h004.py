from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mmlab.hypothesis_registry import registry
from mmlab.mftda import binance_boost as bb
from mmlab.mftda import binance_explore as be
from mmlab.mftda import h004

sys.path.insert(0, str(Path(__file__).parent))
from test_binance_explore import hourly_frame

START = int(np.datetime64("2024-06-01", "ms").astype(np.int64))
DAYS = 640  # 2024-06-01 .. 2026-03-02


def test_one_sided_p() -> None:
    rng = np.random.default_rng(1)
    counts = np.full(11, 100.0)
    assert h004.one_sided_p(np.full(11, 5.0), counts, 999, rng) == pytest.approx(1 / 1000)
    assert h004.one_sided_p(np.full(11, -5.0), counts, 999, rng) == 1.0
    sym = np.array([-1.0, 1.0] * 5 + [0.0]) * 10
    assert 0.3 < h004.one_sided_p(sym, counts, 2000, rng) < 0.8


def test_lab_levels_size_and_power() -> None:
    rng = np.random.default_rng(2)
    months = np.repeat(np.arange(60), 200).astype(np.int64)
    month_shift = np.repeat(rng.normal(0, 0.01, 60), 200)
    d = 0.006 + month_shift + rng.normal(0, 0.05, len(months))
    res = h004.lab(d, months, periods=300, boots=400, seed=3)
    assert res["development_months"] == 60
    assert res["development_gain"] == pytest.approx(float(d.mean()))
    assert res["alpha"] in h004.ALPHAS
    assert res["size"] == res["rates"]["null"][f"{res['alpha']:g}"]
    if any(res["rates"]["null"][f"{a:g}"] <= h004.TARGET_SIZE for a in h004.ALPHAS):
        assert res["size"] <= h004.TARGET_SIZE
    for a in h004.ALPHAS:
        r = {k: v[f"{a:g}"] for k, v in res["rates"].items()}
        assert r["null"] <= r["half"] + 0.02 <= r["measured"] + 0.04


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> tuple[pl.DataFrame, Path]:
    proc = tmp_path_factory.mktemp("proc")
    for s, seed in {"AUSDT": 1, "BUSDT": 2, "CUSDT": 3}.items():
        hourly_frame(24 * DAYS, seed=seed, start=START).write_parquet(proc / f"{s}.parquet")
    return be.build_features(["AUSDT", "BUSDT", "CUSDT"], proc, 1, window=48), proc


def test_holdout_rows_continue_the_development_rows(data: tuple[pl.DataFrame, Path]) -> None:
    dev, proc = data
    assert int(dev["t_ms"].to_numpy().max()) < h004.HOLDOUT_START_MS
    hold = h004.build_holdout(proc, 1, window=48)
    assert hold.columns == dev.columns
    assert set(hold["bar"].unique()) == {"4h"}
    t = hold["t_ms"].to_numpy()
    assert t.min() == h004.HOLDOUT_START_MS
    assert t.max() <= START + DAYS * be.DAY_MS  # the last decision closes the last bar
    a = hold.filter(pl.col("symbol") == "AUSDT")
    assert int(np.isnan(a["dd_7d"].to_numpy()).sum()) == 7  # the last week has no full label
    assert h004.build_holdout(proc, 2, window=48).equals(hold)


def test_lab_and_holdout_test(data: tuple[pl.DataFrame, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    dev, proc = data
    monkeypatch.setattr(h004, "FALL", 0.05)
    monkeypatch.setattr(bb, "MAX_ROUNDS", 60)
    monkeypatch.setattr(bb, "DEPTHS", (2,))
    res = h004.run_lab(dev, periods=50, boots=100)
    assert res["development_months"] >= 10  # 2025, trained on 2024
    assert res["alpha"] in h004.ALPHAS
    with pytest.raises(ValueError, match="development data only"):
        h004.run_lab(dev.with_columns(pl.lit(be.DEV_END_MS).alias("t_ms")))
    hold = h004.build_holdout(proc, 1, window=48)
    out = h004.holdout_test(dev, hold, res["alpha"], boots=200)
    assert out["decisions"] > 0
    assert out["symbols"] == ["AUSDT", "BUSDT", "CUSDT"]
    assert set(out["gain_by_month"]) <= {"2026-01", "2026-02"}
    assert out["gain"] == pytest.approx(out["log_loss"]["stats"] - out["log_loss"]["both"])
    assert 0 < out["p"] <= 1
    assert out["accepted"] == (out["p"] <= res["alpha"])
    assert set(out["chosen"]["both"]) == {"2026"}


def _registered(hyp: Path) -> None:
    hyp.mkdir(parents=True, exist_ok=True)
    body = "\n".join(f"## {s}\n\ntext\n" for s in registry.SECTIONS)
    text = f"# H-004: Title\n\n- **Status:** registered\n- **Registered:** 2026-12-04\n\n{body}"
    (hyp / "H-004-boosted-framework-drawdown.md").write_text(text)


def test_main_needs_the_registration(
    data: tuple[pl.DataFrame, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev, proc = data
    monkeypatch.setattr(h004, "FALL", 0.05)
    monkeypatch.setattr(bb, "MAX_ROUNDS", 40)
    monkeypatch.setattr(bb, "DEPTHS", (2,))
    feats = tmp_path / "f.parquet"
    dev.write_parquet(feats)
    lab_json = tmp_path / "lab.json"
    lab_json.write_text(json.dumps({"alpha": 0.05}))
    args = ["test", str(feats), str(proc), "--lab", str(lab_json), "--workers", "1"]
    out = tmp_path / "t.json"
    assert h004.main([*args, "--hypotheses", str(tmp_path / "none"), "--out", str(out)]) == 2
    assert not out.exists()
    _registered(tmp_path / "hyp")
    cache = tmp_path / "hold.parquet"
    extra = ["--hypotheses", str(tmp_path / "hyp"), "--holdout-features", str(cache), "--out", str(out)]
    assert h004.main([*args, *extra]) == 0
    assert cache.is_file()
    assert json.loads(out.read_text())["alpha"] == 0.05
