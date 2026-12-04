from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from mmlab.hypothesis_registry import registry
from mmlab.mftda import binance_explore as be
from mmlab.mftda import landscapes as ls

sys.path.insert(0, str(Path(__file__).parent))
from test_binance_explore import hourly_frame

D = be.DAY_MS
T0 = int(np.datetime64("2020-01-01", "ms").astype(np.int64))


def _grid_norms(bars: np.ndarray) -> tuple[float, float]:
    grid = np.linspace(bars[:, 0].min(), bars[:, 1].max(), 200_001)
    tents = np.maximum(0.0, np.minimum(grid - bars[:, :1], bars[:, 1:] - grid))
    layers = -np.sort(-tents, axis=0)  # lambda_1 >= lambda_2 >= ...
    step = grid[1] - grid[0]
    return float(layers.sum() * step), float(np.sqrt((layers**2).sum() * step))


def test_landscape_norms_are_exact() -> None:
    rng = np.random.default_rng(1)
    b = rng.uniform(0, 1, 6)
    bars = np.column_stack([b, b + rng.uniform(0.05, 0.5, 6)])  # overlapping bars, several layers
    l1, l2 = ls.landscape_norms(bars)
    g1, g2 = _grid_norms(bars)
    assert l1 == pytest.approx(g1, rel=1e-4)
    assert l2 == pytest.approx(g2, rel=1e-4)
    assert ls.landscape_norms(np.empty((0, 2))) == (0.0, 0.0)


def test_cloud_norms_see_a_loop() -> None:
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    circle = np.column_stack([np.cos(a), np.sin(a), np.zeros(60), np.zeros(60)])
    noise = np.random.default_rng(2).normal(0, 0.01, (60, 4))
    l1, l2 = ls.cloud_norms(np.vstack([noise, circle]), 60)
    assert np.isnan(l1[:59]).all()
    assert l1[59] < 1e-3  # a ball of noise: no loop
    assert l1[-1] > 0.3  # one long bar, about (sqrt(3) - 2 pi / 60) wide: l^2 / 4
    assert l2[-1] > 0


def test_indicators_and_trend() -> None:
    n = np.arange(600)
    slow = np.sin(2 * np.pi * n / 250)
    fast = np.sin(2 * np.pi * n / 4)
    assert ls.low_spectrum(slow[:500]) > 100 * ls.low_spectrum(fast[:500])
    e = ls.ews(slow, window=500)
    assert np.isnan(e["variance"][:499]).all()
    assert np.isfinite(e["spectrum"][499:]).all()
    assert e["acf1"][550] > 0.99
    x = np.r_[np.nan, np.arange(300.0)]
    tau = ls.trend_tau(x, 250)
    assert np.isnan(tau[:250]).all()  # the first window holds the NaN
    assert tau[250] == pytest.approx(1.0)
    assert ls.trend_tau(-np.arange(300.0), 250)[-1] == pytest.approx(-1.0)


def test_crash_onsets_and_forward_fall(monkeypatch: pytest.MonkeyPatch) -> None:
    t = (T0 + D * np.arange(400)).astype(np.int64)
    level = np.zeros(400)
    level[100:] -= 0.4  # a 33% fall on day 100
    level[150:] -= 0.4  # another, 50 days later: within the gap
    level[300:] -= 0.4  # and a third
    on = ls.crash_onsets(t, level)
    assert list(on) == [100, 300]
    y = ls.forward_fall(t, level, days=30, fall=0.2)
    assert y[70] == 1.0  # day 100 is within 30 days
    assert y[69] == 0.0
    assert np.isnan(y[-30:]).all()


def test_rotation_p() -> None:
    score = np.zeros(1000)
    events = np.array([200, 500, 800])
    score[events] = 1.0
    scored = np.ones(1000, dtype=bool)
    res = ls.rotation_p(score, events, scored)
    assert res["shifts"] == 1000
    assert res["p"] == pytest.approx(1 / 1000)
    assert ls.mean_rank(score, events, scored) == pytest.approx(997 / 1000)
    flat = ls.rotation_p(np.zeros(1000), events, scored)
    assert flat["p"] == 1.0


def test_quarter_p() -> None:
    t = (T0 + D * np.arange(730)).astype(np.int64)
    assert ls.quarter_p(np.full(730, 0.01), t, 999, 1) == pytest.approx(1 / 1000)
    assert ls.quarter_p(np.full(730, -0.01), t, 999, 1) == 1.0


@pytest.fixture(scope="module")
def proc(tmp_path_factory: pytest.TempPathFactory) -> Path:
    p = tmp_path_factory.mktemp("proc")
    for i, a in enumerate(ls.ASSETS):
        hourly_frame(24 * 900, seed=10 + i, start=T0).write_parquet(p / f"{a}.parquet")
    return p


def test_daily_returns(proc: Path) -> None:
    t, r = ls.daily(proc)
    assert r.shape == (len(t), 4)
    assert np.all(np.diff(t) == D)
    assert np.isfinite(r).all()
    ri = ls.index_returns(r)
    assert np.allclose(ri, np.log(np.mean(np.exp(r), axis=1)))


def _register(hyp: Path, names: tuple[str, ...]) -> None:
    hyp.mkdir(parents=True, exist_ok=True)
    body = "\n".join(f"## {s}\n\ntext\n" for s in registry.SECTIONS)
    for h in names:
        text = f"# {h}: Title\n\n- **Status:** registered\n- **Registered:** 2026-12-04\n\n{body}"
        (hyp / f"{h}-landscapes.md").write_text(text)


def test_main(proc: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ls, "CRASH_FALL", 0.08)
    monkeypatch.setattr(ls, "FALL", 0.08)
    monkeypatch.setattr(ls, "TEST_YEARS", (2021, 2022))
    out = tmp_path / "gk.json"
    args = ["--out", str(out), "--series", str(tmp_path / "s.csv"), "--boots", "200"]
    assert ls.main([str(proc), *args, "--hypotheses", str(tmp_path / "none")]) == 2
    _register(tmp_path / "hyp", ("H-005",))
    assert ls.main([str(proc), *args, "--hypotheses", str(tmp_path / "hyp")]) == 2  # H-006 missing
    _register(tmp_path / "hyp", ls.HYPOTHESES)
    assert ls.main([str(proc), *args, "--hypotheses", str(tmp_path / "hyp")]) == 0
    res = json.loads(out.read_text())
    a = res["H-005"]
    assert a["cloud"] == 50
    assert a["scored_days"] > 0
    assert a["onsets"]
    if a["scored_onsets"]:
        assert 0 < a["test"]["p"] <= 1
        assert a["test"]["accepted"] == (a["test"]["p"] <= ls.ALPHA)
    assert res["H-005 cloud 100 (reported only)"]["cloud"] == 100
    b = res["H-006"]
    assert b["decisions"] > 0
    assert b["gain"] == pytest.approx(b["log_loss"]["volatility"] - b["log_loss"]["volatility+norms"])
    assert (tmp_path / "s.csv").is_file()
