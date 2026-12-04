from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mmlab.mftda import features as ft
from mmlab.mftda import shapes as sh


def test_signals_are_standardised_and_deterministic() -> None:
    for task in sh.TASKS:
        for cls in (0, 1):
            a = sh.window(task, 128, 1.0, cls, np.random.default_rng(1))
            b = sh.window(task, 128, 1.0, cls, np.random.default_rng(1))
            np.testing.assert_array_equal(a, b)
            assert a.shape == (128,)
            assert abs(a.mean()) < 1e-9
            assert a.std() == pytest.approx(1.0)


def test_phase_drifts_within_the_period_range() -> None:
    phi = sh._phase(256, np.random.default_rng(2))
    f = np.diff(phi) / (2 * np.pi)
    lo, hi = float(np.min(f)), float(np.max(f))
    assert 1 / sh.PERIOD[1] * (1 - sh.DRIFT) <= lo <= hi <= 1 / sh.PERIOD[0] * (1 + sh.DRIFT)
    assert hi / lo <= 1 + sh.DRIFT + 1e-9


def test_iaaft_keeps_values_and_spectrum_but_not_shape() -> None:
    rng = np.random.default_rng(3)
    x = sh.window("shape", 256, 0.5, 1, rng)  # with noise the values are continuous
    y = sh.iaaft(x, rng)
    np.testing.assert_allclose(np.sort(y), np.sort(x))
    ax, ay = np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(y))
    assert np.linalg.norm(ax - ay) / np.linalg.norm(ax) < 0.1
    assert not np.allclose(x, y)


def test_chaotic_maps_are_deterministic_where_surrogates_are_not() -> None:
    rng = np.random.default_rng(4)
    errs = {}
    for cls in (1, 0):
        errs[cls] = np.mean([sh.nn_log_error(sh.window("chaos", 256, 0.0, cls, rng)) for _ in range(6)])
    assert errs[1] < errs[0] - 1.0  # a clean chaotic map is far more predictable than its surrogate
    noise = np.random.default_rng(5).standard_normal(256)
    assert abs(sh.nn_log_error(noise)) < 0.5


def test_time_asymmetry_sees_a_sawtooth() -> None:
    t = np.arange(256)
    saw = np.mod(t, 16) / 16.0  # slow rise, sudden fall
    assert sh.time_asymmetry(saw, 1) < -1.0
    assert sh.time_asymmetry(saw[::-1].copy(), 1) > 1.0
    assert sh.time_asymmetry(np.sin(t / 3.0), 1) == pytest.approx(0.0, abs=0.05)


def test_spectral_and_topology_features() -> None:
    t = np.arange(256)
    sine = np.sin(2 * np.pi * t / 16)
    noise = np.random.default_rng(6).standard_normal(256)
    s_sine, s_noise = sh.spectral(sine), sh.spectral(noise)
    assert s_sine[0] > 0.4 > s_noise[0]  # one frequency holds most of the power
    assert s_sine[1] == pytest.approx(1 / 16, abs=0.005)
    assert s_sine[2] < s_noise[2]
    top_sine, top_noise = sh.topology(sine), sh.topology(noise)
    assert len(top_sine) == len(sh.TOPOLOGY)
    assert top_sine[6] > 3 * top_noise[6]  # the longest H1 bar at delay 2: the loop of a sine
    pts = np.array([[0.0, 0, 0], [1, 0, 0], [3, 0, 0]])
    assert sh.h0_total(pts) == pytest.approx(3.0)


def test_row_has_every_feature() -> None:
    r = sh.row(("periodic", 128, 1.0, 0, 1, 0, sh.SEED))
    assert len(r) == len(sh.STATS) + len(sh.TOPOLOGY) + len(ft.FRAMEWORK)
    assert np.isfinite(r).all()
    assert sh.row(("periodic", 128, 1.0, 0, 1, 0, sh.SEED)) == r
    assert sh.row(("periodic", 128, 1.0, 0, 1, 0, sh.SEED_CONFIRM)) != r
    # the first run drew its windows with the task's index in TASKS: the confirmation keeps those seeds
    assert all(sh.TASK_IDS[t] == i for i, t in enumerate(sh.TASKS))
    assert sh.columns("both").tolist() == list(range(len(sh.STATS) + len(sh.TOPOLOGY)))
    assert len(sh.columns("stats+framework")) == len(sh.STATS) + len(ft.FRAMEWORK)


def test_choose_l2_prefers_strong_penalties_for_noise() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((200, 30))
    y = np.repeat(np.array([0, 1]), 100)
    assert sh.choose_l2(x, y, 1) >= 1.0


def test_run_and_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sh, "TASKS", ("periodic", "chaos"))
    monkeypatch.setattr(sh, "LENGTHS", (128,))
    monkeypatch.setattr(sh, "NOISES", (1.0,))
    out = tmp_path / "s.json"
    assert sh.main(["--per-class", "30", "--workers", "2", "--boots", "50", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert set(res["cells"]) == {"periodic 128 1", "chaos 128 1"}
    for c in res["cells"].values():
        assert set(c["models"]) == set(sh.MODELS)
        assert c["gain"]["gain"] == pytest.approx(
            c["models"]["stats"]["log_loss"] - c["models"]["both"]["log_loss"]
        )
        assert isinstance(c["topology_helps"], bool)
        assert all(m["l2"] in sh.L2_GRID for m in c["models"].values())
    assert res["cells"]["periodic 128 1"]["models"]["stats"]["auc"] > 0.9  # an easy cell: a sanity check
    assert isinstance(res["niche"], list)


def test_novel_systems_cycle_at_the_asked_rate() -> None:
    from scipy.signal import periodogram

    for k, gen in enumerate((sh._van_der_pol, sh._rossler, sh._mackey_glass)):
        for per_cycle in (8.0, 24.0):
            x = gen(256, np.random.default_rng(k), per_cycle)
            assert np.isfinite(x).all()
            f, p = periodogram(x - x.mean())
            assert 1 / f[1:][np.argmax(p[1:])] == pytest.approx(per_cycle, rel=0.15)
    w = sh.window("novel", 128, 0.5, 1, np.random.default_rng(9))
    assert w.std() == pytest.approx(1.0)


def test_confirm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sh, "REPLICATE", (("chaos", 128, 0.5), ("chaos", 128, 1.0)))
    monkeypatch.setattr(sh, "TOPOLOGY_NICHE", ("chaos 128 0.5",))
    monkeypatch.setattr(sh, "NOVEL", (("novel", 128, 0.5),))
    out = tmp_path / "c.json"
    args = ["--confirm", "--per-class", "25", "--workers", "2", "--boots", "50", "--out", str(out)]
    assert sh.main(args) == 0
    res = json.loads(out.read_text())
    assert set(res["cells"]) == {"chaos 128 0.5", "chaos 128 1", "novel 128 0.5"}
    assert res["config"]["seed"] == sh.SEED_CONFIRM
    assert set(res["claims"]) == {
        "framework_replicated",
        "topology_replicated",
        "framework_generalizes",
        "topology_generalizes",
    }
    for c in res["cells"].values():
        f = c["framework_gain"]
        assert c["framework_helps"] == (f["gain"] >= sh.MIN_GAIN and f["lo"] > 0)
    assert pytest.approx(1 - 0.05 / 22) == sh.LEVEL_CONFIRM


def test_sharp_and_smoothed_signals() -> None:
    from scipy.ndimage import gaussian_filter1d

    for seed in range(8):
        a = sh.singular(256, np.random.default_rng(seed))
        b = sh.smoothed(256, np.random.default_rng(seed))
        want = sh._unit(gaussian_filter1d(a, sh.SMOOTH_SIGMA, mode="nearest"))
        np.testing.assert_allclose(b, want)
        assert np.max(np.abs(np.diff(b))) < np.max(np.abs(np.diff(a)))  # the jumps are softened
    w = sh.window("smoothed", 128, 1.0, 0, np.random.default_rng(1))
    assert w.std() == pytest.approx(1.0)


def test_van_der_pol_in_relaxation() -> None:
    from scipy.signal import periodogram

    for per_cycle in (8.0, 24.0):
        x = sh._van_der_pol(256, np.random.default_rng(3), per_cycle, (5.0, 10.0))
        f, p = periodogram(x - x.mean())
        assert 1 / f[1:][np.argmax(p[1:])] == pytest.approx(per_cycle, rel=0.15)
        assert np.max(np.abs(np.diff(x))) > 1.0  # the relaxation jumps


def test_diff_interval() -> None:
    y = np.repeat(np.array([0, 1]), 50)
    r = sh.diff_interval(np.full(100, 1.0), y, np.zeros(100), y, 200, 1, 0.95)
    assert r["diff"] == pytest.approx(1.0)
    assert r["lo"] == pytest.approx(1.0)


def test_mechanism(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sh, "MECHANISM_CELLS", (("sharp", 128, 0.5), ("smoothed", 128, 0.5)))
    out = tmp_path / "m.json"
    args = ["--mechanism", "--per-class", "25", "--workers", "2", "--boots", "50", "--out", str(out)]
    assert sh.main(args) == 0
    res = json.loads(out.read_text())
    assert set(res["cells"]) == {"sharp 128 0.5", "smoothed 128 0.5"}
    assert set(res["contrasts"]) == {"128 0.5"}
    assert set(res["contrasts"]["128 0.5"]) == {"framework", "topology"}
    assert "_losses" not in res["cells"]["sharp 128 0.5"]
    for fam in ("framework", "topology"):
        assert set(res["claims"][fam]) == {
            "helps_in_sharp",
            "helps_in_smoothed",
            "contrasts_above_0",
            "supported",
        }
    assert isinstance(res["claims"]["informative"], bool)
    assert res["config"]["seed"] == sh.SEED_MECHANISM
