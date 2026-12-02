from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from mmlab.mftda import features as ft
from mmlab.mftda import lab
from mmlab.mftda import multifractal as mf
from mmlab.mftda import processes as pr


def test_draw_is_reproducible_and_streams_do_not_overlap() -> None:
    w, y = lab.draw(5, ["gauss", "fgn"], 3, 32, pr.STRENGTHS)
    assert w.shape == (6, 32)
    assert y.tolist() == [0, 0, 0, 1, 1, 1]
    w2, _ = lab.draw(5, ["gauss", "fgn"], 3, 32, pr.STRENGTHS)
    np.testing.assert_array_equal(w, w2)
    alone, labels = lab.draw(5, ["fgn"], 3, 32, pr.STRENGTHS)
    np.testing.assert_array_equal(alone, w[3:])  # the same windows whichever subset is drawn
    assert labels.tolist() == [0, 0, 0]
    z = np.random.default_rng([5, 0, 0]).standard_normal(32)
    np.testing.assert_array_equal(w[0], z)
    assert not np.allclose(pr._cholesky("fgn", 32, pr.STRENGTHS["fgn"]) @ z, w[3])  # fgn has its own noise
    other, _ = lab.draw(6, ["gauss"], 1, 32, pr.STRENGTHS)
    assert not np.allclose(other[0], w[0])


def test_feature_rows() -> None:
    w, _ = lab.draw(1, ["gauss"], 4, 64, pr.STRENGTHS)
    base = lab.feature_rows(w, False, 1)
    both = lab.feature_rows(w, True, 1)
    assert base.shape == (4, len(ft.BASELINE))
    assert both.shape == (4, len(ft.BASELINE) + len(ft.FRAMEWORK))
    np.testing.assert_allclose(both[:, : len(ft.BASELINE)], base)
    np.testing.assert_allclose(both[2, len(ft.BASELINE) :], ft.framework(w[2]))
    np.testing.assert_allclose(lab.feature_rows(w, True, 2), both)


def test_softmax_recovers_a_known_model() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_normal((20_000, 2)) * [1.0, 3.0] + [0.5, -1.0]
    w = np.array([[0.0, 0.5, -0.5], [0.0, 1.0, -1.0], [0.0, -0.3, 0.6]])
    a = np.column_stack([np.ones(len(x)), (x - [0.5, -1.0]) / [1.0, 3.0]]) @ w
    p = np.exp(a) / np.exp(a).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in p], dtype=np.int64)
    model = lab.fit_softmax(x, y, 3, l2=1e-6)
    q = lab.predict(model, x)
    np.testing.assert_allclose(q.sum(axis=1), 1.0)
    assert float(np.mean(np.abs(q - p))) < 0.01
    strong = lab.predict(lab.fit_softmax(x, y, 3, l2=10.0), x)  # heavy ridge pulls towards the shares
    assert float(np.std(strong[:, 1])) < 0.5 * float(np.std(q[:, 1]))
    flat = lab.fit_softmax(np.column_stack([np.ones(9), x[:9, 0]]), y[:9], 3)
    assert np.all(np.isfinite(flat[2]))  # a constant column does not break it


def test_softmax_loss_and_gradient() -> None:
    rng = np.random.default_rng(4)
    z = np.column_stack([np.ones(30), rng.standard_normal((30, 2))])
    onehot = np.eye(3)[rng.integers(0, 3, 30)]
    pen = np.ones((3, 3))
    pen[0] = 0.0
    w = rng.standard_normal(9)
    value, grad = lab.softmax_loss(w, z, onehot, pen, 0.7)
    a = z @ w.reshape(3, 3)
    logp = a - np.log(np.exp(a).sum(axis=1, keepdims=True))
    want = -np.mean(np.sum(onehot * logp, axis=1)) + 0.35 * np.sum(pen * w.reshape(3, 3) ** 2)
    assert value == pytest.approx(want)
    eps = 1e-6
    num = [
        (
            lab.softmax_loss(w + eps * e, z, onehot, pen, 0.7)[0]
            - lab.softmax_loss(w - eps * e, z, onehot, pen, 0.7)[0]
        )
        / (2 * eps)
        for e in np.eye(9)
    ]
    np.testing.assert_allclose(grad, num, atol=1e-6)


def test_heavy_ridge_leaves_the_class_shares() -> None:
    rng = np.random.default_rng(5)
    x = rng.standard_normal((1000, 2))
    y = (rng.random(1000) < 0.2).astype(np.int64)
    p = lab.predict(lab.fit_softmax(x, y, 2, l2=1e4), x)
    np.testing.assert_allclose(p[:, 1], np.mean(y), atol=0.005)  # intercepts are not shrunk


def test_log_losses_and_class_auc() -> None:
    p = np.array([[0.5, 0.5], [0.9, 0.1], [0.0, 1.0]])
    y = np.array([1, 0, 0])
    np.testing.assert_allclose(lab.log_losses(p, y), [math.log(2), -math.log(0.9), -math.log(1e-12)])
    assert lab.class_auc(p, np.array([0, 0, 1]), 1) == pytest.approx(1.0)
    assert lab.class_auc(p, np.array([1, 0, 0]), 1) == pytest.approx(0.5)  # 0.5 beats 0.1, loses to 1.0


def test_bootstrap_gain() -> None:
    y = np.repeat([0, 1], 50)
    flat = lab.bootstrap_gain(np.full(100, 0.03), y, 200, 1)
    assert flat == {
        "gain": pytest.approx(0.03),
        "lo": pytest.approx(0.03),
        "hi": pytest.approx(0.03),
        "p_not_positive": 0.0,
    }
    d = np.where(y == 0, 1.0, -1.0)  # stratified: every draw keeps 50 of each class
    g = lab.bootstrap_gain(d, y, 200, 1)
    assert g["lo"] == pytest.approx(0.0)
    assert g["hi"] == pytest.approx(0.0)
    noisy = lab.bootstrap_gain(np.random.default_rng(0).standard_normal(100), y, 2000, 2, level=0.9)
    assert noisy["lo"] < noisy["gain"] < noisy["hi"]
    assert noisy["hi"] - noisy["lo"] == pytest.approx(2 * 1.645 * 0.1, rel=0.25)
    wider = lab.bootstrap_gain(np.random.default_rng(0).standard_normal(100), y, 2000, 2)
    assert wider["hi"] - wider["lo"] > noisy["hi"] - noisy["lo"]
    assert 0.0 < noisy["p_not_positive"] < 1.0


def test_decide() -> None:
    def res(gain: float, lo: float) -> dict[str, dict[str, float]]:
        return {"gain": {"gain": gain, "lo": lo, "hi": gain + 0.1}}

    assert lab.decide(res(0.03, 0.001), 256)["passes"]
    assert not lab.decide(res(0.019, 0.001), 256)["passes"]
    assert lab.decide(res(0.02, 0.001), 256)["passes"]
    assert not lab.decide(res(0.05, 0.0), 256)["passes"]
    sens = lab.decide(res(0.05, 0.01), 128)
    assert not sens["passes"]
    assert not sens["deciding"]
    assert pytest.approx(1 - 0.05 / 6) == lab.LEVEL


def test_diagnostics() -> None:
    nb = len(ft.BASELINE)
    xb = np.zeros((6, nb))
    xf = np.zeros((6, len(ft.FRAMEWORK)))
    y = np.array([0, 0, 0, 1, 1, 1])
    xf[:, ft.FRAMEWORK.index("delta_alpha")] = [0.1, 0.2, 0.3, 0.5, 0.6, 0.7]
    xb[:, ft.BASELINE.index("std")] = [3.0, 2.0, 1.0, 1.0, 2.0, 3.0]
    d = lab.diagnostics(xf, xb, y, ["gauss", "mrw"])
    assert d["gauss"]["delta_alpha_mean"] == pytest.approx(0.2)
    assert d["gauss"]["spearman_delta_alpha_std"] == pytest.approx(-1.0)
    assert d["mrw"]["spearman_delta_alpha_std"] == pytest.approx(1.0)
    assert d["mrw"]["delta_alpha_auc_vs_gauss"] == pytest.approx(1.0)
    assert d["mrw"]["delta_alpha_sd"] == pytest.approx(np.std([0.5, 0.6, 0.7]))
    assert math.isnan(d["gauss"]["delta_alpha_auc_vs_gauss"])


def test_calibrate_picks_the_strength_nearest_the_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lab, "GRID", {"student": (3.0, 100.0)})
    seen: list[float] = []
    real_rows = lab.feature_rows

    def spy(windows: np.ndarray, *a: object) -> np.ndarray:
        seen.append(float(windows[0, 0]))
        return real_rows(windows, *a)  # type: ignore[arg-type]

    monkeypatch.setattr(lab, "feature_rows", spy)
    out = lab.calibrate(1, 40, 128, 1)
    for s in (1, 2):  # gauss windows of the fit and of the test seed are both used
        assert float(lab.draw(s, ["gauss"], 1, 128, pr.STRENGTHS)[0][0, 0]) in seen
    aucs = [r["auc"] for r in out["student"]["grid"]]
    assert aucs[0] > 0.9 > aucs[1]
    chosen = min(out["student"]["grid"], key=lambda r: abs(r["auc"] - lab.TARGET_AUC))["strength"]
    assert out["student"]["chosen"] == chosen


def test_run_and_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seeds: list[int] = []
    real_draw = lab.draw

    def spy(seed: int, *a: object) -> tuple[np.ndarray, np.ndarray]:
        seeds.append(seed)
        return real_draw(seed, *a)  # type: ignore[arg-type]

    monkeypatch.setattr(lab, "draw", spy)
    res = lab.run(3, 12, 64, 1, 50)
    assert seeds == [3, 4]  # the test windows come from another seed
    monkeypatch.setattr(lab, "draw", real_draw)
    ll = res["log_loss"]
    assert len({ll["baselines"], ll["framework"], ll["both"], ll["null"]}) == 4
    assert set(res["log_loss"]) == set(lab.MODELS)
    assert np.sum(res["confusion_both"]) == 12 * len(pr.KINDS)
    assert [sum(row) for row in res["confusion_baselines"]] == [12] * len(pr.KINDS)
    for m in lab.MODELS:
        assert res["log_loss"][m] == pytest.approx(np.mean([res["class_log_loss"][k][m] for k in pr.KINDS]))
    assert res["gain"]["gain"] == pytest.approx(res["log_loss"]["baselines"] - res["log_loss"]["both"])
    assert res["null_gain"]["gain"] == pytest.approx(res["log_loss"]["baselines"] - res["log_loss"]["null"])
    out = tmp_path / "r.json"
    assert (
        lab.main(
            [
                "--window",
                "64",
                "--per-class",
                "8",
                "--workers",
                "1",
                "--boots",
                "20",
                "--seed",
                "4",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    saved = json.loads(out.read_text())
    assert saved["config"]["strengths"] == pr.STRENGTHS
    assert saved["decision"]["deciding"] is False
    assert "decision:" in lab.compact(saved)


def test_finite_size(tmp_path: Path) -> None:
    out = lab.finite_size(2, (64, 128), 6, 1)
    assert set(out) == {"64", "128"}
    assert set(out["64"]) == set(pr.KINDS)
    w, y = lab.draw(2, pr.KINDS, 6, 64, pr.STRENGTHS)
    da = np.array([mf.width_and_peak(mf.QS, mf.hurst(r))[0] for r in w[y == 4]])
    c = out["64"]["mrw"]
    assert c["mean"] == pytest.approx(np.mean(da))
    assert c["q90"] == pytest.approx(np.quantile(da, 0.9))
    assert c["q99"] == pytest.approx(np.quantile(da, 0.99))
    assert c["share_above_threshold"] == pytest.approx(np.mean(da > lab.CHAOS_THRESHOLD))
    assert lab.finite_size(2, (64,), 6, 2)["64"] == out["64"]
    f = tmp_path / "f.json"
    assert lab.main(["--finite-size", "--per-class", "4", "--workers", "1", "--out", str(f)]) == 0
    saved = json.loads(f.read_text())
    assert list(saved["finite_size"]) == [str(n) for n in lab.FINITE_SIZE_LENGTHS]
    assert "Delta alpha by window length" in lab.compact(saved)
