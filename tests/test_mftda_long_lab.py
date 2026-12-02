from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mmlab.mftda import features as ft
from mmlab.mftda import lab
from mmlab.mftda import long_lab as ll
from mmlab.mftda import processes as pr
from mmlab.topology.regime_lab import auc


def test_rows() -> None:
    w, _ = lab.draw(1, ["gauss"], 3, 128, ll.STRENGTHS)
    x = ll.rows(w, 1)
    assert x.shape == (3, ll.NB + len(ft.MULTIFRACTAL))
    np.testing.assert_allclose(x[1], ft.baseline_long(w[1]) + ft.multifractal(w[1]))
    np.testing.assert_allclose(ll.rows(w, 1, base_only=True), x[:, : ll.NB])
    np.testing.assert_allclose(ll.rows(w, 2), x)
    assert len(ft.BASELINE) == ll.NS
    assert len(ft.BASELINE) + 3 == ll.NB


def test_constants() -> None:
    assert set(ll.STRENGTHS) == set(pr.KINDS)
    assert set(ll.GRID) == set(pr.KINDS) - {"gauss"}
    assert ll.WINDOW == 2048
    assert pytest.approx(1 - 0.05 / 7) == ll.LEVEL


def test_decide() -> None:
    def res(gain: float, lo: float) -> dict[str, dict[str, float]]:
        return {"gain": {"gain": gain, "lo": lo, "hi": gain + 0.1}}

    assert ll.decide(res(0.02, 0.001), 2048)["passes"]
    assert not ll.decide(res(0.0199, 0.001), 2048)["passes"]
    assert not ll.decide(res(0.05, 0.0), 2048)["passes"]
    sens = ll.decide(res(0.05, 0.01), 4096)
    assert not sens["passes"]
    assert not sens["deciding"]


def test_calibrate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ll, "GRID", {"student": (3.0, 200.0)})
    calls: list[tuple[int, tuple[str, ...]]] = []
    real = lab.draw

    def spy(seed: int, kinds: list[str], *a: object) -> tuple[np.ndarray, np.ndarray]:
        calls.append((seed, tuple(kinds)))
        return real(seed, kinds, *a)  # type: ignore[arg-type]

    monkeypatch.setattr(lab, "draw", spy)
    out = ll.calibrate(1, 40, 128, 1)
    monkeypatch.setattr(lab, "draw", real)
    assert sorted(c for c in calls if c[1] == ("gauss",)) == [(1, ("gauss",)), (2, ("gauss",))]
    a = [r["auc"] for r in out["student"]["grid"]]
    assert a[0] > 0.9 > a[1]
    assert (
        out["student"]["chosen"] == min(out["student"]["grid"], key=lambda r: abs(r["auc"] - 0.8))["strength"]
    )


def test_run_and_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seeds: list[int] = []
    real = lab.draw

    def spy(seed: int, *a: object) -> tuple[np.ndarray, np.ndarray]:
        seeds.append(seed)
        return real(seed, *a)  # type: ignore[arg-type]

    levels: list[float] = []
    real_boot = lab.bootstrap_gain

    def boot_spy(
        d: np.ndarray, y: np.ndarray, boots: int, seed: int, level: float = lab.LEVEL
    ) -> dict[str, float]:
        levels.append(level)
        return real_boot(d, y, boots, seed, level)

    monkeypatch.setattr(lab, "draw", spy)
    monkeypatch.setattr(lab, "bootstrap_gain", boot_spy)
    res = ll.run(3, 10, 128, 1, 40)
    assert seeds == [3, 4]
    assert levels == [ll.LEVEL] * 4
    monkeypatch.setattr(lab, "draw", real)
    monkeypatch.setattr(lab, "bootstrap_gain", real_boot)
    wtr, ytr = lab.draw(3, pr.KINDS, 10, 128, ll.STRENGTHS)
    wte, yte = lab.draw(4, pr.KINDS, 10, 128, ll.STRENGTHS)
    xtr, xte = ll.rows(wtr, 1), ll.rows(wte, 1)
    p = lab.predict(lab.fit_softmax(xtr[:, ll.NB :], ytr, 7), xte[:, ll.NB :])
    assert res["log_loss"]["multifractal"] == pytest.approx(float(np.mean(lab.log_losses(p, yte))))
    lo = res["log_loss"]
    assert set(lo) == set(ll.MODELS)
    assert len(set(lo.values())) == len(ll.MODELS)  # every design differs
    assert res["gain"]["gain"] == pytest.approx(lo["baselines"] - lo["both"])
    assert res["null_gain"]["gain"] == pytest.approx(lo["baselines"] - lo["null"])
    assert res["multifractal_vs_baselines"]["gain"] == pytest.approx(lo["baselines"] - lo["multifractal"])
    assert res["short_gain"]["gain"] == pytest.approx(lo["short_baselines"] - lo["short_both"])
    w, y = lab.draw(4, pr.KINDS, 10, 128, ll.STRENGTHS)
    da = np.array([ft.multifractal(r)[ft.MULTIFRACTAL.index("delta_alpha")] for r in w])
    assert res["delta_alpha"]["mrw"]["mean"] == pytest.approx(np.mean(da[y == 4]))
    assert res["delta_alpha"]["mrw"]["auc_vs_gauss"] == pytest.approx(
        auc(da[(y == 0) | (y == 4)], (y[(y == 0) | (y == 4)] == 4).astype(np.int64))
    )
    out = tmp_path / "r.json"
    assert (
        ll.main(["--window", "128", "--per-class", "6", "--workers", "1", "--boots", "20", "--out", str(out)])
        == 0
    )
    saved = json.loads(out.read_text())
    assert saved["config"]["strengths"] == ll.STRENGTHS
    assert saved["decision"]["deciding"] is False
    assert "decision:" in ll.compact(saved)
    c = tmp_path / "c.json"
    monkeypatch.setattr(ll, "GRID", {"garch": (0.01,)})
    assert (
        ll.main(["--calibrate", "--window", "128", "--per-class", "8", "--workers", "1", "--out", str(c)])
        == 0
    )
    assert "chosen" in ll.compact(json.loads(c.read_text()))
