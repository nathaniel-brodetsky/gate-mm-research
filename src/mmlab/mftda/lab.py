"""Target 1 of docs/mftda-plan.md: does the MF-TDA vector see more than simple statistics?

Seven return processes with unit unconditional variance (`mmlab.mftda.processes`) differ from iid
Gaussian returns by one mechanism each. Windows of 256 returns (128 as a sensitivity check) are drawn
independently; each gets the 11 baseline statistics and the 16 framework features
(`mmlab.mftda.features`). Multinomial ridge logistic models fit on one set of windows and are scored on
another, drawn with another seed: baselines alone, framework alone, both, and a null control (the
baselines plus 16 columns of noise). The primary measure is the gain in test log loss of both over the
baselines, with a stratified bootstrap interval over test windows.

Rule (docs/mftda-plan.md, written before the run): the framework adds information beyond simple
statistics if, at 256 steps, the gain is at least 0.02 nats and the lower end of its 1 - 0.05/6
interval is above 0.

Usage:
    python -m mmlab.mftda.lab --calibrate                       # strengths, on the baselines alone
    python -m mmlab.mftda.lab --workers 2 --out results/mftda/synthetic_256.json
    python -m mmlab.mftda.lab --window 128 --workers 2 --out results/mftda/synthetic_128.json
    python -m mmlab.mftda.lab --finite-size --workers 2 --out results/mftda/finite_size.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.stats import spearmanr

from mmlab.mftda import features as ft
from mmlab.mftda import multifractal as mf
from mmlab.mftda import processes as pr
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
Ints = NDArray[np.int64]
Model = tuple[F, F, F]

WINDOW = 256
PER_CLASS = 500
SEED = 20261202
CALIBRATION_SEED = 999
CALIBRATION_PER_CLASS = 300
TARGET_AUC = 0.80
GRID: dict[str, tuple[float, ...]] = {
    "student": (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0),
    "garch": (0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15),
    "jumps": (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6),
    "mrw": (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06),
    "regime": (1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0, 2.5),
    "fgn": (0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.58, 0.6),
}
L2 = 1e-3
MIN_GAIN = 0.02
LEVEL = 1.0 - 0.05 / 6
BOOTS = 2000
MODELS = ("baselines", "framework", "both", "null")
CHAOS_THRESHOLD = 0.85  # the lower end of the 2025 description's chaos threshold (0.85-0.90)
FINITE_SIZE_LENGTHS = (128, 256, 512, 1024, 4096)
FINITE_SIZE_WINDOWS = 300


def draw(
    seed: int, kinds: Sequence[str], per_class: int, n: int, strengths: dict[str, float]
) -> tuple[F, Ints]:
    """per_class windows of n returns of each process, labelled 0, 1, ... in the order of `kinds`.

    Window i of a process uses the seed (seed, its index in processes.KINDS, i): streams never overlap
    across processes, whichever subset is drawn.
    """
    rows, labels = [], []
    for k, kind in enumerate(kinds):
        stream = pr.KINDS.index(kind)
        for i in range(per_class):
            rng = np.random.default_rng([seed, stream, i])
            rows.append(pr.window(rng, kind, n, strengths[kind]))
            labels.append(k)
    return np.vstack(rows), np.asarray(labels, dtype=np.int64)


def _row(task: tuple[F, bool]) -> list[float]:
    r, with_framework = task
    return ft.baseline(r) + (ft.framework(r) if with_framework else [])


def feature_rows(windows: F, with_framework: bool, workers: int) -> F:
    tasks = [(w, with_framework) for w in windows]
    if workers <= 1:
        rows = [_row(t) for t in tasks]
    else:
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(_row, tasks, chunksize=50))
    return np.asarray(rows, dtype=np.float64)


def softmax_loss(w_flat: F, z: F, onehot: F, pen: F, l2: float) -> tuple[float, F]:
    """Mean cross-entropy plus l2 / 2 times the penalised squared weights, and its gradient."""
    w = w_flat.reshape(z.shape[1], onehot.shape[1])
    a = z @ w
    a -= a.max(axis=1, keepdims=True)
    logp = a - np.log(np.exp(a).sum(axis=1, keepdims=True))
    n = len(z)
    value = -float(np.sum(onehot * logp)) / n + 0.5 * l2 * float(np.sum(pen * w * w))
    grad = z.T @ (np.exp(logp) - onehot) / n + l2 * pen * w
    return value, np.asarray(grad.ravel(), dtype=np.float64)


def fit_softmax(x: F, y: Ints, k: int, l2: float = L2) -> Model:
    """Multinomial ridge logistic regression on standardised columns (intercepts not penalised)."""
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    z = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    onehot = np.eye(k)[y]
    pen = np.ones((z.shape[1], k))
    pen[0] = 0.0
    w0 = np.zeros(z.shape[1] * k)
    opt = minimize(
        softmax_loss, w0, args=(z, onehot, pen, l2), jac=True, method="L-BFGS-B", options={"maxiter": 2000}
    )
    return mu, sd, np.asarray(opt.x, dtype=np.float64).reshape(z.shape[1], k)


def predict(model: Model, x: F) -> F:
    mu, sd, w = model
    a = np.column_stack([np.ones(len(x)), (x - mu) / sd]) @ w
    a -= a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return np.asarray(e / e.sum(axis=1, keepdims=True), dtype=np.float64)


def log_losses(p: F, y: Ints) -> F:
    """Per-window -log p(true class), probabilities floored at 1e-12."""
    return np.asarray(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)), dtype=np.float64)


def bootstrap_gain(d: F, y: Ints, boots: int, seed: int, level: float = LEVEL) -> dict[str, float]:
    """Mean of d with a percentile interval from resampling windows within each class."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in np.unique(y)]
    draws = np.empty(boots)
    for b in range(boots):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        draws[b] = float(np.mean(d[idx]))
    lo, hi = np.quantile(draws, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {
        "gain": float(np.mean(d)),
        "lo": float(lo),
        "hi": float(hi),
        "p_not_positive": float(np.mean(draws <= 0)),
    }


def class_auc(p: F, y: Ints, k: int) -> float:
    """One-vs-rest AUC of the probability of class k."""
    return auc(p[:, k], (y == k).astype(np.int64))


def calibrate(seed: int, per_class: int, n: int, workers: int) -> dict[str, Any]:
    """Baseline AUC of each class against gauss over its grid; pick the strength nearest TARGET_AUC."""
    out: dict[str, Any] = {}
    gauss = {s: draw(seed + s, ["gauss"], per_class, n, pr.STRENGTHS)[0] for s in (0, 1)}
    xg = {s: feature_rows(gauss[s], False, workers) for s in (0, 1)}
    for kind, grid in GRID.items():
        rows = []
        for strength in grid:
            st = dict(pr.STRENGTHS) | {kind: strength}
            xs = {
                s: feature_rows(draw(seed + s, [kind], per_class, n, st)[0], False, workers) for s in (0, 1)
            }
            y = np.repeat(np.array([0, 1], dtype=np.int64), per_class)
            model = fit_softmax(np.vstack([xg[0], xs[0]]), y, 2)
            p = predict(model, np.vstack([xg[1], xs[1]]))
            rows.append({"strength": strength, "auc": class_auc(p, y, 1)})
        best = min(rows, key=lambda r: abs(r["auc"] - TARGET_AUC))
        out[kind] = {"grid": rows, "chosen": best["strength"]}
    return out


def diagnostics(xf: F, xb: F, y: Ints, kinds: Sequence[str]) -> dict[str, Any]:
    """Delta alpha by class: mean, rank correlation with the window's std, AUC against gauss."""
    da = xf[:, ft.FRAMEWORK.index("delta_alpha")]
    sd = xb[:, ft.BASELINE.index("std")]
    out: dict[str, Any] = {}
    g = y == 0
    for k, kind in enumerate(kinds):
        m = y == k
        rho = spearmanr(da[m], sd[m])[0]
        both = g | m
        out[kind] = {
            "delta_alpha_mean": float(np.mean(da[m])),
            "delta_alpha_sd": float(np.std(da[m])),
            "spearman_delta_alpha_std": float(rho),
            "delta_alpha_auc_vs_gauss": auc(da[both], (y[both] == k).astype(np.int64)) if k else math.nan,
        }
    return out


def _delta_alpha(r: F) -> float:
    return mf.width_and_peak(mf.QS, mf.hurst(r))[0]


def finite_size(seed: int, lengths: Sequence[int], windows: int, workers: int) -> dict[str, Any]:
    """Delta alpha of each process by window length: mean, quantiles, share above CHAOS_THRESHOLD."""
    out: dict[str, Any] = {}
    for n in lengths:
        w, y = draw(seed, pr.KINDS, windows, n, pr.STRENGTHS)
        if workers <= 1:
            da = np.array([_delta_alpha(r) for r in w])
        else:
            with ProcessPoolExecutor(workers) as ex:
                da = np.array(list(ex.map(_delta_alpha, w, chunksize=50)))
        out[str(n)] = {
            kind: {
                "mean": float(np.mean(da[y == k])),
                "q50": float(np.quantile(da[y == k], 0.5)),
                "q90": float(np.quantile(da[y == k], 0.9)),
                "q99": float(np.quantile(da[y == k], 0.99)),
                "share_above_threshold": float(np.mean(da[y == k] > CHAOS_THRESHOLD)),
            }
            for k, kind in enumerate(pr.KINDS)
        }
    return out


def run(seed: int, per_class: int, n: int, workers: int, boots: int) -> dict[str, Any]:
    kinds = pr.KINDS
    k = len(kinds)
    wtr, ytr = draw(seed, kinds, per_class, n, pr.STRENGTHS)
    wte, yte = draw(seed + 1, kinds, per_class, n, pr.STRENGTHS)
    xtr = feature_rows(wtr, True, workers)
    xte = feature_rows(wte, True, workers)
    nb = len(ft.BASELINE)
    noise = np.random.default_rng([seed, 99])
    ntr = noise.standard_normal((len(xtr), len(ft.FRAMEWORK)))
    nte = noise.standard_normal((len(xte), len(ft.FRAMEWORK)))
    design = {
        "baselines": (xtr[:, :nb], xte[:, :nb]),
        "framework": (xtr[:, nb:], xte[:, nb:]),
        "both": (xtr, xte),
        "null": (np.hstack([xtr[:, :nb], ntr]), np.hstack([xte[:, :nb], nte])),
    }
    probs = {m: predict(fit_softmax(a, ytr, k), b) for m, (a, b) in design.items()}
    ll = {m: log_losses(p, yte) for m, p in probs.items()}
    res: dict[str, Any] = {
        "log_loss": {m: float(np.mean(v)) for m, v in ll.items()},
        "accuracy": {m: float(np.mean(np.argmax(p, axis=1) == yte)) for m, p in probs.items()},
        "gain": bootstrap_gain(ll["baselines"] - ll["both"], yte, boots, seed + 2),
        "null_gain": bootstrap_gain(ll["baselines"] - ll["null"], yte, boots, seed + 3),
        "framework_vs_baselines": bootstrap_gain(ll["baselines"] - ll["framework"], yte, boots, seed + 4),
        "class_auc": {kind: {m: class_auc(probs[m], yte, c) for m in MODELS} for c, kind in enumerate(kinds)},
        "class_log_loss": {
            kind: {m: float(np.mean(ll[m][yte == c])) for m in MODELS} for c, kind in enumerate(kinds)
        },
        "confusion_both": np.bincount(yte * k + np.argmax(probs["both"], axis=1), minlength=k * k)
        .reshape(k, k)
        .tolist(),
        "confusion_baselines": np.bincount(yte * k + np.argmax(probs["baselines"], axis=1), minlength=k * k)
        .reshape(k, k)
        .tolist(),
        "diagnostics": diagnostics(xte[:, nb:], xte[:, :nb], yte, kinds),
    }
    return res


def decide(res: dict[str, Any], window: int) -> dict[str, Any]:
    g = res["gain"]
    passes = window == WINDOW and g["gain"] >= MIN_GAIN and g["lo"] > 0
    return {
        "rule": f"gain >= {MIN_GAIN} nats and the {LEVEL:.4f} interval above 0, at {WINDOW} steps",
        "deciding": window == WINDOW,
        "passes": bool(passes),
    }


def compact(res: dict[str, Any]) -> str:
    if "finite_size" in res:
        lines = [f"Delta alpha by window length: mean / 90% / 99% quantile / share above {CHAOS_THRESHOLD}"]
        lines.append("length  " + "  ".join(f"{k:>22}" for k in pr.KINDS))
        for n, by_kind in res["finite_size"].items():
            row = [
                f"{c['mean']:.2f}/{c['q90']:.2f}/{c['q99']:.2f}/{c['share_above_threshold']:.3f}"
                for c in by_kind.values()
            ]
            lines.append(f"{n:>6}  " + "  ".join(f"{x:>22}" for x in row))
        return "\n".join(lines)
    if "calibration" in res:
        lines = ["class     strength:AUC vs gauss (baselines)            chosen"]
        for kind, c in res["calibration"].items():
            cells = " ".join(f"{r['strength']:g}:{r['auc']:.2f}" for r in c["grid"])
            lines.append(f"{kind:<9} {cells}  -> {c['chosen']:g}")
        return "\n".join(lines)
    r = res["results"]
    lines = [f"window {res['config']['window']}, {res['config']['per_class']} test windows per class"]
    lines.append("model      log loss  accuracy")
    for m in MODELS:
        lines.append(f"{m:<10} {r['log_loss'][m]:.4f}    {r['accuracy'][m]:.3f}")
    for key, name in (
        ("gain", "both - baselines"),
        ("null_gain", "null - baselines"),
        ("framework_vs_baselines", "framework - baselines"),
    ):
        g = r[key]
        lines.append(f"gain {name:<22} {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]")
    lines.append(
        "class     AUC base  AUC both  dAUC    LL base  LL both  da mean  rho(da,sd)  da AUC vs gauss"
    )
    for kind in r["class_auc"]:
        a, lc, d = r["class_auc"][kind], r["class_log_loss"][kind], r["diagnostics"][kind]
        lines.append(
            f"{kind:<9} {a['baselines']:.3f}     {a['both']:.3f}     {a['both'] - a['baselines']:+.3f}  "
            f"{lc['baselines']:.3f}    {lc['both']:.3f}    {d['delta_alpha_mean']:.3f}    "
            f"{d['spearman_delta_alpha_std']:+.2f}       {d['delta_alpha_auc_vs_gauss']:.3f}"
        )
    d = res["decision"]
    verdict = ("PASSES" if d["passes"] else "fails") if d["deciding"] else "sensitivity (decides nothing)"
    lines.append(f"decision: {verdict} ({d['rule']})")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Synthetic test of the MF-TDA framework against simple statistics."
    )
    p.add_argument("--calibrate", action="store_true", help="set strengths on the baselines alone")
    p.add_argument("--finite-size", action="store_true", help="Delta alpha of each process by window length")
    p.add_argument("--window", type=int, default=WINDOW)
    p.add_argument("--per-class", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--boots", type=int, default=BOOTS)
    p.add_argument("--out")
    a = p.parse_args(argv)
    config: dict[str, Any] = {"window": a.window, "workers": a.workers, "gudhi": version("gudhi")}
    if a.finite_size:
        seed = SEED + 10 if a.seed is None else a.seed
        per = FINITE_SIZE_WINDOWS if a.per_class is None else a.per_class
        config |= {
            "seed": seed,
            "per_class": per,
            "lengths": list(FINITE_SIZE_LENGTHS),
            "strengths": pr.STRENGTHS,
        }
        del config["window"]
        res: dict[str, Any] = {
            "config": config,
            "finite_size": finite_size(seed, FINITE_SIZE_LENGTHS, per, a.workers),
        }
    elif a.calibrate:
        seed = CALIBRATION_SEED if a.seed is None else a.seed
        per = CALIBRATION_PER_CLASS if a.per_class is None else a.per_class
        config |= {"seed": seed, "per_class": per, "target_auc": TARGET_AUC}
        res = {"config": config, "calibration": calibrate(seed, per, a.window, a.workers)}
    else:
        seed = SEED if a.seed is None else a.seed
        per = PER_CLASS if a.per_class is None else a.per_class
        config |= {
            "seed": seed,
            "per_class": per,
            "strengths": pr.STRENGTHS,
            "boots": a.boots,
            "level": LEVEL,
            "baseline": list(ft.BASELINE),
            "framework": list(ft.FRAMEWORK),
        }
        res = {"config": config, "results": run(seed, per, a.window, a.workers, a.boots)}
        res["decision"] = decide(res["results"], a.window)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    print(compact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
