"""Target 1b of docs/mftda-plan.md: the multifractal part of the vector on long windows.

Target 1 found no gain at 256 steps, where Delta alpha is mostly finite-size noise; the processes
separate in Delta alpha only from about 2,048 steps. Same seven processes and design as
`mmlab.mftda.lab`, at 2,048 steps (deciding) and 4,096 (sensitivity), with two changes fixed before
the run: the baseline adds simple statistics at the lags the MF-DFA scales reach (|returns|
autocorrelation at 50 and 200, variance ratio at 64: 14 in all), and the framework side is its
multifractal part (h(q) for q = -5..5, Delta alpha, alpha0: 13), because Rips H1 of 2,000 points
takes about 40 s a window. Strengths were set again on the 14 statistics alone (`--calibrate`).

Rule (docs/mftda-plan.md, amendment 1, written before the run): the multifractal features add
information on long windows if, at 2,048 steps, adding them to the 14 statistics lowers the test log
loss by at least 0.02 nats and the lower end of the 1 - 0.05/7 interval of that gain is above 0.

Usage:
    python -m mmlab.mftda.long_lab --calibrate
    python -m mmlab.mftda.long_lab --workers 2 --out results/mftda/long_2048.json
    python -m mmlab.mftda.long_lab --window 4096 --workers 2 --out results/mftda/long_4096.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmlab.mftda import features as ft
from mmlab.mftda import lab
from mmlab.mftda import processes as pr
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
Ints = NDArray[np.int64]

WINDOW = 2048
PER_CLASS = 500
SEED = 20261204
CALIBRATION_SEED = 999
CALIBRATION_PER_CLASS = 300
TARGET_AUC = 0.80
GRID: dict[str, tuple[float, ...]] = {
    "student": (10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0, 200.0),
    "garch": (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06),
    "jumps": (0.01, 0.02, 0.03, 0.05, 0.07, 0.1),
    "mrw": (0.001, 0.002, 0.003, 0.005, 0.007, 0.01),
    "regime": (1.05, 1.1, 1.15, 1.2, 1.3, 1.4),
    "fgn": (0.505, 0.51, 0.515, 0.52, 0.53, 0.55),
}
# Set on the 14 statistics alone (`--calibrate`, seed 999) before any multifractal feature was
# computed on these processes at these lengths: each against gauss near a baseline AUC of 0.80.
STRENGTHS: dict[str, float] = {
    "gauss": 0.0,
    "student": 40.0,
    "garch": 0.015,
    "jumps": 0.03,
    "mrw": 0.002,
    "regime": 1.2,
    "fgn": 0.52,
}
MIN_GAIN = 0.02
LEVEL = 1.0 - 0.05 / 7
MODELS = ("baselines", "multifractal", "both", "null", "short_baselines", "short_both")
NB = len(ft.BASELINE_LONG)
NS = len(ft.BASELINE)


def _row(r: F) -> list[float]:
    return ft.baseline_long(r) + ft.multifractal(r)


def _base_row(r: F) -> list[float]:
    return ft.baseline_long(r)


def rows(windows: F, workers: int, base_only: bool = False) -> F:
    f = _base_row if base_only else _row
    if workers <= 1:
        out = [f(w) for w in windows]
    else:
        with ProcessPoolExecutor(workers) as ex:
            out = list(ex.map(f, windows, chunksize=20))
    return np.asarray(out, dtype=np.float64)


def calibrate(seed: int, per_class: int, n: int, workers: int) -> dict[str, Any]:
    """Baseline AUC of each process against gauss over its grid; pick the strength nearest TARGET_AUC."""
    xg = {s: rows(lab.draw(seed + s, ["gauss"], per_class, n, STRENGTHS)[0], workers, True) for s in (0, 1)}
    y = np.repeat(np.array([0, 1], dtype=np.int64), per_class)
    out: dict[str, Any] = {}
    for kind, grid in GRID.items():
        found = []
        for strength in grid:
            st = dict(STRENGTHS) | {kind: strength}
            xs = {s: rows(lab.draw(seed + s, [kind], per_class, n, st)[0], workers, True) for s in (0, 1)}
            p = lab.predict(lab.fit_softmax(np.vstack([xg[0], xs[0]]), y, 2), np.vstack([xg[1], xs[1]]))
            found.append({"strength": strength, "auc": lab.class_auc(p, y, 1)})
        best = min(found, key=lambda r: abs(r["auc"] - TARGET_AUC))
        out[kind] = {"grid": found, "chosen": best["strength"]}
    return out


def run(seed: int, per_class: int, n: int, workers: int, boots: int) -> dict[str, Any]:
    kinds = pr.KINDS
    k = len(kinds)
    wtr, ytr = lab.draw(seed, kinds, per_class, n, STRENGTHS)
    wte, yte = lab.draw(seed + 1, kinds, per_class, n, STRENGTHS)
    xtr, xte = rows(wtr, workers), rows(wte, workers)
    noise = np.random.default_rng([seed, 99])
    nm = len(ft.MULTIFRACTAL)
    ntr, nte = noise.standard_normal((len(xtr), nm)), noise.standard_normal((len(xte), nm))
    design = {
        "baselines": (xtr[:, :NB], xte[:, :NB]),
        "multifractal": (xtr[:, NB:], xte[:, NB:]),
        "both": (xtr, xte),
        "null": (np.hstack([xtr[:, :NB], ntr]), np.hstack([xte[:, :NB], nte])),
        "short_baselines": (xtr[:, :NS], xte[:, :NS]),
        "short_both": (np.hstack([xtr[:, :NS], xtr[:, NB:]]), np.hstack([xte[:, :NS], xte[:, NB:]])),
    }
    probs = {m: lab.predict(lab.fit_softmax(a, ytr, k), b) for m, (a, b) in design.items()}
    ll = {m: lab.log_losses(p, yte) for m, p in probs.items()}
    da = xte[:, NB + ft.MULTIFRACTAL.index("delta_alpha")]
    g = yte == 0
    return {
        "log_loss": {m: float(np.mean(v)) for m, v in ll.items()},
        "accuracy": {m: float(np.mean(np.argmax(p, axis=1) == yte)) for m, p in probs.items()},
        "gain": lab.bootstrap_gain(ll["baselines"] - ll["both"], yte, boots, seed + 2, LEVEL),
        "null_gain": lab.bootstrap_gain(ll["baselines"] - ll["null"], yte, boots, seed + 3, LEVEL),
        "multifractal_vs_baselines": lab.bootstrap_gain(
            ll["baselines"] - ll["multifractal"], yte, boots, seed + 4, LEVEL
        ),
        "short_gain": lab.bootstrap_gain(
            ll["short_baselines"] - ll["short_both"], yte, boots, seed + 5, LEVEL
        ),
        "class_auc": {
            kind: {m: lab.class_auc(probs[m], yte, c) for m in MODELS} for c, kind in enumerate(kinds)
        },
        "delta_alpha": {
            kind: {
                "mean": float(np.mean(da[yte == c])),
                "auc_vs_gauss": auc(da[g | (yte == c)], (yte[g | (yte == c)] == c).astype(np.int64))
                if c
                else float("nan"),
            }
            for c, kind in enumerate(kinds)
        },
    }


def decide(res: dict[str, Any], window: int) -> dict[str, Any]:
    g = res["gain"]
    return {
        "rule": f"gain >= {MIN_GAIN} nats and the {LEVEL:.4f} interval above 0, at {WINDOW} steps",
        "deciding": window == WINDOW,
        "passes": bool(window == WINDOW and g["gain"] >= MIN_GAIN and g["lo"] > 0),
    }


def compact(res: dict[str, Any]) -> str:
    if "calibration" in res:
        lines = ["class     strength:AUC vs gauss (14 statistics)            chosen"]
        for kind, c in res["calibration"].items():
            cells = " ".join(f"{r['strength']:g}:{r['auc']:.2f}" for r in c["grid"])
            lines.append(f"{kind:<9} {cells}  -> {c['chosen']:g}")
        return "\n".join(lines)
    r = res["results"]
    lines = [f"window {res['config']['window']}, {res['config']['per_class']} test windows per class"]
    lines.append("model             log loss  accuracy")
    lines += [f"{m:<17} {r['log_loss'][m]:.4f}    {r['accuracy'][m]:.3f}" for m in MODELS]
    names = (
        ("gain", "both - baselines"),
        ("null_gain", "null - baselines"),
        ("multifractal_vs_baselines", "multifractal - baselines"),
        ("short_gain", "short: both - baselines"),
    )
    for key, name in names:
        g = r[key]
        lines.append(f"gain {name:<26} {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]")
    lines.append("class     AUC base  AUC both  dAUC    da mean  da AUC vs gauss")
    for kind, a in r["class_auc"].items():
        d = r["delta_alpha"][kind]
        lines.append(
            f"{kind:<9} {a['baselines']:.3f}     {a['both']:.3f}     {a['both'] - a['baselines']:+.3f}  "
            f"{d['mean']:.3f}    {d['auc_vs_gauss']:.3f}"
        )
    d = res["decision"]
    verdict = ("PASSES" if d["passes"] else "fails") if d["deciding"] else "sensitivity (decides nothing)"
    lines.append(f"decision: {verdict} ({d['rule']})")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Target 1b: multifractal features on long windows.")
    p.add_argument("--calibrate", action="store_true", help="set strengths on the 14 statistics alone")
    p.add_argument("--window", type=int, default=WINDOW)
    p.add_argument("--per-class", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--boots", type=int, default=lab.BOOTS)
    p.add_argument("--out")
    a = p.parse_args(argv)
    config: dict[str, Any] = {"window": a.window, "workers": a.workers}
    if a.calibrate:
        seed = CALIBRATION_SEED if a.seed is None else a.seed
        per = CALIBRATION_PER_CLASS if a.per_class is None else a.per_class
        config |= {"seed": seed, "per_class": per, "target_auc": TARGET_AUC}
        res: dict[str, Any] = {"config": config, "calibration": calibrate(seed, per, a.window, a.workers)}
    else:
        seed = SEED if a.seed is None else a.seed
        per = PER_CLASS if a.per_class is None else a.per_class
        config |= {
            "seed": seed,
            "per_class": per,
            "strengths": STRENGTHS,
            "boots": a.boots,
            "level": LEVEL,
            "baseline": list(ft.BASELINE_LONG),
            "multifractal": list(ft.MULTIFRACTAL),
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
