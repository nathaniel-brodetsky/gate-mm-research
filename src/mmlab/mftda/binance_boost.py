"""Target 8 of docs/mftda-plan.md: does a nonlinear model find in the framework what a linear one missed?

The 2025 framework fed its vector to XGBoost; targets 2 and 7 used ridge logistic regression only. Here
gradient-boosted trees (XGBoost, CPU histogram method) on the same cached windows of B-001: the 13
statistics against the 13 statistics plus the 16 framework features (and the framework alone, as a
diagnostic), on the six drawdown cells of target 2 and the four three-class direction cells of target 7,
walk-forward by calendar year 2021-2025 as there. The linear model on the statistics at its best ridge is
reported beside them.

Each fit tunes itself inside its own training set, never on the test year: the training decisions are
split in time, the last 20% validate and the rest trains where its label ends before them; for each tree
depth in DEPTHS, boosting stops once the validation log loss has not improved for PATIENCE rounds; the
depth with the lowest validation loss is refitted on the whole training set with its number of rounds.
Learning rate, minimum child weight and leaf L2 are fixed; no row or column sampling, so a fit is
deterministic.

Rule (docs/mftda-plan.md, written before the run): in a cell, the framework adds information under
boosting if the test log loss of statistics + framework is lower than that of the statistics alone by at
least MIN_GAIN nats and the lower end of the 1 - 0.05/10 month-block interval of that gain is above 0.
A candidate is registered and tested once on 2026 before it counts; with none, the framework is closed
for nonlinear models too.

Usage:
    python -m mmlab.mftda.binance_boost data/interim/mftda_B001_features.parquet data/processed/B001_1h \
        --out results/mftda/binance_boost.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import xgboost as xgb
from numpy.typing import NDArray

from mmlab.mftda import binance_explore as be
from mmlab.mftda import binance_hurst as bh
from mmlab.mftda import binance_targets as bt
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
Ints = NDArray[np.int64]
B = NDArray[np.bool_]

DAY_MS = be.DAY_MS
SEED = 20261211
CELLS_IN_FAMILY = len(be.BARS) * (len(be.CELLS) + len(bt.DIRECTION_DAYS))  # 10
LEVEL = 1.0 - 0.05 / CELLS_IN_FAMILY
MIN_GAIN = 0.005  # nats
MODELS = ("stats", "framework", "both")
DEPTHS: tuple[int, ...] = (2, 3, 4)
ETA = 0.03
MAX_ROUNDS = 2000
PATIENCE = 50
MIN_CHILD_WEIGHT = 20.0
LEAF_L2 = 1.0
VALIDATION_SHARE = 0.2
THREADS = 4


@dataclass(frozen=True)
class Fit:
    booster: xgb.Booster
    depth: int
    rounds: int


def params(n_class: int, depth: int, seed: int) -> dict[str, Any]:
    p: dict[str, Any] = {
        "eta": ETA,
        "max_depth": depth,
        "min_child_weight": MIN_CHILD_WEIGHT,
        "lambda": LEAF_L2,
        "tree_method": "hist",
        "nthread": THREADS,
        "seed": seed,
        "verbosity": 0,
    }
    if n_class == 2:
        return p | {"objective": "binary:logistic", "eval_metric": "logloss"}
    return p | {"objective": "multi:softprob", "num_class": n_class, "eval_metric": "mlogloss"}


def inner_split(t: Ints, days: int, share: float = VALIDATION_SHARE) -> tuple[B, B]:
    """Inner training and validation masks of one training set: decisions from the cut on (the last
    `share` of the decisions in time) validate; earlier ones train if their label ends by the cut."""
    cut = int(np.sort(t)[min(len(t) - 1, int(len(t) * (1.0 - share)))])
    return t + days * DAY_MS <= cut, t >= cut


def fit(x: F, y: Ints, t: Ints, days: int, n_class: int, seed: int) -> Fit | None:
    """Depth and rounds chosen on the inner split, then refitted on all of x; None if a split lacks a
    class."""
    inner, val = inner_split(t, days)
    if len(np.unique(y[inner])) < n_class or len(np.unique(y[val])) < n_class:
        return None
    dtr = xgb.DMatrix(x[inner], label=y[inner])
    dva = xgb.DMatrix(x[val], label=y[val])
    best: tuple[float, int, int] | None = None
    for depth in DEPTHS:
        b = xgb.train(
            params(n_class, depth, seed),
            dtr,
            num_boost_round=MAX_ROUNDS,
            evals=[(dva, "val")],
            early_stopping_rounds=PATIENCE,
            verbose_eval=False,
        )
        score, rounds = float(b.best_score), int(b.best_iteration) + 1
        if best is None or score < best[0]:
            best = (score, depth, rounds)
    if best is None:
        return None
    _, depth, rounds = best
    full = xgb.train(params(n_class, depth, seed), xgb.DMatrix(x, label=y), num_boost_round=rounds)
    return Fit(full, depth, rounds)


def predict(f: Fit, x: F) -> F:
    return np.asarray(f.booster.predict(xgb.DMatrix(x)), dtype=np.float64)


def walk_forward_binary(
    t: Ints, x: F, y: Ints, days: int, seed: int, years: Sequence[int] = be.TEST_YEARS
) -> tuple[F, B, dict[str, dict[str, int]]]:
    """Out-of-sample P(y = 1) in the test years, its mask, and the depth and rounds chosen each year."""
    p = np.full(len(t), np.nan)
    chosen: dict[str, dict[str, int]] = {}
    for year in years:
        lo, hi = be.year_start_ms(year), be.year_start_ms(year + 1)
        test = (t >= lo) & (t < hi)
        train = t + days * DAY_MS <= lo
        if not test.any() or len(np.unique(y[train])) < 2:
            continue
        f = fit(x[train], y[train], t[train], days, 2, seed)
        if f is None:
            continue
        p[test] = predict(f, x[test])
        chosen[str(year)] = {"depth": f.depth, "rounds": f.rounds}
    return p, np.isfinite(p), chosen


def walk_forward_direction(
    t: Ints, sym: Ints, x: F, r: F, days: int, seed: int, years: Sequence[int] = be.TEST_YEARS
) -> tuple[F, Ints, dict[str, dict[str, int]]]:
    """As `binance_targets.walk_forward_direction` (terciles from each year's training rows), boosted."""
    p = np.full((len(t), 3), np.nan)
    labels = np.full(len(t), -1, dtype=np.int64)
    chosen: dict[str, dict[str, int]] = {}
    for year in years:
        lo, hi = be.year_start_ms(year), be.year_start_ms(year + 1)
        train = t + days * DAY_MS <= lo
        y = bt.terciles(r, sym, train)
        use = train & (y >= 0)
        test = (t >= lo) & (t < hi) & (y >= 0)
        if not test.any() or len(np.unique(y[use])) < 3:
            continue
        f = fit(x[use], y[use], t[use], days, 3, seed)
        if f is None:
            continue
        p[test] = predict(f, x[test])
        labels[test] = y[test]
        chosen[str(year)] = {"depth": f.depth, "rounds": f.rounds}
    return p, labels, chosen


def binary_loss(p: F, y: Ints) -> F:
    q = np.clip(p, 1e-12, 1 - 1e-12)
    return np.asarray(-(y * np.log(q) + (1 - y) * np.log(1 - q)), dtype=np.float64)


def class_loss(p: F, y: Ints) -> F:
    return np.asarray(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)), dtype=np.float64)


def lowest(losses: dict[float, F]) -> float:
    """The key whose mean loss is lowest."""
    means = {k: float(np.mean(v)) for k, v in losses.items()}
    return min(means, key=means.__getitem__)


def candidate(gain: dict[str, float]) -> bool:
    return bool(gain["gain"] >= MIN_GAIN and gain["lo"] > 0)


def designs(xb: F, xf: F) -> dict[str, F]:
    return {"stats": xb, "framework": xf, "both": np.hstack([xb, xf])}


def drawdown_cell(
    df: pl.DataFrame, bar: str, days: int, fall: float, boots: int, seed: int
) -> dict[str, Any]:
    t, y, xb, xf, dropped = be.cell_data(df, bar, days, fall)
    probs: dict[str, F] = {}
    chosen: dict[str, Any] = {}
    keep = np.ones(len(t), dtype=bool)
    for m, x in designs(xb, xf).items():
        probs[m], mask, chosen[m] = walk_forward_binary(t, x, y, days, seed)
        keep &= mask
    linear: dict[float, F] = {}
    for l2 in be.L2_GRID:
        linear[l2], mask = be.walk_forward(t, xb, y, days, l2=l2)
        keep &= mask
    out: dict[str, Any] = {"decisions": int(keep.sum()), "dropped_not_finite": dropped}
    if not keep.any():
        return out
    yk, mk = y[keep], be.month_of(t[keep])
    ll = {m: binary_loss(p[keep], yk) for m, p in probs.items()}
    lin_ll = {l2: binary_loss(p[keep], yk) for l2, p in linear.items()}
    l2 = lowest(lin_ll)
    out |= {
        "events": int(yk.sum()),
        "base_rate": float(yk.mean()),
        "models": {m: {"log_loss": float(np.mean(ll[m])), "auc": auc(probs[m][keep], yk)} for m in MODELS},
        "stats_linear": {
            "ridge": l2,
            "log_loss": float(np.mean(lin_ll[l2])),
            "auc": auc(linear[l2][keep], yk),
        },
        "chosen": chosen,
        "gain": be.month_bootstrap(ll["stats"] - ll["both"], mk, boots, seed, LEVEL),
        "framework_vs_stats": be.month_bootstrap(ll["stats"] - ll["framework"], mk, boots, seed + 1, LEVEL),
        "boosted_vs_linear_stats": be.month_bootstrap(lin_ll[l2] - ll["stats"], mk, boots, seed + 2, LEVEL),
    }
    out["candidate"] = candidate(out["gain"])
    return out


def direction_scores(p: F, y: Ints) -> dict[str, float]:
    ext = y != 1
    return {
        "log_loss": float(np.mean(class_loss(p, y))),
        "accuracy": float(np.mean(np.argmax(p, axis=1) == y)),
        "sign_balanced_accuracy": bh.balanced_accuracy(p[ext, 2] > p[ext, 0], y[ext] == 2),
        "size_auc": auc(p[:, 0] + p[:, 2], ext.astype(np.int64)),
    }


def direction_cell(
    df: pl.DataFrame, processed: Path, bar: str, days: int, boots: int, seed: int
) -> dict[str, Any]:
    t, sym, xb, xf, r = bt.direction_rows(df, processed, bar, days)
    if not len(t):
        return {"decisions": 0}
    probs: dict[str, F] = {}
    chosen: dict[str, Any] = {}
    keep = np.ones(len(t), dtype=bool)
    labels = np.full(len(t), -1, dtype=np.int64)
    for m, x in designs(xb, xf).items():
        probs[m], lab_m, chosen[m] = walk_forward_direction(t, sym, x, r, days, seed)
        keep &= (lab_m >= 0) & np.isfinite(probs[m]).all(1)
        labels = np.maximum(labels, lab_m)  # the same terciles wherever a model has them
    linear: dict[float, F] = {}
    for l2 in be.L2_GRID:
        linear[l2], lab_l = bt.walk_forward_direction(t, sym, xb, r, days, l2)
        keep &= (lab_l >= 0) & np.isfinite(linear[l2]).all(1)
    out: dict[str, Any] = {"decisions": int(keep.sum())}
    if not keep.any():
        return out
    y, mk = labels[keep], be.month_of(t[keep])
    ll = {m: class_loss(p[keep], y) for m, p in probs.items()}
    acc = {m: (np.argmax(p[keep], axis=1) == y).astype(np.float64) for m, p in probs.items()}
    lin_ll = {l2: class_loss(p[keep], y) for l2, p in linear.items()}
    l2 = lowest(lin_ll)
    out |= {
        "class_shares": np.bincount(y, minlength=3).tolist(),
        "models": {m: direction_scores(probs[m][keep], y) for m in MODELS},
        "stats_linear": {"ridge": l2, **direction_scores(linear[l2][keep], y)},
        "chosen": chosen,
        "gain": be.month_bootstrap(ll["stats"] - ll["both"], mk, boots, seed, LEVEL),
        "framework_vs_stats": be.month_bootstrap(ll["stats"] - ll["framework"], mk, boots, seed + 1, LEVEL),
        "boosted_vs_linear_stats": be.month_bootstrap(lin_ll[l2] - ll["stats"], mk, boots, seed + 2, LEVEL),
        "accuracy_both_minus_stats": be.month_bootstrap(
            acc["both"] - acc["stats"], mk, boots, seed + 3, LEVEL
        ),
    }
    out["candidate"] = candidate(out["gain"])
    return out


def run(df: pl.DataFrame, processed: Path, boots: int = be.BOOTS, seed: int = SEED) -> dict[str, Any]:
    if df.height and int(df["t_ms"].to_numpy().max()) >= be.DEV_END_MS:
        raise ValueError("the features reach into the holdout")
    res: dict[str, Any] = {
        "config": {
            "xgboost": xgb.__version__,
            "depths": list(DEPTHS),
            "eta": ETA,
            "max_rounds": MAX_ROUNDS,
            "patience": PATIENCE,
            "min_child_weight": MIN_CHILD_WEIGHT,
            "leaf_l2": LEAF_L2,
            "validation_share": VALIDATION_SHARE,
            "threads": THREADS,
            "seed": seed,
            "boots": boots,
            "level": LEVEL,
            "min_gain": MIN_GAIN,
        },
        "drawdown": {},
        "direction": {},
    }
    k = 0
    for bar in be.BARS:
        for days, fall in be.CELLS:
            res["drawdown"][f"{bar} {days}d {fall:.0%}"] = drawdown_cell(
                df, bar, days, fall, boots, seed + 10 * k
            )
            k += 1
    for bar in be.BARS:
        for days in bt.DIRECTION_DAYS:
            res["direction"][f"{bar} {days}d"] = direction_cell(
                df, processed, bar, days, boots, seed + 10 * k
            )
            k += 1
    res["candidates"] = [
        f"{kind} {key}"
        for kind in ("drawdown", "direction")
        for key, c in res[kind].items()
        if c.get("candidate", False)
    ]
    return res


def compact(res: dict[str, Any]) -> str:
    lines = [f"xgboost {res['config']['xgboost']}, level {res['config']['level']:.4f}"]
    for kind in ("drawdown", "direction"):
        lines.append(f"## {kind}: log loss of stats / both / framework (boosted), linear stats; gain of both")
        for key, c in res[kind].items():
            if "models" not in c:
                lines.append(f"{key:>12}  no decisions")
                continue
            m, g = c["models"], c["gain"]
            depths = sorted({v["depth"] for ch in c["chosen"].values() for v in ch.values()})
            extra = ""
            if kind == "direction":
                extra = (
                    f"  acc {m['stats']['accuracy']:.1%}/{m['both']['accuracy']:.1%}"
                    f"  sign BA {m['stats']['sign_balanced_accuracy']:.1%}"
                    f"/{m['both']['sign_balanced_accuracy']:.1%}"
                )
            lines.append(
                f"{key:>12}  n {c['decisions']}  {m['stats']['log_loss']:.4f} / {m['both']['log_loss']:.4f}"
                f" / {m['framework']['log_loss']:.4f}  lin {c['stats_linear']['log_loss']:.4f}"
                f"  gain {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]  depths {depths}"
                f"  candidate {c['candidate']}{extra}"
            )
    lines.append(f"candidates: {res['candidates'] or 'none'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Boosted trees on the framework, Binance B-001 (2020-2025).")
    p.add_argument("features")
    p.add_argument("processed")
    p.add_argument("--boots", type=int, default=be.BOOTS)
    p.add_argument("--out")
    a = p.parse_args(argv)
    res = run(pl.read_parquet(a.features), Path(a.processed), a.boots)
    if a.out:
        path = Path(a.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=1) + "\n")
    print(compact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
