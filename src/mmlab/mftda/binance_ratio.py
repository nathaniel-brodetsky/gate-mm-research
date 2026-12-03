"""The ratio of persistence entropy to multifractality on Binance B-001, development years only.

Asked for on 2026-12-03, after targets 2-7 were explored: E(D) / Delta alpha, the H1 persistence
entropy of the window (eq. 1.7 of the 2025 description) over the width of its singularity spectrum.
Both are in the feature cache, so nothing is recomputed. Models use log(E / Delta alpha) (the same
order as the ratio, without its long tail); windows where either is not positive are dropped and
counted. An exploration: anything it finds has to be registered and tested on 2026.

- `ratio`: (1) the ratio's quantiles and rank correlation with EWMA volatility; (2) drawdown risk,
  the six cells of target 2; (3) the three classes of target 7, split into a sign part (among the
  decisions whose return fell in the up or down class: does the model rank up above down, against 50%)
  and a size part (AUC of P(up) + P(down) for the extreme classes against the middle one).
  Models: a constant forecast, the ratio alone, the 13 statistics with and without the ratio, the 16
  framework features with and without it; each at its best ridge of 0.001, 0.1, 1, 10; walk-forward
  by year; differences with the month bootstrap at 99.29%.

- `--variant entropy`, asked for next ("Delta alpha takes it all: give entropy more weight"): log E
  alone (entropy at full weight) and log E with log Delta alpha as two columns, which lets the model
  pick a log E - b log Delta alpha, i.e. E^a / Delta alpha^b at the weights that fit the earlier years
  best; alone and added to the statistics.

Usage:
    python -m mmlab.mftda.binance_ratio data/interim/mftda_B001_features.parquet data/processed/B001_1h \
        --out results/mftda/binance_ratio.json
    python -m mmlab.mftda.binance_ratio data/interim/mftda_B001_features.parquet data/processed/B001_1h \
        --variant entropy --out results/mftda/binance_entropy.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import spearmanr

from mmlab.mftda import binance_explore as be
from mmlab.mftda import binance_targets as bt
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
Ints = NDArray[np.int64]

E_COL = be.FRAME_COLS.index("f_h1_entropy")
DA_COL = be.FRAME_COLS.index("f_delta_alpha")
VOL_COL = be.BASE_COLS.index("b_ewma_vol")
MODELS = ("ratio", "stats", "stats+ratio", "framework", "framework+ratio")
PAIRS = (("ratio", "constant"), ("stats+ratio", "stats"), ("framework+ratio", "framework"))
# `--variant entropy` (asked for next): entropy alone, and log E with log Delta alpha as two columns, so
# the model weighs them itself (a log E - b log Delta alpha: the ratio E^a / Delta alpha^b at the best a, b).
ENTROPY_MODELS = ("entropy", "pair", "stats", "stats+entropy", "stats+pair")
ENTROPY_PAIRS = (
    ("entropy", "constant"),
    ("pair", "constant"),
    ("stats+entropy", "stats"),
    ("stats+pair", "stats"),
)
VARIANTS = {"ratio": (MODELS, PAIRS), "entropy": (ENTROPY_MODELS, ENTROPY_PAIRS)}


def log_ratio(xf: F) -> F:
    """log(E / Delta alpha) per row; NaN where either is not positive."""
    e, d = xf[:, E_COL], xf[:, DA_COL]
    ok = (e > 0) & (d > 0)
    out = np.full(len(xf), np.nan)
    out[ok] = np.log(e[ok] / d[ok])
    return out


def designs(xb: F, xf: F, lr: F, variant: str = "ratio") -> dict[str, F]:
    if variant == "entropy":
        e = np.log(xf[:, E_COL])[:, None]
        pair = np.hstack([e, np.log(xf[:, DA_COL])[:, None]])
        return {
            "entropy": e,
            "pair": pair,
            "stats": xb,
            "stats+entropy": np.hstack([xb, e]),
            "stats+pair": np.hstack([xb, pair]),
        }
    c = lr[:, None]
    return {
        "ratio": c,
        "stats": xb,
        "stats+ratio": np.hstack([xb, c]),
        "framework": xf,
        "framework+ratio": np.hstack([xf, c]),
    }


def alone(xf: F, lr: F, variant: str) -> F:
    """The single score judged without a model: log(E / Delta alpha), or log E."""
    return np.log(xf[:, E_COL]) if variant == "entropy" else lr


def diagnostics(df: pl.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bar in be.BARS:
        sub = df.filter(pl.col("bar") == bar)
        xf = sub.select(be.FRAME_COLS).to_numpy()
        vol = sub.select(be.BASE_COLS).to_numpy()[:, VOL_COL]
        lr = log_ratio(xf)
        ok = np.isfinite(lr) & np.isfinite(vol)
        r = np.exp(lr[ok])
        out[bar] = {
            "windows": int(ok.sum()),
            "dropped": int((~np.isfinite(lr)).sum()),
            "ratio_quantiles": {str(q): float(np.quantile(r, q)) for q in (0.1, 0.5, 0.9)}
            if ok.any()
            else {},
            "spearman_with_vol": float(spearmanr(r, vol[ok])[0]) if ok.sum() > 10 else math.nan,
            "spearman_with_delta_alpha": float(spearmanr(r, xf[ok, DA_COL])[0])
            if ok.sum() > 10
            else math.nan,
            "spearman_with_entropy": float(spearmanr(r, xf[ok, E_COL])[0]) if ok.sum() > 10 else math.nan,
        }
    return out


def _best(losses: dict[tuple[str, float], F], m: str) -> float:
    return min(be.L2_GRID, key=lambda l2: float(np.mean(losses[m, l2])))


def drawdown_cell(
    df: pl.DataFrame, bar: str, days: int, fall: float, boots: int, seed: int, variant: str = "ratio"
) -> dict[str, Any]:
    t, y, xb, xf, _ = be.cell_data(df, bar, days, fall)
    lr = log_ratio(xf)
    ok = np.isfinite(lr)
    t, y, xb, xf, lr = t[ok], y[ok], xb[ok], xf[ok], lr[ok]
    sets = designs(xb, xf, lr, variant)
    pairs = VARIANTS[variant][1]
    probs: dict[tuple[str, float], F] = {}
    keep = np.ones(len(t), dtype=bool)
    for m, x in sets.items():
        for l2 in be.L2_GRID:
            probs[m, l2], mask = be.walk_forward(t, x, y, days, l2=l2)
            keep &= mask
    const, mask = be.walk_forward(t, np.empty((len(t), 0)), y, days)
    keep &= mask
    out: dict[str, Any] = {"decisions": int(keep.sum()), "dropped_ratio": int((~ok).sum())}
    if not keep.any():
        return out
    yk, mk = y[keep], be.month_of(t[keep])
    loss = {k: be._losses(p[keep], yk)[0] for k, p in probs.items()}
    best = {m: _best(loss, m) for m in sets}
    ll = {m: loss[m, best[m]] for m in sets}
    ll["constant"] = be._losses(const[keep], yk)[0]
    out["log_loss"] = {m: float(np.mean(v)) for m, v in ll.items()}
    out["auc"] = {m: auc(probs[m, best[m]][keep], yk) for m in sets}
    out["best_ridge"] = best
    out["alone_auc"] = auc(alone(xf, lr, variant)[keep], yk)  # the raw score, no model
    for k, (a, b) in enumerate(pairs):
        out[f"{a}_over_{b}"] = be.month_bootstrap(ll[b] - ll[a], mk, boots, seed + k)
    return out


def split_scores(p: F, y: Ints) -> tuple[F, F, float]:
    """Sign hits among the extreme classes (P(up) > P(down) when up), their mask, and the size AUC."""
    ext = y != 1
    sign = (p[:, 2] > p[:, 0]).astype(np.int64) * 2  # 2 = up, 0 = down
    hit = (sign == y).astype(np.float64)
    return hit, ext, auc(p[:, 0] + p[:, 2], ext.astype(np.int64))


def direction_cell(
    df: pl.DataFrame, processed: Path, bar: str, days: int, boots: int, seed: int, variant: str = "ratio"
) -> dict[str, Any]:
    t, sym, xb, xf, r = bt.direction_rows(df, processed, bar, days)
    lr = log_ratio(xf)
    ok = np.isfinite(lr)
    t, sym, xb, xf, r, lr = t[ok], sym[ok], xb[ok], xf[ok], r[ok], lr[ok]
    sets = designs(xb, xf, lr, variant)
    model_pairs = [(a, b) for a, b in VARIANTS[variant][1] if b != "constant"]
    probs: dict[tuple[str, float], F] = {}
    labels = np.empty(0, dtype=np.int64)
    for m, x in sets.items():
        for l2 in be.L2_GRID:
            probs[m, l2], labels = bt.walk_forward_direction(t, sym, x, r, days, l2)
    keep = labels >= 0
    for v in probs.values():
        keep &= np.isfinite(v).all(1)
    out: dict[str, Any] = {"decisions": int(keep.sum()), "dropped_ratio": int((~ok).sum())}
    if not keep.any():
        return out
    y, mk = labels[keep], be.month_of(t[keep])
    by = {k: bt._direction_scores(p[keep], y) for k, p in probs.items()}
    best = {m: bt._best_l2(by, m) for m in sets}
    out["best_ridge"] = best
    out["class_shares"] = np.bincount(y, minlength=3).tolist()
    res: dict[str, Any] = {}
    hits: dict[str, F] = {}
    ext = y != 1
    for m in sets:
        p = probs[m, best[m]][keep]
        acc, ll = by[m, best[m]]
        hit, _, size_auc = split_scores(p, y)
        hits[m] = hit
        res[m] = {
            "accuracy": float(np.mean(acc)),
            "log_loss": float(np.mean(ll)),
            "sign_accuracy": float(np.mean(hit[ext])),
            "size_auc": size_auc,
        }
    out["models"] = res
    for k, m in enumerate(sets):
        out[f"{m}_sign_over_half"] = be.month_bootstrap(hits[m][ext] - 0.5, mk[ext], boots, seed + k)
    for k, (a, b) in enumerate(model_pairs):
        acc_a, acc_b = by[a, best[a]][0], by[b, best[b]][0]
        out[f"{a}_minus_{b}_accuracy"] = be.month_bootstrap(acc_a - acc_b, mk, boots, seed + 10 + k)
        out[f"{a}_minus_{b}_sign"] = be.month_bootstrap(
            hits[a][ext] - hits[b][ext], mk[ext], boots, seed + 20 + k
        )
    return out


def run(
    df: pl.DataFrame, processed: Path, boots: int = be.BOOTS, seed: int = 20261208, variant: str = "ratio"
) -> dict[str, Any]:
    if df.height and int(df["t_ms"].to_numpy().max()) >= be.DEV_END_MS:
        raise ValueError("the features reach into the holdout")
    res: dict[str, Any] = {
        "variant": variant,
        "ridges": list(be.L2_GRID),
        "diagnostics": diagnostics(df),
        "drawdown": {},
        "direction": {},
    }
    for bar in be.BARS:
        for days, fall in be.CELLS:
            key = f"{bar} {days}d {fall:.0%}"
            res["drawdown"][key] = drawdown_cell(df, bar, days, fall, boots, seed, variant)
        for days in bt.DIRECTION_DAYS:
            res["direction"][f"{bar} {days}d"] = direction_cell(
                df, processed, bar, days, boots, seed, variant
            )
    return res


def compact(res: dict[str, Any]) -> str:
    def iv(g: dict[str, float], fmt: str = "{:+.4f}") -> str:
        return f"{fmt.format(g['gain'])} [{fmt.format(g['lo'])}, {fmt.format(g['hi'])}]"

    variant = res.get("variant", "ratio")
    pairs = VARIANTS[variant][1]
    title = "log E(D) and log Delta alpha" if variant == "entropy" else "E(D) / Delta alpha"
    lines = [f"{title}, development years; each model at its best ridge; intervals 99.29%"]
    for bar, d in res["diagnostics"].items():
        q = " ".join(f"q{float(k) * 100:g} {v:.2f}" for k, v in d["ratio_quantiles"].items())
        lines.append(
            f"{bar} windows: ratio {q}; rho with vol {d['spearman_with_vol']:+.2f}, with Delta alpha "
            f"{d['spearman_with_delta_alpha']:+.2f}, with entropy {d['spearman_with_entropy']:+.2f}"
        )
    lines.append("drawdown risk: log loss (lower is better), AUC")
    for key, c in res["drawdown"].items():
        if not c.get("decisions"):
            lines.append(f"  {key}: no decisions")
            continue
        ll = "  ".join(f"{m} {v:.4f}" for m, v in c["log_loss"].items())
        lines.append(f"  {key}: n {c['decisions']}; {variant} alone AUC {c['alone_auc']:.3f}")
        lines.append(f"    {ll}")
        for a, b in pairs:
            lines.append(f"    {a} over {b}: {iv(c[f'{a}_over_{b}'])}")
    lines.append("direction, three classes: accuracy (chance 33.3%), sign among extremes (50%), size AUC")
    for key, c in res["direction"].items():
        if not c.get("decisions"):
            lines.append(f"  {key}: no decisions")
            continue
        lines.append(f"  {key}: n {c['decisions']}, classes {c['class_shares']}")
        for m, r in c["models"].items():
            sign = iv(c[f"{m}_sign_over_half"], "{:+.2%}")
            lines.append(
                f"    {m:<16} acc {r['accuracy']:.2%}  sign {r['sign_accuracy']:.2%} (over half {sign})  "
                f"size AUC {r['size_auc']:.3f}"
            )
        for a, b in [(a, b) for a, b in pairs if b != "constant"]:
            lines.append(
                f"    {a} - {b}: accuracy {iv(c[f'{a}_minus_{b}_accuracy'], '{:+.2%}')}, "
                f"sign {iv(c[f'{a}_minus_{b}_sign'], '{:+.2%}')}"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E(D) / Delta alpha on Binance B-001 (2020-2025).")
    p.add_argument("features")
    p.add_argument("processed")
    p.add_argument("--boots", type=int, default=be.BOOTS)
    p.add_argument("--variant", choices=tuple(VARIANTS), default="ratio")
    p.add_argument("--out")
    a = p.parse_args(argv)
    res = run(pl.read_parquet(a.features), Path(a.processed), a.boots, variant=a.variant)
    if a.out:
        path = Path(a.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=1) + "\n")
    print(compact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
