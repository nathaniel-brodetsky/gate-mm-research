"""Does more multifractal structure mean a better call of direction? (asked for on 2026-12-04)

The framework's features cannot see direction: they do not change when a window's returns change sign.
h(2), the Hurst exponent, can say whether a move tends to go on (h > 0.5) or to turn (h < 0.5), but
only together with the sign of the move. The owner's hypothesis: the further h(2) is from 0.5 (the
more structure), the better that call.

Rule: "up" when sign(trend) * (h(2) - 0.5) > 0, where the trend is the window's gap of the last log
close to its mean log close (b_ma_gap) and h(2) comes from the same window (f_h_q+2). Decisions split
into three groups by |h(2) - 0.5|, cut at its terciles over the earlier years (walk-forward by year).
In each group: the balanced accuracy (the mean of the hit rates on up and on down moves: 50% for any
call blind to the future, however lopsided the years) of the rule, of plain momentum (sign of the
trend) and of plain reversal; the AUC of the score sign(trend) * (h(2) - 0.5). On all decisions, and
on the large moves only (the outer terciles of each symbol's earlier returns).

Candidate (written before the run): in a cell, the most-structure group's balanced accuracy has its
1 - 0.05/7 interval above 50% and above the least-structure group's, and the rule beats both plain
momentum and plain reversal there. A candidate is tested on 2026 before it counts.

Usage:
    python -m mmlab.mftda.binance_hurst data/interim/mftda_B001_features.parquet data/processed/B001_1h \
        --out results/mftda/binance_hurst.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from mmlab.mftda import binance_explore as be
from mmlab.mftda import binance_targets as bt
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
Ints = NDArray[np.int64]
B = NDArray[np.bool_]

H2_COL = be.FRAME_COLS.index("f_h_q+2")
GAP_COL = be.BASE_COLS.index("b_ma_gap")
RULES = ("hurst", "momentum", "reversal")
GROUPS = ("least", "middle", "most")
SEED = 20261209


def balanced_accuracy(pred_up: B, up: B) -> float:
    """Mean of the hit rate on up moves and on down moves (NaN without both)."""
    if not up.any() or up.all():
        return float("nan")
    return 0.5 * (float(np.mean(pred_up[up])) + float(np.mean(~pred_up[~up])))


def calls(gap: F, h2: F) -> dict[str, B]:
    s = np.sign(gap) * (h2 - 0.5)
    return {"hurst": s > 0, "momentum": gap > 0, "reversal": gap < 0}


def groups(t: Ints, structure: F, days: int, years: Sequence[int] = be.TEST_YEARS) -> Ints:
    """0, 1, 2 by the earlier years' terciles of |h(2) - 0.5| (test years only; -1 elsewhere)."""
    g = np.full(len(t), -1, dtype=np.int64)
    for year in years:
        lo, hi = be.year_start_ms(year), be.year_start_ms(year + 1)
        train = t + days * be.DAY_MS <= lo
        test = (t >= lo) & (t < hi)
        if train.sum() < 30 or not test.any():
            continue
        q1, q2 = np.quantile(structure[train], [1 / 3, 2 / 3])
        g[test] = np.where(structure[test] <= q1, 0, np.where(structure[test] <= q2, 1, 2))
    return g


def large_moves(t: Ints, sym: Ints, r: F, days: int, years: Sequence[int] = be.TEST_YEARS) -> B:
    """Decisions whose return falls in the outer terciles of the symbol's earlier returns."""
    out = np.zeros(len(t), dtype=bool)
    for year in years:
        lo, hi = be.year_start_ms(year), be.year_start_ms(year + 1)
        y = bt.terciles(r, sym, t + days * be.DAY_MS <= lo)
        test = (t >= lo) & (t < hi)
        out[test] = y[test] != 1
    return out


def bootstrap_ba(
    pred: dict[str, B], up: B, grp: Ints, months: Ints, boots: int, seed: int, level: float = be.LEVEL
) -> dict[str, Any]:
    """Balanced accuracies by group and rule, with month-bootstrap intervals for the rule's groups and
    for the differences the candidate needs."""
    uniq = np.unique(months)
    idx = [np.flatnonzero(months == m) for m in uniq]

    def stats(sel: Ints) -> dict[str, float]:
        o: dict[str, float] = {}
        for gi, gname in enumerate(GROUPS):
            m = sel[grp[sel] == gi]
            for rule in RULES:
                o[f"{gname}/{rule}"] = balanced_accuracy(pred[rule][m], up[m])
        o["most-least"] = o["most/hurst"] - o["least/hurst"]
        o["most: hurst-momentum"] = o["most/hurst"] - o["most/momentum"]
        o["most: hurst-reversal"] = o["most/hurst"] - o["most/reversal"]
        return o

    point = stats(np.arange(len(up)))
    rng = np.random.default_rng(seed)
    keys = [f"{g}/hurst" for g in GROUPS] + ["most-least", "most: hurst-momentum", "most: hurst-reversal"]
    draws = {k: np.empty(boots) for k in keys}
    for b in range(boots):
        sel = np.concatenate([idx[i] for i in rng.integers(0, len(uniq), len(uniq))])
        s = stats(sel)
        for k in keys:
            draws[k][b] = s[k]
    q = [(1 - level) / 2, 1 - (1 - level) / 2]
    out: dict[str, Any] = {"point": point}
    for k in keys:
        lo, hi = np.nanquantile(draws[k], q)
        out[k] = {"value": point[k], "lo": float(lo), "hi": float(hi)}
    return out


def candidate(b: dict[str, Any]) -> bool:
    return bool(
        b["most/hurst"]["lo"] > 0.5
        and b["most-least"]["lo"] > 0
        and b["most: hurst-momentum"]["lo"] > 0
        and b["most: hurst-reversal"]["lo"] > 0
    )


def cell(df: pl.DataFrame, processed: Path, bar: str, days: int, boots: int, seed: int) -> dict[str, Any]:
    t, sym, xb, xf, r = bt.direction_rows(df, processed, bar, days)
    out: dict[str, Any] = {}
    if not len(t):
        return {"all": {"decisions": 0}, "large": {"decisions": 0}}
    h2, gap = xf[:, H2_COL], xb[:, GAP_COL]
    grp = groups(t, np.abs(h2 - 0.5), days)
    big = large_moves(t, sym, r, days)
    pred = calls(gap, h2)
    score = np.sign(gap) * (h2 - 0.5)
    for k, (name, subset) in enumerate((("all", grp >= 0), ("large", (grp >= 0) & big))):
        m = subset & (r != 0)
        up = r[m] > 0
        res: dict[str, Any] = {
            "decisions": int(m.sum()),
            "up_share": float(np.mean(up)) if m.any() else float("nan"),
        }
        if m.sum() < 30:
            out[name] = res
            continue
        g = grp[m]
        res["groups"] = {
            gname: {
                "decisions": int((g == gi).sum()),
                "median_abs_h_minus_half": float(np.median(np.abs(h2[m][g == gi] - 0.5)))
                if (g == gi).any()
                else 0.0,
                "auc_score": auc(score[m][g == gi], up[g == gi].astype(np.int64))
                if (g == gi).any()
                else float("nan"),
            }
            for gi, gname in enumerate(GROUPS)
        }
        b = bootstrap_ba({k2: v[m] for k2, v in pred.items()}, up, g, be.month_of(t[m]), boots, seed + k)
        res["balanced_accuracy"] = b
        res["candidate"] = candidate(b)
        out[name] = res
    return out


def run(df: pl.DataFrame, processed: Path, boots: int = be.BOOTS, seed: int = SEED) -> dict[str, Any]:
    if df.height and int(df["t_ms"].to_numpy().max()) >= be.DEV_END_MS:
        raise ValueError("the features reach into the holdout")
    res: dict[str, Any] = {"cells": {}}
    for bar in be.BARS:
        for days in bt.DIRECTION_DAYS:
            res["cells"][f"{bar} {days}d"] = cell(df, processed, bar, days, boots, seed)
    return res


def compact(res: dict[str, Any]) -> str:
    lines = ["h(2) structure and direction: balanced accuracy (50% = blind) of"]
    lines.append("'up when sign(trend) * (h(2) - 0.5) > 0'")
    lines.append("by tercile of |h(2) - 0.5| (least / middle / most structure); intervals 99.29% over months")
    for key, c in res["cells"].items():
        for name in ("all", "large"):
            r = c[name]
            if "balanced_accuracy" not in r:
                lines.append(f"{key} {name}: {r['decisions']} decisions, too few")
                continue
            b = r["balanced_accuracy"]
            p = b["point"]
            lines.append(f"{key}, {name} moves: n {r['decisions']}, up {r['up_share']:.1%}")
            for gname in GROUPS:
                gi = r["groups"][gname]
                h = b[f"{gname}/hurst"]
                lines.append(
                    f"  {gname:<6} |h-0.5| {gi['median_abs_h_minus_half']:.3f}  hurst {h['value']:.2%} "
                    f"[{h['lo']:.2%}, {h['hi']:.2%}]  momentum {p[f'{gname}/momentum']:.2%}  "
                    f"reversal {p[f'{gname}/reversal']:.2%}  AUC {gi['auc_score']:.3f}"
                )
            d = b["most-least"]
            diff = f"{d['value']:+.2%} [{d['lo']:+.2%}, {d['hi']:+.2%}]"
            lines.append(f"  most - least {diff}; candidate: {r['candidate']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="h(2) structure and direction on Binance B-001 (2020-2025).")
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
