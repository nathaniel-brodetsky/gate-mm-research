"""The full Gate order book, step 3: the development test (docs/gatebook-plan.md).

For each of the 21 labels of step 2, baselines against baselines plus the topology of the book, on the
development rows of `gate_dataset` (BTC_USDT and ETH_USDT pooled, with a column for the market).

- Columns: 22 baselines (the 21 of step 2 and the market) and 29 topological features. A row lacking any
  column of a model, or its label, is left out of that cell.
- Walk-forward by calendar quarter, 2022-Q1 to 2023-Q3 (which ends on 2023-08-31). Each quarter is
  forecast by a model fitted on the rows whose label horizon ends before the quarter starts: multinomial
  ridge logistic regression on standardised columns (3 classes for the move of the mid, 2 otherwise), its
  penalty (0.001 to 10) chosen on the last fifth of the training rows.
- Gain: mean log-loss gain of baselines plus topology over baselines; interval from 2,000 resamples of
  whole UTC days at 1 - 0.05/21.
- Candidate: a gain of at least 0.005 nats with the interval above zero, and a model with topology whose
  log loss is below a constant forecast of the training class shares.
- Reported, not deciding: topology alone against the baselines; the gain of each group of topological
  features added alone (profile 16, alpha 6, top of the book 7); the gain by quarter and by market; the AUC
  of the binary cells; the smallest gain each cell could detect with 80% power.

Step 4 (`--twin`) tests the 13 candidates of step 3 against 36 baselines that also hold 14 plain
statistics of the top-of-book cloud. Step 5 (`--held-out`, H-007) tests the one candidate left,
`spread_60`, once on the held-out months, walk-forward from the development rows.

Usage:
    python -m mmlab.orderbook.gate_test --data data/interim/gatebook/dev.parquet \\
        --out results/gatebook/test.json --workers 8
    python -m mmlab.orderbook.gate_test --held-out --data data/interim/gatebook/dev_twin.parquet \\
        --hold data/interim/gatebook/hold_twin.parquet --out results/gatebook/heldout.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from mmlab.mftda import binance_explore as be
from mmlab.mftda import lab
from mmlab.mftda import networks as nw
from mmlab.mftda import orderbook as ob
from mmlab.orderbook import gate_dataset as gd
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
Ints = NDArray[np.int64]

BASELINES = (*gd.BASE, *gd.BASE_LONG, "eth")
TOPO = gd.TOPO
GROUPS = {"profile": TOPO[:16], "alpha": TOPO[16:22], "top": TOPO[22:]}
LABELS = (*gd.LABELS_SHORT, *gd.LABELS_LONG)
LEVEL = 1.0 - 0.05 / len(LABELS)
# step 4: the candidates of step 3 against baselines that include the plain statistics of the top-of-book
# cloud's own series
TWIN = gd.TWIN
CANDIDATES = (
    "dir_10",
    "fill_bid_10",
    "fill_ask_10",
    "vol_10",
    "spread_10",
    "dir_60",
    "fill_bid_60",
    "fill_ask_60",
    "spread_60",
    "fill_bid_300",
    "fill_ask_300",
    "vol_300",
    "spread_300",
)
LEVEL_TWIN = 1.0 - 0.05 / len(CANDIDATES)
SEED_TWIN = 20261228
# step 5: one hypothesis, one test on the held-out months
HYPOTHESIS = "H-007"
HELD_OUT_LABEL = "spread_60"
LEVEL_HOLD = 0.95
SEED_HOLD = 20261229
HELD_OUT = (
    ("2023-09", gd.DEV_END, datetime(2023, 10, 1, tzinfo=UTC)),
    ("2023-Q4", datetime(2023, 10, 1, tzinfo=UTC), datetime(2024, 1, 1, tzinfo=UTC)),
    ("2024-Q1", datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 4, 1, tzinfo=UTC)),
    ("2024-Q2", datetime(2024, 4, 1, tzinfo=UTC), datetime(2024, 7, 1, tzinfo=UTC)),
    ("2024-Q3", datetime(2024, 7, 1, tzinfo=UTC), datetime(2024, 10, 1, tzinfo=UTC)),
    ("2024-10", datetime(2024, 10, 1, tzinfo=UTC), gd.HOLD_END),
)
MIN_GAIN = 0.005
BOOTS = 2000
SEED = 20261227
DAY_MS = 86_400_000
QUARTERS = tuple(
    (
        f"{y}-Q{q}",
        datetime(y, 3 * q - 2, 1, tzinfo=UTC),
        datetime(y + (q == 4), (3 * q) % 12 + 1, 1, tzinfo=UTC),
    )
    for y, q in ((2022, 1), (2022, 2), (2022, 3), (2022, 4), (2023, 1), (2023, 2), (2023, 3))
)


def horizon_ms(label: str) -> int:
    return int(label.rsplit("_", 1)[1]) * 1000


def classes(label: str) -> int:
    return 3 if label.startswith("dir_") else 2


def model_columns(twin: bool = False) -> dict[str, tuple[str, ...]]:
    base = (*BASELINES, *TWIN) if twin else BASELINES
    cols: dict[str, tuple[str, ...]] = {"base": base, "both": (*base, *TOPO), "topo": TOPO}
    cols |= {f"base+{g}": (*base, *c) for g, c in GROUPS.items()}
    if twin:
        cols["base0"] = BASELINES  # the baselines of step 3, to show what the plain statistics add
    return cols


def fit_predict(xtr: F, ytr: Ints, ttr: Ints, xte: F, k: int, h_ms: int) -> F:
    """Class probabilities for the test rows; the penalty is the one with the lowest log loss on the last
    fifth of the training rows, fitted on the rows whose labels end before them."""
    cut = np.quantile(ttr, 1.0 - nw.INNER)
    inner_tr, inner_va = ttr + h_ms <= cut, ttr >= cut
    best = 1.0
    if len(np.unique(ytr[inner_tr])) == k and inner_va.any():
        losses = []
        for l2 in nw.L2_GRID:
            m = lab.fit_softmax(xtr[inner_tr], ytr[inner_tr], k, l2)
            losses.append(float(np.mean(lab.log_losses(lab.predict(m, xtr[inner_va]), ytr[inner_va]))))
        best = nw.L2_GRID[int(np.argmin(losses))]
    return lab.predict(lab.fit_softmax(xtr, ytr, k, best), xte)


Periods = Sequence[tuple[str, datetime, datetime]]


def cell(
    df: pl.DataFrame,
    label: str,
    boots: int,
    seed: int,
    twin: bool = False,
    level: float = LEVEL,
    periods: Periods = QUARTERS,
) -> dict[str, Any]:
    k, h_ms = classes(label), horizon_ms(label)
    cols = model_columns(twin)
    every = sorted({c for cs in cols.values() for c in cs})
    sub = df.select("t_ms", "market", *every, label).drop_nulls().drop_nans().sort("t_ms")
    dropped = df.height - sub.height
    t = sub["t_ms"].to_numpy().astype(np.int64)
    y = sub[label].to_numpy().astype(np.int64)
    probs = {m: np.full((len(t), k), np.nan) for m in (*cols, "constant")}
    for _, lo_dt, hi_dt in periods:
        lo, hi = int(lo_dt.timestamp() * 1000), int(hi_dt.timestamp() * 1000)
        test, train = (t >= lo) & (t < hi), t + h_ms <= lo
        if not test.any() or len(np.unique(y[train])) < k:
            continue
        for m, cs in cols.items():
            x = sub.select(cs).to_numpy()
            probs[m][test] = fit_predict(x[train], y[train], t[train], x[test], k, h_ms)
        shares = np.bincount(y[train], minlength=k) / train.sum()
        probs["constant"][test] = shares
    keep = np.isfinite(probs["base"][:, 0])
    if not keep.any():
        return {"label": label, "rows": 0, "candidate": False}
    tk, yk = t[keep], y[keep]
    loss = {m: lab.log_losses(p[keep], yk) for m, p in probs.items()}
    days = tk // DAY_MS
    d = loss["base"] - loss["both"]
    gain = be.month_bootstrap(d, days, boots, seed, level)
    beats = bool(loss["both"].mean() < loss["constant"].mean())
    quarters = np.full(len(tk), "", dtype=object)
    for name, lo_dt, hi_dt in periods:
        lo, hi = int(lo_dt.timestamp() * 1000), int(hi_dt.timestamp() * 1000)
        quarters[(tk >= lo) & (tk < hi)] = name
    markets = sub["market"].to_numpy()[keep]
    out: dict[str, Any] = {
        "label": label,
        "classes": k,
        "rows": len(tk),
        "dropped": int(dropped),
        "class_shares": [float(np.mean(yk == c)) for c in range(k)],
        "models": {m: {"log_loss": float(loss[m].mean())} for m in loss},
        "gain": gain,
        "detectable_gain": ob.detectable(gain, level),
        "beats_constant": beats,
        "topo_vs_base": be.month_bootstrap(loss["base"] - loss["topo"], days, boots, seed + 1, level),
        "gain_by_group": {g: float((loss["base"] - loss[f"base+{g}"]).mean()) for g in GROUPS},
        "gain_by_quarter": {
            q: float(d[quarters == q].mean()) for q, _, _ in periods if (quarters == q).any()
        },
        "gain_by_market": {m: float(d[markets == m].mean()) for m in sorted(set(markets))},
        "candidate": bool(gain["gain"] >= MIN_GAIN and gain["lo"] > 0 and beats),
    }
    if twin:
        out["twin_vs_base0"] = be.month_bootstrap(loss["base0"] - loss["base"], days, boots, seed + 2, level)
    if k == 2:
        for m in ("base", "both", "topo"):
            out["models"][m]["auc"] = auc(probs[m][keep][:, 1], yk)
    return out


def _cell(task: tuple[Any, ...]) -> dict[str, Any]:
    path, label, boots, seed = task[:4]
    twin = bool(task[4]) if len(task) > 4 else False
    df = pl.read_parquet(path).with_columns((pl.col("market") == "ETH_USDT").cast(pl.Float64).alias("eth"))
    df = df.filter(pl.col("t_ms") < int(gd.DEV_END.timestamp() * 1000))
    return cell(df, label, boots, seed, twin, LEVEL_TWIN if twin else LEVEL)


def run(
    path: Path,
    workers: int = 1,
    boots: int = BOOTS,
    labels: Sequence[str] | None = None,
    twin: bool = False,
) -> dict[str, Any]:
    labels = labels if labels is not None else (CANDIDATES if twin else LABELS)
    seed0 = SEED_TWIN if twin else SEED
    tasks = [(str(path), lab_, boots, seed0 + 10 * i, twin) for i, lab_ in enumerate(labels)]
    if workers <= 1:
        cells = [_cell(t) for t in tasks]
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            cells = list(ex.map(_cell, tasks, chunksize=1))
    return {
        "config": {
            "twin": twin,
            "twin_columns": list(TWIN) if twin else [],
            "baselines": list(BASELINES),
            "topology": list(TOPO),
            "groups": {g: list(c) for g, c in GROUPS.items()},
            "quarters": [q for q, _, _ in QUARTERS],
            "level": LEVEL_TWIN if twin else LEVEL,
            "min_gain": MIN_GAIN,
            "seed": seed0,
        },
        "cells": {c["label"]: c for c in cells},
        "candidates": [c["label"] for c in cells if c["candidate"]],
    }


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def held_out(dev: Path, hold: Path, boots: int = BOOTS) -> dict[str, Any]:
    """Step 5 (H-007): `spread_60` with the model of step 4, walk-forward over the held-out months. Each
    period is forecast by a model fitted on every earlier row (development and earlier held-out) whose
    label ends before the period starts. Confirmed: a mean gain over the held-out rows of at least
    MIN_GAIN with the interval at LEVEL_HOLD above zero."""
    label = HELD_OUT_LABEL
    need = [
        "t_ms",
        "market",
        label,
        *sorted({c for cs in model_columns(True).values() for c in cs} - {"eth"}),
    ]
    a = pl.read_parquet(dev, columns=need).filter(pl.col("t_ms") < _ms(gd.DEV_END))
    b = pl.read_parquet(hold, columns=need)
    b = b.filter((pl.col("t_ms") >= _ms(gd.DEV_END)) & (pl.col("t_ms") < _ms(gd.HOLD_END)))
    df = pl.concat([a, b], how="vertical").with_columns(
        (pl.col("market") == "ETH_USDT").cast(pl.Float64).alias("eth")
    )
    c = cell(df, label, boots, SEED_HOLD, twin=True, level=LEVEL_HOLD, periods=HELD_OUT)
    c.pop("candidate", None)
    g = c.get("gain")
    c["confirmed"] = bool(g is not None and g["gain"] >= MIN_GAIN and g["lo"] > 0)
    return {
        "config": {
            "hypothesis": HYPOTHESIS,
            "label": label,
            "baselines": [*BASELINES, *TWIN],
            "topology": list(TOPO),
            "periods": [[n, lo.isoformat(), hi.isoformat()] for n, lo, hi in HELD_OUT],
            "level": LEVEL_HOLD,
            "min_gain": MIN_GAIN,
            "boots": boots,
            "seed": SEED_HOLD,
        },
        "rows_read": {"development": a.height, "held_out": b.height},
        "cell": c,
    }


def compact_held_out(res: dict[str, Any]) -> str:
    c = res["cell"]
    if not c.get("rows"):
        return f"{res['config']['hypothesis']} {res['config']['label']}: no held-out rows, not confirmed"
    g, m = c["gain"], c["models"]
    lines = [
        f"{res['config']['hypothesis']} {res['config']['label']}: held-out rows {c['rows']}"
        f" (read: development {res['rows_read']['development']}, held-out {res['rows_read']['held_out']})",
        f"  gain {g['gain']:+.5f} [{g['lo']:+.5f}, {g['hi']:+.5f}] at {res['config']['level']:.2f}"
        f"  det {c['detectable_gain']:.5f}",
        f"  log loss: constant {m['constant']['log_loss']:.4f} base {m['base']['log_loss']:.4f}"
        f" both {m['both']['log_loss']:.4f}  auc {m['base']['auc']:.3f}/{m['both']['auc']:.3f}"
        f"/{m['topo']['auc']:.3f}",
        f"  plain statistics over step 3's baselines {c['twin_vs_base0']['gain']:+.5f}",
        "  periods " + ", ".join(f"{k} {v:+.5f}" for k, v in c["gain_by_quarter"].items()),
        "  groups "
        + ", ".join(f"{k} {v:+.5f}" for k, v in c["gain_by_group"].items())
        + " | markets "
        + ", ".join(f"{k[:3]} {v:+.5f}" for k, v in c["gain_by_market"].items()),
        f"{res['config']['hypothesis']}: {'CONFIRMED' if c['confirmed'] else 'not confirmed'}",
    ]
    return "\n".join(lines)


def compact(res: dict[str, Any]) -> str:
    lines = []
    for name, c in res["cells"].items():
        if not c["rows"]:
            lines.append(f"{name}: no rows")
            continue
        g, m = c["gain"], c["models"]
        a = (
            f"  auc {m['base']['auc']:.3f}/{m['both']['auc']:.3f}/{m['topo']['auc']:.3f}"
            if "auc" in m["base"]
            else ""
        )
        lines.append(
            f"{name:<14} n {c['rows']:>6}  gain {g['gain']:+.5f} [{g['lo']:+.5f}, {g['hi']:+.5f}]"
            f"  det {c['detectable_gain']:.5f}  topo-base {c['topo_vs_base']['gain']:+.4f}"
            f"  const {m['constant']['log_loss']:.4f} base {m['base']['log_loss']:.4f}{a}"
        )
        if "twin_vs_base0" in c:
            lines.append(f"     plain statistics over step 3's baselines {c['twin_vs_base0']['gain']:+.5f}")
        lines.append(
            "     groups "
            + ", ".join(f"{k} {v:+.5f}" for k, v in c["gain_by_group"].items())
            + " | markets "
            + ", ".join(f"{k[:3]} {v:+.5f}" for k, v in c["gain_by_market"].items())
        )
    lines.append(f"candidates: {', '.join(res['candidates']) or 'none'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="The full Gate order book, step 3: the development test.")
    p.add_argument("--data", required=True, help="data/interim/gatebook/dev.parquet")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--boots", type=int, default=BOOTS)
    p.add_argument(
        "--twin", action="store_true", help="step 4: the candidates against baselines with plain statistics"
    )
    p.add_argument("--held-out", action="store_true", help="step 5: H-007 on the held-out months, once")
    p.add_argument("--hold", help="data/interim/gatebook/hold_twin.parquet (with --held-out)")
    a = p.parse_args(argv)
    if a.held_out:
        if not a.hold:
            p.error("--held-out needs --hold")
        res = held_out(Path(a.data), Path(a.hold), a.boots)
        text = compact_held_out(res)
    else:
        res = run(Path(a.data), a.workers, a.boots, twin=a.twin)
        text = compact(res)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
