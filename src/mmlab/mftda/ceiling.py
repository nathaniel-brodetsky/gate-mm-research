"""The ceiling of window geometry: flexible learners on the raw window (docs/ceiling-plan.md).

Topology, fractal measures and Takens embeddings are fixed functions of a window. If learners that may
use any function of the window find nothing in it beyond plain statistics, a geometric description of it is
not worth further tests on these data.

Rows are the decisions of the Takens track: every 00:00 UTC of 2020-2025 at which a contract of B-001
(without EOS) has its 256 previous hours, six hourly series each (`takens.SERIES`). Each row carries the 37
baselines of `takens.baselines` on the raw window, which hold every series' level and scale, and the window
itself with each series standardised, which holds the rest.

Two families, each compared with its own learner on the baselines alone:
- ridge: ridge logistic regression on the baselines plus ROCKET features of the window (Dempster, Petitjean
  and Webb, 2020): 2,000 random dilated convolution kernels over 1 to 6 of the series, each giving the share
  of positive values and the maximum of its output;
- trees: boosted trees (`binance_boost.fit`: depth 2-4 and rounds chosen on the last fifth of the training
  decisions) on the baselines plus the 1,536 standardised values of the window.

Target, walk-forward and test as in step 2 of the Takens track: each contract's own fall of 5% within a day,
10% and 20% within 7 days; walk-forward by year 2021-2025; gain = mean log-loss gain of the window model
over its family's baseline model, interval from resampling whole months at 1 - 0.05/6. A cell of a family is
a candidate if its gain is at least 0.005 nats with the interval above zero and the window model has a
lower log loss than a constant forecast of the training base rate.

Usage:
    python -m mmlab.mftda.ceiling run data/processed/B001_1h --out results/ceiling/forecast.json \
        --work data/interim/ceiling --workers 24 --fit-workers 4
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmlab.mftda import binance_boost as bb
from mmlab.mftda import binance_explore as be
from mmlab.mftda import lab
from mmlab.mftda import networks as nw
from mmlab.mftda import orderbook as ob
from mmlab.mftda import takens as tk
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
F32 = NDArray[np.float32]
Ints = NDArray[np.int64]

NODES = tk.NODES
SERIES = tk.SERIES
WINDOW = tk.WINDOW
CELLS = nw.CELLS
TEST_YEARS = nw.TEST_YEARS
FAMILIES = ("ridge", "trees")
MODELS = ("ridge_base", "ridge_window", "trees_base", "trees_window")
LEVEL = 1.0 - 0.05 / (len(FAMILIES) * len(CELLS))
MIN_GAIN = 0.005
KERNELS = 2000
LENGTHS = (7, 9, 11)
BOOTS = 2000
SEED = 20261224


# ---------------------------------------------------------------- rows


def _contract(task: tuple[str, str]) -> dict[str, Any]:
    path, symbol = task
    t, x = tk.hourly(Path(path), tk.TEST_END_MS)
    ks = tk.decisions(t, x, tk.TEST_END_MS)
    ks = ks[t[ks] >= be.year_start_ms(tk.FIRST_YEAR)] if len(ks) else ks
    keep, base, win = [], [], []
    for k in ks:
        w = x[k - WINDOW : k]
        zs = [tk.standardise(w[:, j]) for j in range(len(SERIES))]
        if any(z is None for z in zs):
            continue
        keep.append(int(k))
        base.append(tk.baselines(w))
        win.append(np.stack([z for z in zs if z is not None]))
    labels = np.array(
        [[nw.labels(x[:, 0], k, days, fall) for days, fall in CELLS] for k in keep], dtype=np.float64
    ).reshape(len(keep), len(CELLS))
    return {
        "symbol": symbol,
        "t_ms": np.array([int(t[k]) for k in keep], dtype=np.int64),
        "base": np.asarray(base, dtype=np.float64).reshape(len(keep), len(tk.base_columns())),
        "window": np.asarray(win, dtype=np.float32).reshape(len(keep), len(SERIES), WINDOW),
        "labels": labels,
        "skipped": int(len(ks) - len(keep)),
    }


def rows(processed: Path, nodes: Sequence[str] = NODES, workers: int = 1) -> dict[str, Any]:
    """All rows, in order of time and then contract."""
    parts = _map(_contract, [(str(processed / f"{s}.parquet"), s) for s in nodes], workers)
    sym = np.concatenate([np.full(len(p["t_ms"]), p["symbol"]) for p in parts])
    t = np.concatenate([p["t_ms"] for p in parts])
    order = np.lexsort((sym, t))
    return {
        "t_ms": t[order],
        "symbol": sym[order],
        "base": np.concatenate([p["base"] for p in parts])[order],
        "window": np.concatenate([p["window"] for p in parts])[order],
        "labels": np.concatenate([p["labels"] for p in parts])[order],
        "by_contract": {p["symbol"]: len(p["t_ms"]) for p in parts},
        "skipped": {p["symbol"]: p["skipped"] for p in parts},
    }


# ---------------------------------------------------------------- ROCKET


def kernels(
    n: int, channels: int = len(SERIES), length: int = WINDOW, seed: int = SEED
) -> list[dict[str, Any]]:
    """Random kernels of ROCKET for multivariate series: length 7, 9 or 11; 1 to `channels` series;
    normal weights centred on their mean; bias uniform on (-1, 1); dilation 2^U(0, log2((T - 1) / (L - 1)))
    rounded down; zero padding on half of them."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        lk = int(rng.choice(LENGTHS))
        nc = int(2 ** rng.uniform(0, math.log2(channels + 1)))
        nc = min(max(nc, 1), channels)
        ch = np.sort(rng.choice(channels, nc, replace=False))
        w = rng.normal(0.0, 1.0, (nc, lk))
        w -= w.mean()
        dil = int(2 ** rng.uniform(0, math.log2((length - 1) / (lk - 1))))
        pad = ((lk - 1) * dil) // 2 if rng.integers(0, 2) == 1 else 0
        out.append(
            {"channels": ch, "weights": w, "bias": float(rng.uniform(-1, 1)), "dilation": dil, "padding": pad}
        )
    return out


def apply_kernel(z: F32, k: dict[str, Any]) -> tuple[F, F]:
    """Share of positive values and maximum of one kernel's output for each row of z (rows x channels x
    time)."""
    w, dil, pad = k["weights"], k["dilation"], k["padding"]
    x = z[:, k["channels"], :]
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad)))
    span = (w.shape[1] - 1) * dil
    n_out = x.shape[2] - span
    acc = np.full((x.shape[0], n_out), k["bias"], dtype=np.float32)
    for c in range(w.shape[0]):
        for j in range(w.shape[1]):
            acc += np.float32(w[c, j]) * x[:, c, j * dil : j * dil + n_out]
    return np.mean(acc > 0, axis=1, dtype=np.float64), acc.max(axis=1).astype(np.float64)


def _transform(task: tuple[str, int, int, int, int]) -> F:
    path, n, lo, hi, seed = task
    z = np.load(path, mmap_mode="r")
    ks = kernels(n, z.shape[1], z.shape[2], seed)[lo:hi]
    out = np.empty((z.shape[0], 2 * len(ks)))
    for i, k in enumerate(ks):
        out[:, 2 * i], out[:, 2 * i + 1] = apply_kernel(z, k)
    return out


def rocket(z_path: Path, n_kernels: int = KERNELS, workers: int = 1, seed: int = SEED) -> F:
    """ROCKET features of the saved windows: for kernel i, column 2i is the share of positive values and
    2i + 1 the maximum."""
    step = max(1, math.ceil(n_kernels / max(workers, 1)))
    tasks = [
        (str(z_path), n_kernels, lo, min(lo + step, n_kernels), seed) for lo in range(0, n_kernels, step)
    ]
    return np.concatenate(_map(_transform, tasks, workers), axis=1)


# ---------------------------------------------------------------- fits


def _fit(task: tuple[str, str, int, int, int, int]) -> tuple[str, int, int, F]:
    """Out-of-sample P(fall) of one model in one cell and one test year."""
    work, model, cell, days, year, seed = task
    t = np.load(Path(work) / "t_ms.npy")
    y_all = np.load(Path(work) / "labels.npy")[:, cell]
    ok = np.isfinite(y_all)
    lo, hi = be.year_start_ms(year), be.year_start_ms(year + 1)
    test = ok & (t >= lo) & (t < hi)
    train = ok & (t + days * be.DAY_MS <= lo)
    p = np.full(int(test.sum()), np.nan)
    y = np.nan_to_num(y_all).astype(np.int64)
    if not test.any() or len(np.unique(y[train])) < 2:
        return model, cell, year, p
    idx = np.flatnonzero(train | test)
    tr, te = train[idx], test[idx]
    x = matrix(Path(work), model, idx)
    if model.startswith("ridge"):
        p = nw.fit_predict(x[tr], y[idx][tr], t[idx][tr], x[te], days)[0]
    else:
        f = bb.fit(x[tr], y[idx][tr], t[idx][tr], days, 2, seed)
        if f is not None:
            p = bb.predict(f, x[te])
    return model, cell, year, p


def matrix(work: Path, model: str, idx: Ints) -> F:
    """The design of a model for the rows idx: baselines, plus ROCKET features (ridge) or the flattened
    standardised window (trees)."""
    base = np.load(work / "base.npy", mmap_mode="r")[idx]
    if model.endswith("base"):
        return np.asarray(base, dtype=np.float64)
    if model == "ridge_window":
        extra = np.load(work / "rocket.npy", mmap_mode="r")[idx]
    else:
        extra = np.load(work / "window.npy", mmap_mode="r")[idx].reshape(len(idx), -1)
    return np.column_stack([base, extra]).astype(np.float64)


def evaluate(t: Ints, labels: F, probs: dict[tuple[str, int], F], boots: int, seed: int) -> dict[str, Any]:
    """The cells of both families from the out-of-sample probabilities."""
    out: dict[str, Any] = {}
    for c, (days, fall) in enumerate(CELLS):
        name = nw.label_name(days, fall)
        y_all = labels[:, c]
        keep = np.isfinite(y_all) & np.all([np.isfinite(probs[(m, c)]) for m in MODELS], axis=0)
        if not keep.any():
            out[name] = {"decisions": 0}
            continue
        tk_, yk = t[keep], y_all[keep].astype(np.int64)
        const = np.full(len(tk_), np.nan)
        for year in TEST_YEARS:
            lo, hi = be.year_start_ms(year), be.year_start_ms(year + 1)
            train = np.isfinite(y_all) & (t + days * be.DAY_MS <= lo)
            const[(tk_ >= lo) & (tk_ < hi)] = float(np.mean(y_all[train])) if train.any() else np.nan
        loss = {
            m: lab.log_losses(np.column_stack([1 - probs[(m, c)][keep], probs[(m, c)][keep]]), yk)
            for m in MODELS
        }
        loss["constant"] = lab.log_losses(np.column_stack([1 - const, const]), yk)
        months, years = be.month_of(tk_), be.year_of(tk_)
        cell: dict[str, Any] = {
            "decisions": len(tk_),
            "events": int(yk.sum()),
            "base_rate": float(yk.mean()),
            "models": {
                m: {
                    "log_loss": float(loss[m].mean()),
                    "auc": auc(probs[(m, c)][keep], yk) if m != "constant" else 0.5,
                }
                for m in (*MODELS, "constant")
            },
        }
        for k, fam in enumerate(FAMILIES):
            d = loss[f"{fam}_base"] - loss[f"{fam}_window"]
            gain = be.month_bootstrap(d, months, boots, seed + 10 * c + k, LEVEL)
            beats = bool(loss[f"{fam}_window"].mean() < loss["constant"].mean())
            cell[fam] = {
                "gain": gain,
                "detectable_gain": ob.detectable(gain, LEVEL),
                "beats_constant": beats,
                "gain_by_year": {int(yr): float(d[years == yr].mean()) for yr in np.unique(years)},
                "candidate": bool(gain["gain"] >= MIN_GAIN and gain["lo"] > 0 and beats),
            }
        out[name] = cell
    return out


# ---------------------------------------------------------------- run


def _map(fn: Any, tasks: list[Any], workers: int) -> list[Any]:
    if workers <= 1:
        return [fn(task) for task in tasks]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(fn, tasks))


def run(
    processed: Path,
    work: Path,
    nodes: Sequence[str] = NODES,
    workers: int = 1,
    fit_workers: int = 1,
    boots: int = BOOTS,
    n_kernels: int = KERNELS,
) -> dict[str, Any]:
    r = rows(processed, nodes, workers)
    work.mkdir(parents=True, exist_ok=True)
    np.save(work / "t_ms.npy", r["t_ms"])
    np.save(work / "base.npy", r["base"])
    np.save(work / "window.npy", r["window"])
    np.save(work / "labels.npy", r["labels"])
    np.save(work / "rocket.npy", rocket(work / "window.npy", n_kernels, workers).astype(np.float32))
    tasks = [
        (str(work), m, c, days, year, SEED)
        for c, (days, _) in enumerate(CELLS)
        for year in TEST_YEARS
        for m in MODELS
    ]
    probs = {(m, c): np.full(len(r["t_ms"]), np.nan) for m in MODELS for c in range(len(CELLS))}
    t = r["t_ms"]
    for m, c, year, p in _map(_fit, tasks, fit_workers):
        ok = np.isfinite(r["labels"][:, c])
        test = ok & (t >= be.year_start_ms(year)) & (t < be.year_start_ms(year + 1))
        probs[(m, c)][test] = p
    cells = evaluate(t, r["labels"], probs, boots, SEED)
    candidates = [
        f"{n} {fam}" for n, v in cells.items() if v["decisions"] for fam in FAMILIES if v[fam]["candidate"]
    ]
    return {
        "config": {
            "nodes": list(nodes),
            "series": list(SERIES),
            "window_hours": WINDOW,
            "baselines": tk.base_columns(),
            "kernels": n_kernels,
            "cells": [list(c) for c in CELLS],
            "test_years": list(TEST_YEARS),
            "hours_before_ms": tk.TEST_END_MS,
            "level": LEVEL,
            "min_gain": MIN_GAIN,
            "seed": SEED,
        },
        "rows": len(t),
        "rows_by_contract": r["by_contract"],
        "skipped_constant": r["skipped"],
        "cells": cells,
        "candidates": candidates,
    }


def compact(res: dict[str, Any]) -> str:
    lines = [f"rows {res['rows']}: " + ", ".join(f"{s[:-4]} {n}" for s, n in res["rows_by_contract"].items())]
    for name, v in res["cells"].items():
        if not v["decisions"]:
            lines.append(f"{name}: no decisions")
            continue
        m = v["models"]
        lines.append(
            f"{name:<9} n {v['decisions']:>6} events {v['events']:>5} ({v['base_rate']:.3f})"
            f"  constant {m['constant']['log_loss']:.4f}"
        )
        for fam in FAMILIES:
            g = v[fam]["gain"]
            b, w = m[f"{fam}_base"], m[f"{fam}_window"]
            lines.append(
                f"    {fam:<5} base {b['log_loss']:.4f} (auc {b['auc']:.3f})  window {w['log_loss']:.4f}"
                f" (auc {w['auc']:.3f})  gain {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]"
                f"  detectable {v[fam]['detectable_gain']:.4f}"
            )
            lines.append(
                "          by year: " + ", ".join(f"{y} {d:+.4f}" for y, d in v[fam]["gain_by_year"].items())
            )
    lines.append(f"candidates: {', '.join(res['candidates']) or 'none'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Flexible learners on the raw window: the ceiling of geometry.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("processed", help="data/processed/B001_1h")
    s.add_argument("--out", required=True)
    s.add_argument("--work", required=True, help="folder for the row arrays, e.g. data/interim/ceiling")
    s.add_argument("--workers", type=int, default=1, help="processes for rows and ROCKET")
    s.add_argument("--fit-workers", type=int, default=1, help="processes for the fits")
    s.add_argument("--boots", type=int, default=BOOTS)
    s.add_argument("--nodes", default=",".join(NODES))
    a = p.parse_args(argv)
    res = run(Path(a.processed), Path(a.work), tuple(a.nodes.split(",")), a.workers, a.fit_workers, a.boots)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(compact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
