"""The framework on 5-minute bars (docs/intraday-plan.md), step 2: noise filters and structure.

Two questions, both on real windows of Binance USD-M 5- and 10-minute returns, 2020-2025:

1. Does a causal noise filter create structure of its own? Each filter is run on shuffled windows, which
   hold no temporal structure, and its shift of each framework feature is measured in units of that
   feature's spread across windows. A filter that shifts any framework feature by half a spread or more is
   dropped: what the framework would see after it is partly the filter.
2. Does the framework see structure in real windows that strong statistics miss? Real windows are told
   from IAAFT surrogates (the same values and spectrum, their nonlinear structure lost) by ridge logistic
   regression on the 21 strong statistics of the shape lab, and on the statistics plus the framework's 16
   features. If, under the filter carried forward, the framework adds less than 0.02 nats or its interval
   reaches zero, on 5- and on 10-minute bars alike, it sees nothing in these windows that the statistics
   miss, and the track closes before any forecast.

Filters (each output uses past bars alone; WARM bars before the window feed them):
- none;
- ema: the returns of an exponential moving average of the log price, weight 0.5 (span 3);
- median3: the median of the last three returns;
- clip: returns clipped at five robust standard deviations (1.4826 MAD) of the 64 returns before.

Windows: 256 returns, after WARM = 64, from 100 non-overlapping stretches per contract and bar size, drawn
at random among stretches with every bar present and at most 10% zero returns, ending before 2026.
Every window is standardised before its features are computed, so no feature sees its scale.

Usage:
    python -m mmlab.mftda.intraday filters data/processed/B001_5m --out results/intraday/filters.json \
        --workers 16
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from mmlab.mftda import features as ft
from mmlab.mftda import lab
from mmlab.mftda import shapes as sh
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
Ints = NDArray[np.int64]
B = NDArray[np.bool_]

FIVE_MS = 300_000
BAR_MINUTES = {"5m": 5, "10m": 10}
WINDOW = 256
WARM = 64
PER_CONTRACT = 100
STALE = 0.10  # most zero returns a stretch may hold
END_MS = 1767225600000  # 2026-01-01T00:00Z: no bar ends later
FILTERS = ("none", "ema", "median3", "clip")
KINDS = ("real", "shuffle", "iaaft")
EMA_ALPHA = 0.5
MAD_BARS = 64
CLIP_K = 5.0
ARTIFACT_MAX = 0.5  # spreads (interquartile ranges) of a framework feature on shuffled windows
MIN_GAIN = 0.02
LEVEL = 1.0 - 0.05 / (len(FILTERS) * len(BAR_MINUTES))
BOOTS = 2000
SEED = 20261219
MODELS = ("stats", "topology", "framework", "both", "stats+framework")
N_FEATURES = len(sh.STATS) + len(sh.TOPOLOGY) + len(ft.FRAMEWORK)


# ---------------------------------------------------------------- data


def bars(path: Path, minutes: int) -> tuple[Ints, F]:
    """Bar start times (ms) and log closes; a 10-minute bar is two 5-minute bars from a 10-minute mark."""
    df = pl.read_parquet(path, columns=["open_time", "close"]).sort("open_time")
    t = df["open_time"].to_numpy().astype(np.int64)
    c = np.log(df["close"].to_numpy().astype(np.float64))
    if minutes == 5:
        return t, c
    if minutes != 10:
        raise ValueError(f"no {minutes}-minute bars")
    pair = (t % (2 * FIVE_MS) == 0) & np.r_[np.diff(t) == FIVE_MS, False]
    i = np.flatnonzero(pair)
    return t[i], c[i + 1]


def returns(t: Ints, logc: F, step_ms: int) -> tuple[F, B]:
    """Log returns and whether each follows the bar before without a gap."""
    r = np.r_[np.nan, np.diff(logc)]
    ok = np.r_[False, np.diff(t) == step_ms]
    return np.asarray(r, dtype=np.float64), ok


def gaps(t: Ints, step_ms: int) -> list[dict[str, Any]]:
    """Every break in the bar grid: when it starts and how many bars are missing."""
    d = np.diff(t)
    out = []
    for i in np.flatnonzero(d != step_ms):
        out.append(
            {
                "after": time.strftime("%Y-%m-%dT%H:%M", time.gmtime(int(t[i]) / 1000)),
                "missing_bars": int(max(d[i] // step_ms - 1, 0)),
            }
        )
    return out


def sample_stretches(
    t: Ints, r: F, ok: B, step_ms: int, n: int, rng: np.random.Generator, end_ms: int = END_MS
) -> list[int]:
    """End indices of up to n non-overlapping stretches of WARM + WINDOW returns, drawn at random from a
    grid; a stretch needs every return present, at most STALE zeros, and its last bar ending before end_ms."""
    span = WARM + WINDOW
    good = []
    for e in range(span - 1, len(r), span):
        s = e - span + 1
        if t[e] + step_ms > end_ms or not ok[s : e + 1].all() or np.mean(r[s : e + 1] == 0) > STALE:
            continue
        good.append(e)
    k = min(n, len(good))
    return sorted(int(x) for x in rng.choice(good, size=k, replace=False)) if k else []


# ---------------------------------------------------------------- filters and features


def apply_filter(name: str, r: F) -> F:
    """A causal filter of a return series: output i uses r[:i + 1] alone."""
    r = np.asarray(r, dtype=np.float64)
    if name == "none":
        return r.copy()
    out = r.copy()
    if name == "ema":
        m = 0.0
        for i, x in enumerate(r):
            m = EMA_ALPHA * x + (1.0 - EMA_ALPHA) * m
            out[i] = m
        return out
    if name == "median3":
        if len(r) >= 3:
            out[2:] = np.median(np.lib.stride_tricks.sliding_window_view(r, 3), axis=1)
        return out
    if name == "clip":
        for i in range(MAD_BARS, len(r)):
            past = r[i - MAD_BARS : i]
            med = float(np.median(past))
            scale = 1.4826 * float(np.median(np.abs(past - med)))
            if scale > 0:
                out[i] = min(max(r[i], med - CLIP_K * scale), med + CLIP_K * scale)
        return out
    raise ValueError(f"unknown filter {name!r}")


def features(x: F) -> list[float]:
    """The shape lab's 21 statistics, 16 topology features and the framework's 16, of the standardised x."""
    z = sh._unit(np.asarray(x, dtype=np.float64))
    return [*sh.strong_stats(z), *sh.topology(z), *ft.framework(z)]


def window_rows(task: tuple[F, list[int]]) -> F:
    """Features of one stretch's last WINDOW returns, real and as surrogates, under every filter:
    an array (filter, kind, feature)."""
    stretch, seed = task
    rng = np.random.default_rng(seed)
    series = {"real": stretch, "shuffle": rng.permutation(stretch), "iaaft": sh.iaaft(stretch, rng)}
    out = np.full((len(FILTERS), len(KINDS), N_FEATURES), np.nan)
    for a, f in enumerate(FILTERS):
        for b, k in enumerate(KINDS):
            out[a, b] = features(apply_filter(f, series[k])[-WINDOW:])
    return out


# ---------------------------------------------------------------- scores


def artifacts(x: F) -> dict[str, dict[str, Any]]:
    """Each filter's median shift of every feature on shuffled windows, in interquartile ranges of that
    feature on the unfiltered shuffles."""
    base = x[:, 0, 1, :]
    iqr = np.nanpercentile(base, 75, axis=0) - np.nanpercentile(base, 25, axis=0)
    iqr = np.where(iqr > 0, iqr, np.nan)
    fw, topo = sh.columns("framework"), sh.columns("topology")
    out = {}
    for a, f in enumerate(FILTERS):
        with np.errstate(invalid="ignore"):
            shift = np.nanmedian(x[:, a, 1, :] - base, axis=0) / iqr
        out[f] = {
            "framework": {n: float(v) for n, v in zip(ft.FRAMEWORK, shift[fw], strict=True)},
            "topology": {n: float(v) for n, v in zip(sh.TOPOLOGY, shift[topo], strict=True)},
            "max_framework": float(np.nanmax(np.abs(shift[fw]))) if np.isfinite(shift[fw]).any() else 0.0,
        }
    return out


def pair_gain(d: F, pair: Ints, boots: int, seed: int, level: float = LEVEL) -> dict[str, float]:
    """Mean of d (one value per test window) with a percentile interval from resampling whole pairs of a
    real window and its surrogate."""
    ids, inv = np.unique(pair, return_inverse=True)
    sums = np.bincount(inv, weights=d, minlength=len(ids))
    counts = np.bincount(inv, minlength=len(ids)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = np.empty(boots)
    for b in range(boots):
        k = rng.integers(0, len(ids), len(ids))
        draws[b] = float(sums[k].sum() / counts[k].sum())
    lo, hi = np.quantile(draws, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"gain": float(np.mean(d)), "lo": float(lo), "hi": float(hi)}


def separation(x: F, test: B, boots: int, seed: int) -> dict[str, Any]:
    """Real windows against their IAAFT surrogates, under each filter: models fitted on the training
    windows, scored on the test windows."""
    out: dict[str, Any] = {}
    for a, f in enumerate(FILTERS):
        real, sur = x[:, a, 0, :], x[:, a, 2, :]
        ok = np.isfinite(real).all(axis=1) & np.isfinite(sur).all(axis=1)
        tr, te = ok & ~test, ok & test
        xtr = np.vstack([real[tr], sur[tr]])
        ytr = np.r_[np.ones(tr.sum()), np.zeros(tr.sum())].astype(np.int64)
        xte = np.vstack([real[te], sur[te]])
        yte = np.r_[np.ones(te.sum()), np.zeros(te.sum())].astype(np.int64)
        pair = np.r_[np.arange(te.sum()), np.arange(te.sum())].astype(np.int64)
        losses: dict[str, F] = {}
        cell: dict[str, Any] = {"train_windows": int(tr.sum()), "test_windows": int(te.sum()), "models": {}}
        for k, m in enumerate(MODELS):
            cols = sh.columns(m)
            l2 = sh.choose_l2(xtr[:, cols], ytr, seed + k)
            p = lab.predict(lab.fit_softmax(xtr[:, cols], ytr, 2, l2), xte[:, cols])
            losses[m] = lab.log_losses(p, yte)
            cell["models"][m] = {"l2": l2, "log_loss": float(losses[m].mean()), "auc": auc(p[:, 1], yte)}
        g = pair_gain(losses["stats"] - losses["stats+framework"], pair, boots, seed + 100)
        cell["framework_gain"] = g
        cell["topology_gain"] = pair_gain(losses["stats"] - losses["both"], pair, boots, seed + 200)
        cell["framework_adds"] = bool(g["gain"] >= MIN_GAIN and g["lo"] > 0)
        out[f] = cell
    return out


def decide(art: dict[str, dict[str, Any]], sep: dict[str, Any]) -> dict[str, Any]:
    """The kept filters; the one carried forward (the kept filter with the largest framework gain, if it
    beats no filter by MIN_GAIN, else no filter); and whether the framework adds under it."""
    kept = [f for f in FILTERS if f == "none" or art[f]["max_framework"] < ARTIFACT_MAX]
    best = "none"
    others = [f for f in kept if f != "none"]
    if others:
        top = max(others, key=lambda f: float(sep[f]["framework_gain"]["gain"]))
        if sep[top]["framework_gain"]["gain"] >= sep["none"]["framework_gain"]["gain"] + MIN_GAIN:
            best = top
    return {"kept": kept, "chosen": best, "framework_adds": bool(sep[best]["framework_adds"])}


# ---------------------------------------------------------------- run


def tasks_for(
    processed: Path, bar: str, per_contract: int, seed: int
) -> tuple[list[tuple[F, list[int]]], list[str]]:
    minutes = BAR_MINUTES[bar]
    step = minutes * 60_000
    tasks: list[tuple[F, list[int]]] = []
    labels: list[str] = []
    for si, path in enumerate(sorted(processed.glob("*.parquet"))):
        t, c = bars(path, minutes)
        r, ok = returns(t, c, step)
        rng = np.random.default_rng([seed, si, minutes])
        for k, e in enumerate(sample_stretches(t, r, ok, step, per_contract, rng)):
            tasks.append((r[e - WARM - WINDOW + 1 : e + 1].copy(), [seed, si, minutes, k]))
            labels.append(f"{path.stem} {time.strftime('%Y-%m-%dT%H:%M', time.gmtime(int(t[e]) / 1000))}")
    return tasks, labels


def run(
    processed: Path, workers: int, per_contract: int = PER_CONTRACT, boots: int = BOOTS, seed: int = SEED
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "config": {
            "window": WINDOW,
            "warm": WARM,
            "per_contract": per_contract,
            "filters": list(FILTERS),
            "seed": seed,
            "level": LEVEL,
            "artifact_max": ARTIFACT_MAX,
            "min_gain": MIN_GAIN,
        },
        "gaps_5m": {},
        "bars": {},
    }
    for path in sorted(processed.glob("*.parquet")):
        t, _ = bars(path, 5)
        res["gaps_5m"][path.stem] = gaps(t, FIVE_MS)
    for bi, bar in enumerate(BAR_MINUTES):
        tasks, labels = tasks_for(processed, bar, per_contract, seed)
        if workers <= 1:
            rows = [window_rows(tk) for tk in tasks]
        else:
            # spawn, not fork: polars runs its own threads, and a forked child can deadlock on their locks
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
                rows = list(ex.map(window_rows, tasks, chunksize=4))
        x = np.asarray(rows, dtype=np.float64).reshape(len(rows), len(FILTERS), len(KINDS), N_FEATURES)
        test = np.random.default_rng([seed, 7, bi]).permutation(len(rows)) < len(rows) // 2
        art = artifacts(x)
        sep = separation(x, test, boots, seed + 1000 * (bi + 1))
        res["bars"][bar] = {
            "windows": len(rows),
            "first_windows": labels[:3],
            "artifacts": art,
            "separation": sep,
            "decision": decide(art, sep),
        }
    res["continue"] = any(b["decision"]["framework_adds"] for b in res["bars"].values())
    return res


def compact(res: dict[str, Any]) -> str:
    lines = []
    for s, g in res["gaps_5m"].items():
        if g:
            lines.append(
                f"gaps {s}: " + ", ".join(f"after {x['after']} ({x['missing_bars']} bars)" for x in g)
            )
    for bar, b in res["bars"].items():
        lines.append(f"## {bar}: {b['windows']} windows")
        for f in FILTERS:
            a, s = b["artifacts"][f], b["separation"][f]
            m = s["models"]
            g, tg = s["framework_gain"], s["topology_gain"]
            lines.append(
                f"{f:<8} artifact {a['max_framework']:.2f}  auc stats {m['stats']['auc']:.3f} "
                f"+fw {m['stats+framework']['auc']:.3f} fw {m['framework']['auc']:.3f} "
                f"topo {m['topology']['auc']:.3f}  "
                f"fw gain {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]  "
                f"topo gain {tg['gain']:+.4f} [{tg['lo']:+.4f}, {tg['hi']:+.4f}]"
            )
        d = b["decision"]
        lines.append(
            f"kept {', '.join(d['kept'])}; chosen {d['chosen']}; framework adds: {d['framework_adds']}"
        )
    lines.append(f"continue to step 3: {res['continue']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="The intraday track, step 2: noise filters and structure.")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("filters")
    f.add_argument("processed", help="data/processed/B001_5m")
    f.add_argument("--out", required=True)
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--per-contract", type=int, default=PER_CONTRACT)
    f.add_argument("--boots", type=int, default=BOOTS)
    a = p.parse_args(argv)
    res = run(Path(a.processed), a.workers, a.per_contract, a.boots)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(compact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
