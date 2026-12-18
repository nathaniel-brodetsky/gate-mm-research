"""The step of docs/sources-plan.md: where the width of the spectrum of 5-minute returns comes from, and
whether it is the width of the golden cascade.

Per window of 16,384 returns (divided by the weekly rhythm of their size), Delta alpha of the returns, of a
shuffle, of an IAAFT surrogate and of their Gaussianised ranks; references are synthetic cascades of the
same length passed through the same Gaussian map. Medians of paired differences get bootstrap intervals
that resample calendar windows, all contracts together.

Usage:
    python -m mmlab.mftda.sources data/processed/B001_5m --out results/mftda/sources.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtri

from mmlab.mftda import cascades as ca
from mmlab.mftda import intraday as it
from mmlab.mftda import multifractal as mf
from mmlab.mftda import shapes as sh

F = NDArray[np.float64]
Ints = NDArray[np.int64]

WINDOW = 16384
STEP_MS = it.FIVE_MS
WEEK_SLOTS = 7 * 24 * 12
STALE = 0.10
PERIODS: dict[str, tuple[int, int]] = {
    "explore": (1577836800000, 1704067200000),  # 2020-01-01 to 2024-01-01
    "confirm": (1704067200000, 1767225600000),  # 2024-01-01 to 2026-01-01
}
KINDS = ("real", "shuffle", "iaaft", "gauss")
REFERENCES = ("p50", "p55", "golden", "p70")
PER_REFERENCE = 200
BOOTS = 2000
SEED = 20261220
GOLDEN_MIN = 0.80
NEIGHBOUR_MAX = 0.50


def gaussianise(x: F) -> F:
    """Gaussian quantiles of the ranks of x: the order in time kept, the distribution made normal. Ties
    keep their order in time."""
    n = len(x)
    ranks = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return np.asarray(ndtri((ranks + 0.5) / n), dtype=np.float64)


def week_slot(t: Ints) -> Ints:
    """The 5-minute slot of the week of each bar start (0 = Thursday 00:00 UTC, the epoch's weekday)."""
    return np.asarray((t // STEP_MS) % WEEK_SLOTS, dtype=np.int64)


def rhythm(t: Ints, r: F, ok: NDArray[np.bool_], until_ms: int) -> F:
    """Mean absolute return of each slot of the week over the bars that start before until_ms; a slot with
    no return, or a mean of zero, gets the mean over the slots that have one."""
    use = ok & (t < until_ms) & np.isfinite(r)
    slot = week_slot(t[use])
    total = np.bincount(slot, weights=np.abs(r[use]), minlength=WEEK_SLOTS)
    count = np.bincount(slot, minlength=WEEK_SLOTS)
    out = np.full(WEEK_SLOTS, np.nan)
    np.divide(total, count, out=out, where=count > 0)
    good = np.isfinite(out) & (out > 0)
    if not good.any():
        raise ValueError("no return to estimate the rhythm of the week from")
    out[~good] = float(np.mean(out[good]))
    return out


def window_starts(
    t: Ints, ok: NDArray[np.bool_], r: F, period: tuple[int, int], window: int
) -> dict[int, int]:
    """Calendar window number -> index of its first return, for the windows of the period that are whole:
    every bar present and at most STALE of the returns zero. The grid starts one bar after the period."""
    start, end = period
    out: dict[int, int] = {}
    k = 0
    while True:
        first = start + STEP_MS * (1 + k * window)
        last = first + STEP_MS * (window - 1)
        if last >= end:
            return out
        i = int(np.searchsorted(t, first))
        j = i + window - 1
        whole = j < len(t) and t[i] == first and t[j] == last and bool(ok[i : j + 1].all())
        if whole and float(np.mean(r[i : j + 1] == 0)) <= STALE:
            out[k] = i
        k += 1


def width(x: F) -> float:
    return mf.width_and_peak(mf.QS, mf.hurst(x))[0]


def widths(x: F, rng: np.random.Generator) -> dict[str, float]:
    """Delta alpha of the series, a shuffle, an IAAFT surrogate and the Gaussianised ranks."""
    return {
        "real": width(x),
        "shuffle": width(rng.permutation(x)),
        "iaaft": width(sh.iaaft(x, rng)),
        "gauss": width(gaussianise(x)),
    }


def contract_rows(path: Path, index: int, seed: int, window: int) -> list[dict[str, Any]]:
    """One row per whole window of the contract in either period."""
    t, logc = it.bars(path, 5)
    r, ok = it.returns(t, logc, STEP_MS)
    scale = rhythm(t, r, ok, PERIODS["explore"][1])
    x = r / scale[week_slot(t)]
    rows = []
    for p, (name, period) in enumerate(PERIODS.items()):
        for k, i in window_starts(t, ok, r, period, window).items():
            rng = np.random.default_rng([seed, index, p, k])
            rows.append(
                {"contract": path.stem, "period": name, "window": k, **widths(x[i : i + window], rng)}
            )
    return rows


def references(seed: int, per: int, window: int) -> tuple[dict[str, F], dict[str, F]]:
    """Widths of synthetic cascades of the same length, per share: Gaussianised (the rule reads these) and
    as drawn (reported)."""
    gauss: dict[str, F] = {}
    raw: dict[str, F] = {}
    for j, name in enumerate(REFERENCES):
        rng = np.random.default_rng([seed, 99, j])
        draws = [ca.returns(rng, window, ca.SHARES[name]) for _ in range(per)]
        gauss[name] = np.array([width(gaussianise(x)) for x in draws])
        raw[name] = np.array([width(x) for x in draws])
    return gauss, raw


def clustered_median(values: F, clusters: Ints, boots: int, rng: np.random.Generator) -> dict[str, float]:
    """Median and its 95% interval, resampling whole clusters with replacement."""
    ids = np.unique(clusters)
    groups = [values[clusters == c] for c in ids]
    draws = np.empty(boots)
    for b in range(boots):
        pick = rng.integers(0, len(ids), len(ids))
        draws[b] = np.median(np.concatenate([groups[i] for i in pick]))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"median": float(np.median(values)), "lo": float(lo), "hi": float(hi)}


def inside(x: F, ref: F) -> float:
    lo, hi = np.quantile(ref, [0.025, 0.975])
    return float(np.mean((x >= lo) & (x <= hi)))


def analyse(
    rows: list[dict[str, Any]], refs: dict[str, F], raw: dict[str, F], boots: int, seed: int
) -> dict[str, Any]:
    """Per period: the medians, the paired differences with their intervals, and the shares the rule reads."""
    out: dict[str, Any] = {}
    noise_mean = float(np.mean(refs["p50"]))
    noise_top = float(np.quantile(refs["p50"], 0.975))
    for p, name in enumerate(PERIODS):
        sel = [row for row in rows if row["period"] == name]
        if not sel:
            raise ValueError(f"no whole window in the {name} period")
        cl = np.array([row["window"] for row in sel], dtype=np.int64)
        col = {kind: np.array([row[kind] for row in sel]) for kind in KINDS}
        rng = np.random.default_rng([seed, 7, p])
        diffs = {
            "temporal": col["real"] - col["shuffle"],
            "nonlinear": col["real"] - col["iaaft"],
            "tails": col["real"] - col["gauss"],
            "order_minus_distribution": (col["real"] - col["shuffle"]) - (col["shuffle"] - noise_mean),
        }
        out[name] = {
            "windows": len(sel),
            "calendar_windows": len(np.unique(cl)),
            "contracts": len({row["contract"] for row in sel}),
            "medians": {kind: float(np.median(v)) for kind, v in col.items()},
            "differences": {key: clustered_median(v, cl, boots, rng) for key, v in diffs.items()},
            "distribution_part": float(np.median(col["shuffle"]) - noise_mean),
            "shuffle_above_noise": float(np.mean(col["shuffle"] > noise_top)),
            "gauss_inside": {ref: inside(col["gauss"], refs[ref]) for ref in REFERENCES},
            "real_inside_raw": {ref: inside(col["real"], raw[ref]) for ref in REFERENCES},
        }
    return out


def decide(res: dict[str, Any]) -> dict[str, Any]:
    """The registered rule."""
    out: dict[str, Any] = {}
    for key in ("temporal", "nonlinear", "tails"):
        per = {name: bool(res[name]["differences"][key]["lo"] > 0) for name in PERIODS}
        out[key] = {**per, "stands": all(per.values())}
    od = [res[name]["differences"]["order_minus_distribution"] for name in PERIODS]
    if all(d["lo"] > 0 for d in od):
        out["main_source"] = "order in time"
    elif all(d["hi"] < 0 for d in od):
        out["main_source"] = "distribution"
    else:
        out["main_source"] = None
    g1 = {name: bool(res[name]["gauss_inside"]["golden"] >= GOLDEN_MIN) for name in PERIODS}
    g2 = {
        name: bool(max(res[name]["gauss_inside"]["p55"], res[name]["gauss_inside"]["p70"]) <= NEIGHBOUR_MAX)
        for name in PERIODS
    }
    if not all(g1.values()):
        verdict = "rejected"
    elif all(g2.values()):
        verdict = "consistent with the golden cascade"
    else:
        verdict = "not distinguishable from its neighbours"
    out["golden"] = {"G1": g1, "G2": g2, "verdict": verdict}
    return out


def compact(res: dict[str, Any]) -> str:
    lines = []
    for name in PERIODS:
        a = res["results"][name]
        lines.append(
            f"{name}: {a['windows']} windows, {a['calendar_windows']} calendar, {a['contracts']} contracts"
        )
        lines.append("  medians: " + ", ".join(f"{k} {v:.3f}" for k, v in a["medians"].items()))
        for key, d in a["differences"].items():
            lines.append(f"  {key}: {d['median']:+.3f} ({d['lo']:+.3f}..{d['hi']:+.3f})")
        part, above = a["distribution_part"], a["shuffle_above_noise"]
        lines.append(f"  distribution part {part:+.3f}; shuffles above noise {above:.2f}")
        shares = ", ".join(f"{k} {v:.2f}" for k, v in a["gauss_inside"].items())
        lines.append("  gauss inside: " + shares)
        shares = ", ".join(f"{k} {v:.2f}" for k, v in a["real_inside_raw"].items())
        lines.append("  real inside the bands as drawn (reported): " + shares)
    lines.append("references (gauss), mean and band: " + "; ".join(
        f"{k} {v['mean']:.3f} ({v['q025']:.3f}..{v['q975']:.3f})" for k, v in res["references"].items()
    ))  # fmt: skip
    lines.append("decision: " + json.dumps(res["decision"]))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Sources of the spectrum's width and the golden cascade.")
    p.add_argument("data", help="directory of 5-minute parquet files, one per contract")
    p.add_argument("--window", type=int, default=WINDOW)
    p.add_argument("--per-reference", type=int, default=PER_REFERENCE)
    p.add_argument("--boots", type=int, default=BOOTS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out")
    a = p.parse_args(argv)
    files = sorted(Path(a.data).glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet file in {a.data}")
    rows: list[dict[str, Any]] = []
    for i, f in enumerate(files):
        rows += contract_rows(f, i, a.seed, a.window)
        print(f"{f.stem}: {sum(row['contract'] == f.stem for row in rows)} windows", flush=True)
    refs, raw = references(a.seed, a.per_reference, a.window)
    results = analyse(rows, refs, raw, a.boots, a.seed)
    res = {
        "config": {"window": a.window, "per_reference": a.per_reference, "boots": a.boots, "seed": a.seed,
                   "contracts": [f.stem for f in files], "periods": PERIODS},
        "references": {k: ca.summary(v) for k, v in refs.items()},
        "references_as_drawn": {k: ca.summary(v) for k, v in raw.items()},
        "results": results,
        "decision": decide(results),
        "rows": rows,
    }  # fmt: skip
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    print(compact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
