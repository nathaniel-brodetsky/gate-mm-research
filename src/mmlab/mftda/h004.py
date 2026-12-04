"""H-004 (hypotheses/H-004-boosted-framework-drawdown.md): the one candidate of target 8, tested once on 2026.

Cell: 4h windows, a fall of 20% within 7 days. Boosted trees (as in `binance_boost`) on the 13 statistics
against the 13 statistics plus the 16 framework features, both trained on every decision of 2020-2025
whose label ends by 2026-01-01 and tuned inside that training set; tested on the decisions of
2026-01 to 2026-11 whose 7-day label ends by 2026-12-01.

- `lab` (development data only, before the holdout is downloaded): rebuilds the per-decision loss
  differences of the cell over 2021-2025, then draws 4,000 synthetic periods of 11 whole calendar months
  from those 60 months (the calendar-month generator) and reports how often the decision rule accepts:
  with the differences centred on 0 (size), as measured (power at the development effect) and shifted to
  half of it. The level is the largest of ALPHAS whose size is at most TARGET_SIZE.
- `test` (needs H-004 registered): builds the 2026 windows and labels from the hourly klines, fits on
  2020-2025, scores 2026. Statistic: the mean over decisions of log loss(statistics) - log loss(both);
  one-sided p = (1 + #{bootstrap means <= 0}) / (B + 1), resampling whole months; accepted if p <= the
  level the lab fixed.

Usage:
    python -m mmlab.mftda.h004 lab data/interim/mftda_B001_features.parquet --out results/mftda/h004_lab.json
    python -m mmlab.mftda.h004 test data/interim/mftda_B001_features.parquet data/processed/B001_1h_h004 \
        --lab results/mftda/h004_lab.json --workers 6 --out results/mftda/h004_test.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from mmlab.data_ingestion.binance_archive import holdout_allowed
from mmlab.mftda import binance_boost as bb
from mmlab.mftda import binance_explore as be
from mmlab.topology.regime_lab import auc

F = NDArray[np.float64]
Ints = NDArray[np.int64]

HYPOTHESIS = "H-004"
BAR = "4h"
DAYS = 7
FALL = 0.20
FIT_SEED = bb.SEED + 20  # the seed target 8 gave this cell (the fits use no sampling)
LINEAR_L2 = 0.1  # the best ridge of the linear statistics in this cell over 2021-2025
HOLDOUT_START_MS = be.DEV_END_MS  # 2026-01-01T00:00Z
HOLDOUT_END_MS = int(np.datetime64("2026-12-01", "ms").astype(np.int64))  # no label hour from here on
HOLDOUT_YEAR = 2026
HOLDOUT_MONTHS = 11
ALPHAS = (0.005, 0.01, 0.015, 0.02, 0.025, 0.05)
TARGET_SIZE = 0.05
PERIODS = 4000
BOOTS = 10_000
LAB_SEED = 20261213
TEST_SEED = 20261214


def losses(t: Ints, y: Ints, xb: F, xf: F, years: Sequence[int]) -> dict[str, Any]:
    """Boosted statistics and boosted statistics + framework, walk-forward over `years`, on the decisions
    both score; the linear statistics beside them."""
    p_s, m_s, ch_s = bb.walk_forward_binary(t, xb, y, DAYS, FIT_SEED, years)
    p_b, m_b, ch_b = bb.walk_forward_binary(t, np.hstack([xb, xf]), y, DAYS, FIT_SEED, years)
    p_l, m_l = be.walk_forward(t, xb, y, DAYS, years, l2=LINEAR_L2)
    keep = m_s & m_b & m_l
    yk = y[keep]
    return {
        "t": t[keep],
        "y": yk,
        "stats": bb.binary_loss(p_s[keep], yk),
        "both": bb.binary_loss(p_b[keep], yk),
        "linear": bb.binary_loss(p_l[keep], yk),
        "p_stats": p_s[keep],
        "p_both": p_b[keep],
        "p_linear": p_l[keep],
        "chosen": {"stats": ch_s, "both": ch_b},
    }


def month_sums(d: F, months: Ints) -> tuple[F, F]:
    _, inv = np.unique(months, return_inverse=True)
    return np.bincount(inv, weights=d).astype(np.float64), np.bincount(inv).astype(np.float64)


def one_sided_p(sums: F, counts: F, boots: int, rng: np.random.Generator) -> float:
    """(1 + #{means <= 0}) / (boots + 1) over resamples of whole months (all decisions of a month)."""
    k = len(sums)
    idx = rng.integers(0, k, (boots, k))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float((1 + np.sum(means <= 0)) / (boots + 1))


def lab(
    d: F,
    months: Ints,
    n_months: int = HOLDOUT_MONTHS,
    periods: int = PERIODS,
    boots: int = BOOTS,
    seed: int = LAB_SEED,
) -> dict[str, Any]:
    """Acceptance rates of the rule over synthetic periods of `n_months` whole months drawn from the
    development months, under three truths; the level is the largest alpha whose size <= TARGET_SIZE."""
    sums, counts = month_sums(d, months)
    effect = float(d.mean())
    truths = {"null": 1.0, "half": 0.5, "measured": 0.0}  # the share of the effect taken away
    rates: dict[str, dict[str, float]] = {}
    for name, cut in truths.items():
        s = sums - cut * effect * counts
        rng = np.random.default_rng([seed, int(cut * 2)])
        ps = np.empty(periods)
        for i in range(periods):
            pick = rng.integers(0, len(sums), n_months)
            ps[i] = one_sided_p(s[pick], counts[pick], boots, rng)
        rates[name] = {f"{a:g}": float(np.mean(ps <= a)) for a in ALPHAS}
    ok = [a for a in ALPHAS if rates["null"][f"{a:g}"] <= TARGET_SIZE]
    alpha = max(ok) if ok else min(ALPHAS)
    return {
        "development_gain": effect,
        "development_months": len(sums),
        "development_decisions": len(d),
        "n_months": n_months,
        "periods": periods,
        "boots": boots,
        "seed": seed,
        "target_size": TARGET_SIZE,
        "rates": rates,
        "alpha": alpha,
        "size": rates["null"][f"{alpha:g}"],
        "power_measured": rates["measured"][f"{alpha:g}"],
        "power_half": rates["half"][f"{alpha:g}"],
    }


def run_lab(df: pl.DataFrame, periods: int = PERIODS, boots: int = BOOTS) -> dict[str, Any]:
    if df.height and int(df["t_ms"].to_numpy().max()) >= be.DEV_END_MS:
        raise ValueError("the lab uses development data only: these features reach into the holdout")
    t, y, xb, xf, _ = be.cell_data(df, BAR, DAYS, FALL)
    ls = losses(t, y, xb, xf, be.TEST_YEARS)
    if not len(ls["t"]):
        raise ValueError("no development decision was scored")
    res = lab(ls["stats"] - ls["both"], be.month_of(ls["t"]), periods=periods, boots=boots)
    res["development_linear_minus_both"] = float(np.mean(ls["linear"] - ls["both"]))
    return res


def holdout_rows(task: tuple[str, Path, int, int, int]) -> pl.DataFrame:
    """As `binance_explore.symbol_features` for one symbol and the 4h bar, for decisions in [start, end)
    whose labels may use hours up to `end`."""
    symbol, path, start_ms, end_ms, window = task
    h = be.hourly(path)
    times, logc = be.windows(be.bars(h, be.BARS[BAR]), window, end_ms)
    sel = times >= start_ms
    times, logc = times[sel], logc[sel]
    rows = [be._window_row(w) for w in logc]
    x = np.asarray(rows, dtype=np.float64).reshape(len(rows), len(be.BASE_COLS) + len(be.FRAME_COLS))
    data: dict[str, Any] = {"symbol": [symbol] * len(times), "bar": [BAR] * len(times), "t_ms": times}
    for c, col in enumerate((*be.BASE_COLS, *be.FRAME_COLS)):
        data[col] = x[:, c]
    for days in be.HORIZONS_DAYS:
        data[f"dd_{days}d"] = be.drawdowns(h, times, days, end_ms)
    return pl.DataFrame(data, schema=be.empty_features().schema)


def build_holdout(
    processed: Path,
    workers: int,
    start_ms: int = HOLDOUT_START_MS,
    end_ms: int = HOLDOUT_END_MS,
    window: int = be.WINDOW,
) -> pl.DataFrame:
    tasks = [(p.stem, p, start_ms, end_ms, window) for p in sorted(processed.glob("*.parquet"))]
    if workers <= 1:
        parts = [holdout_rows(t) for t in tasks]
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            parts = list(ex.map(holdout_rows, tasks))
    full = [p for p in parts if p.height]
    return pl.concat(full, how="vertical") if full else be.empty_features()


def holdout_test(
    dev: pl.DataFrame,
    hold: pl.DataFrame,
    alpha: float,
    year: int = HOLDOUT_YEAR,
    boots: int = BOOTS,
    seed: int = TEST_SEED,
) -> dict[str, Any]:
    dev = dev.filter(pl.col("bar") == BAR)
    df = pl.concat([dev.filter(pl.col("t_ms") < HOLDOUT_START_MS), hold], how="vertical")
    t, y, xb, xf, dropped = be.cell_data(df, BAR, DAYS, FALL)
    ls = losses(t, y, xb, xf, (year,))
    d = ls["stats"] - ls["both"]
    months = be.month_of(ls["t"])
    out: dict[str, Any] = {"decisions": len(d), "dropped_not_finite": dropped, "alpha": alpha}
    if not len(d):
        return out | {"accepted": False}
    sums, counts = month_sums(d, months)
    p = one_sided_p(sums, counts, boots, np.random.default_rng(seed))
    yk = ls["y"]
    out |= {
        "symbols": sorted(set(hold["symbol"].to_list())),
        "months": len(sums),
        "events": int(yk.sum()),
        "base_rate": float(yk.mean()),
        "gain": float(d.mean()),
        "p": p,
        "accepted": bool(p <= alpha),
        "log_loss": {m: float(np.mean(ls[m])) for m in ("stats", "both", "linear")},
        "auc": {m: auc(ls[f"p_{m}"], yk) for m in ("stats", "both", "linear")},
        "gain_by_month": {
            str(np.datetime64(int(m), "M")): float(s / c)
            for m, s, c in zip(np.unique(months), sums, counts, strict=True)
        },
        "chosen": ls["chosen"],
        "boots": boots,
        "seed": seed,
    }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="H-004: the target 8 candidate, tested once on 2026.")
    sub = p.add_subparsers(dest="cmd", required=True)
    a_lab = sub.add_parser("lab")
    a_lab.add_argument("features")
    a_lab.add_argument("--out", required=True)
    a_test = sub.add_parser("test")
    a_test.add_argument("features")
    a_test.add_argument("processed")
    a_test.add_argument("--lab", required=True)
    a_test.add_argument("--workers", type=int, default=4)
    a_test.add_argument("--hypotheses", default="hypotheses")
    a_test.add_argument("--holdout-features", default=None, help="cache of the 2026 rows (parquet)")
    a_test.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "lab":
        res = run_lab(pl.read_parquet(a.features))
    else:
        if why := holdout_allowed(HYPOTHESIS, Path(a.hypotheses)):
            print(f"refused: {why}", file=sys.stderr)
            return 2
        alpha = float(json.loads(Path(a.lab).read_text())["alpha"])
        cache = Path(a.holdout_features) if a.holdout_features else None
        if cache and cache.is_file():
            hold = pl.read_parquet(cache)
        else:
            hold = build_holdout(Path(a.processed), a.workers)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                hold.write_parquet(cache)
        res = holdout_test(pl.read_parquet(a.features), hold, alpha)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(
        json.dumps({k: v for k, v in res.items() if k not in ("rates", "chosen", "gain_by_month")}, indent=1)
    )
    if "rates" in res:
        print(json.dumps(res["rates"], indent=1))
    if "gain_by_month" in res:
        print(json.dumps(res["gain_by_month"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
