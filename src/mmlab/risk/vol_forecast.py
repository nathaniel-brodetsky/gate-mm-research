"""Do volatility models forecast a maker's heavy days on illiquid spot pairs? (risk, step 1)

Per research pair of U-001 and calendar day of the exploration period (2026-08-01 .. 2026-10-31):
- realized variance RV: the sum of squared log changes of the mid sampled every 60 s, the mid being
  unknown while the last book state is invalid (a gap in the archive); a day with fewer than half of
  its changes observable has no RV;
- the maker's day: volume and P&L of the liquidity that traded, sum of v * (RS(60 s) - fee)
  (`mmlab.evaluation.h003.states`); heavy days are a pair's 10% worst P&L days over the whole period.

Forecasts of day d's RV use days before d only:
- yesterday: RV of d - 1; week: the mean RV of the 7 days before d;
- HAR-RV (Corsi, 2009): log RV on the log of yesterday's RV and of the 5- and 22-day means, slopes
  common to all pairs and a level per pair (within estimator), fitted on 2026-08-23 .. 2026-09-30,
  forecasting October; the level forecast is exp(fit + residual variance / 2).

On October, per pair: the QLIKE loss of each forecast (mean of RV/F - log(RV/F) - 1, on the days where
every forecast is positive, so that all are scored on the same days), the AUC of each
forecast for the heavy days, and the change in theta when the maker does not quote on days whose
forecast exceeds the 90th percentile of the pair's realized RV in the fitting days; also the same
pause by the realized RV itself (ex post, a bound).

The rule, written before the run: HAR beats the simple forecasts if its QLIKE ratio to the better of
them (lower median QLIKE) is below 1 for the median pair with the 95% bootstrap interval over pairs
below 1; it is worth something to a maker only if pausing on it raises the median pair's theta by at
least 1 bp more than pausing on that simple forecast.

Usage:
    python -m mmlab.risk.vol_forecast data/processed/U001 --out results/risk/vol_forecast.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from mmlab.evaluation.h003 import MAKER_FEE, states
from mmlab.feature_engineering.asof_activity import epoch_s
from mmlab.microstructure.conditional import book_table
from mmlab.microstructure.markouts import in_period
from mmlab.microstructure.quote_pause import EXPLORATION_END

F = NDArray[np.float64]

START = "2026-08-01"
FIT_START = "2026-08-23"
TEST_START = "2026-10-01"
STEP_S = 60
HEAVY_SHARE = 0.10
PAUSE_QUANTILE = 0.90
RV_FLOOR = 1e-12
MODELS = ("yesterday", "week", "har")
MIN_GAIN_BP = 1.0
BOOTS = 10_000
SEED = 20261129


def mid_at(tob: pl.DataFrame, grid_s: NDArray[np.int64]) -> F:
    """Mid of the last book state with avail_us < g * 1e6; NaN before the first or if it is invalid."""
    book = book_table(tob)
    avail = book["avail_us"].to_numpy()
    mid = ((book["bid"] + book["ask"]) / 2).to_numpy()
    ok = book["ok"].to_numpy()
    i = np.searchsorted(avail, grid_s * 1_000_000, side="left") - 1
    j = np.clip(i, 0, None)
    return np.asarray(np.where((i >= 0) & ok[j], mid[j], np.nan), dtype=np.float64)


def daily_rv(tob: pl.DataFrame, start: str, end: str, step_s: int = STEP_S) -> F:
    """RV per calendar day of [start, end) from the mid every step_s seconds; NaN for a day with fewer
    than half of its changes observable."""
    g0, g1 = epoch_s(start), epoch_s(end)
    grid = np.arange(g0, g1 + 1, step_s, dtype=np.int64)  # the last point closes the last day
    mid = mid_at(tob, grid)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.diff(np.log(mid))
    per_day = 86_400 // step_s
    n_days = (g1 - g0) // 86_400
    r = r[: n_days * per_day].reshape(n_days, per_day)
    ok = np.isfinite(r)
    rv = np.where(ok, r * r, 0.0).sum(axis=1)
    return np.where(ok.sum(axis=1) >= per_day / 2, rv, np.nan)


def daily_maker(trades: pl.DataFrame, tob: pl.DataFrame, start: str, end: str) -> tuple[F, F]:
    """Volume and P&L (sum of v * (RS(60 s) - fee)) per calendar day of [start, end)."""
    st = in_period(states(trades, tob), start, end).filter(pl.col("rs_60s").is_not_null())
    n_days = (epoch_s(end) - epoch_s(start)) // 86_400
    vol, pnl = np.zeros(n_days), np.zeros(n_days)
    if st.height:
        d0 = date.fromisoformat(start)
        k = np.array([(x - d0).days for x in st["day"].to_list()], dtype=np.int64)
        v = st["v"].to_numpy()
        np.add.at(vol, k, v)
        np.add.at(pnl, k, v * (st["rs_60s"].to_numpy() - MAKER_FEE))
    return vol, pnl


def _mean_before(x: F, d: int, w: int) -> float:
    s = x[max(0, d - w) : d]
    s = s[np.isfinite(s)]
    return float(s.mean()) if s.size else math.nan


def _log(v: float) -> float:
    return math.log(max(v, RV_FLOOR)) if math.isfinite(v) else math.nan


def features(rv: F, d: int) -> tuple[float, float, float]:
    """log of yesterday's RV and of the means of the 5 and 22 days before day d (NaN if unknown)."""
    lag = float(rv[d - 1]) if d >= 1 else math.nan
    return _log(lag), _log(_mean_before(rv, d, 5)), _log(_mean_before(rv, d, 22))


def fit_har(panel: Mapping[str, F], days: Sequence[int]) -> dict[str, Any]:
    """Within estimator of log RV_d = level_pair + b . features(d) over the given days of every pair."""
    rows: dict[str, list[tuple[float, float, float, float]]] = {}
    for p, rv in panel.items():
        for d in days:
            if np.isfinite(rv[d]):
                x = features(rv, d)
                if all(math.isfinite(v) for v in x):
                    rows.setdefault(p, []).append((math.log(max(rv[d], RV_FLOOR)), *x))
    ys, xs, means = [], [], {}
    for p, rs in rows.items():
        a = np.array(rs)
        m = a.mean(axis=0)
        means[p] = m
        ys.append(a[:, 0] - m[0])
        xs.append(a[:, 1:] - m[1:])
    y, xm = np.concatenate(ys), np.vstack(xs)
    beta = np.linalg.lstsq(xm, y, rcond=None)[0]
    resid = y - xm @ beta
    dof = max(1, y.size - xm.shape[1] - len(rows))
    return {
        "beta": beta.tolist(),
        "means": {p: m.tolist() for p, m in means.items()},
        "s2": float(resid @ resid / dof),
    }


def forecast(model: str, rv: F, d: int, har: Mapping[str, Any] | None = None, pair: str = "") -> float:
    """Forecast of RV (level) for day d from days before d; NaN if unknown."""
    if model == "yesterday":
        return float(rv[d - 1]) if d >= 1 and np.isfinite(rv[d - 1]) else math.nan
    if model == "week":
        return _mean_before(rv, d, 7)
    if har is None or pair not in har["means"]:
        return math.nan
    x = np.array(features(rv, d))
    if not np.all(np.isfinite(x)):
        return math.nan
    m = np.array(har["means"][pair])
    return math.exp(m[0] + float(np.dot(har["beta"], x - m[1:])) + har["s2"] / 2.0)


def qlike(rv: F, f: F) -> float | None:
    """Mean of RV/F - log(RV/F) - 1 over days where both are known (0 for a perfect forecast)."""
    ok = np.isfinite(rv) & np.isfinite(f) & (f > 0)
    if not ok.any():
        return None
    q = np.maximum(rv[ok], RV_FLOOR) / f[ok]
    return float(np.mean(q - np.log(q) - 1.0))


def auc(score: F, label: NDArray[np.bool_]) -> float | None:
    """P(score of a heavy day > score of another day), ties half; None without both kinds of day."""
    ok = np.isfinite(score)
    s, y = score[ok], label[ok]
    pos, neg = s[y], s[~y]
    if pos.size == 0 or neg.size == 0:
        return None
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (pos.size * neg.size))


def pause_gain(vol: F, pnl: F, paused: NDArray[np.bool_]) -> float | None:
    """Theta of the kept days minus theta of all days (both volume-weighted)."""
    tv, kv = float(vol.sum()), float(vol[~paused].sum())
    if tv <= 0 or kv <= 0:
        return None
    return float(pnl[~paused].sum() / kv - pnl.sum() / tv)


def pair_days(ds: Path, pair: str, start: str, end: str) -> tuple[str, dict[str, Any] | None]:
    tp, bp = ds / "trades" / f"{pair}.parquet", ds / "tob" / f"{pair}.parquet"
    if not (tp.exists() and bp.exists()):
        return pair, None
    tob, trades = pl.read_parquet(bp), pl.read_parquet(tp)
    vol, pnl = daily_maker(trades, tob, start, end)
    return pair, {"rv": daily_rv(tob, start, end).tolist(), "vol": vol.tolist(), "pnl": pnl.tolist()}


def evaluate(
    days: Mapping[str, Mapping[str, Any]], start: str, fit_start: str, test_start: str
) -> dict[str, Any]:
    d0 = date.fromisoformat(start)
    i_fit, i_test = (date.fromisoformat(fit_start) - d0).days, (date.fromisoformat(test_start) - d0).days
    panel = {p: np.array(r["rv"], dtype=np.float64) for p, r in days.items()}
    n = min(len(v) for v in panel.values())
    har = fit_har(panel, range(i_fit, i_test))
    out: dict[str, Any] = {"har": har, "pairs": {}}
    for p, r in days.items():
        rv, vol, pnl = panel[p], np.array(r["vol"]), np.array(r["pnl"])
        active = vol > 0
        heavy = np.zeros(n, dtype=bool)
        if active.sum() >= 10:
            cut = np.quantile(pnl[active], HEAVY_SHARE)
            heavy = active & (pnl <= cut)
        fit_rv = rv[i_fit:i_test]
        fit_rv = fit_rv[np.isfinite(fit_rv)]
        thr = float(np.quantile(fit_rv, PAUSE_QUANTILE)) if fit_rv.size else math.nan
        test = range(i_test, n)
        real = rv[i_test:n]
        res: dict[str, Any] = {"test_days": len(test), "heavy_test_days": int(heavy[i_test:n].sum())}
        tv, tp_ = vol[i_test:n], pnl[i_test:n]
        fs = {m: np.array([forecast(m, rv, d, har, p) for d in test]) for m in MODELS}
        common = np.isfinite(real)
        for f in fs.values():
            common &= np.isfinite(f) & (f > 0)
        res["qlike_days"] = int(common.sum())  # every model is scored on the same days
        for m in MODELS:
            f = fs[m]
            res[m] = {
                "qlike": qlike(real[common], f[common]),
                "auc_heavy": auc(f, heavy[i_test:n]),
                "pause_gain_bp": None if (g := pause_gain(tv, tp_, f >= thr)) is None else g * 1e4,
                "paused_days": int(np.sum(f >= thr)),
            }
        g = pause_gain(tv, tp_, np.nan_to_num(real, nan=-1.0) >= thr)
        res["ex_post"] = {
            "pause_gain_bp": None if g is None else g * 1e4,
            "paused_days": int(np.sum(real >= thr)),
        }
        out["pairs"][p] = res
    out["screen"] = screen(out["pairs"])
    return out


def _median(xs: Sequence[float]) -> float | None:
    return statistics.median(xs) if xs else None


def screen(pairs: Mapping[str, Any], boots: int = BOOTS, seed: int = SEED) -> dict[str, Any]:
    """Medians over pairs; HAR's QLIKE ratio to the better simple forecast with a bootstrap over pairs."""
    out: dict[str, Any] = {}
    for m in MODELS:
        out[m] = {
            "qlike": _median([r[m]["qlike"] for r in pairs.values() if r[m]["qlike"] is not None]),
            "auc_heavy": _median(
                [r[m]["auc_heavy"] for r in pairs.values() if r[m]["auc_heavy"] is not None]
            ),
            "pairs_with_auc": sum(r[m]["auc_heavy"] is not None for r in pairs.values()),
            "pause_gain_bp": _median(
                [r[m]["pause_gain_bp"] for r in pairs.values() if r[m]["pause_gain_bp"] is not None]
            ),
        }
    out["ex_post"] = {
        "pause_gain_bp": _median(
            [
                r["ex_post"]["pause_gain_bp"]
                for r in pairs.values()
                if r["ex_post"]["pause_gain_bp"] is not None
            ]
        )
    }
    simple = [m for m in MODELS if m != "har" and out[m]["qlike"] is not None]
    base = min(simple, key=lambda m: out[m]["qlike"]) if simple else None
    ratios = np.array(
        [
            r["har"]["qlike"] / r[base]["qlike"]
            for r in pairs.values()
            if base and r["har"]["qlike"] is not None and r[base]["qlike"]
        ]
    )
    decision: dict[str, Any] = {"baseline": base, "pairs": int(ratios.size)}
    if ratios.size:
        rng = np.random.default_rng(seed)
        meds = np.median(ratios[rng.integers(ratios.size, size=(boots, ratios.size))], axis=1)
        lo, hi = np.quantile(meds, [0.025, 0.975])
        gain_har, gain_base = out["har"]["pause_gain_bp"], out[base]["pause_gain_bp"] if base else None
        decision |= {
            "median_ratio": float(np.median(ratios)),
            "interval": [float(lo), float(hi)],
            "har_beats_simple": bool(np.median(ratios) < 1 and hi < 1),
            "extra_pause_gain_bp": None if gain_har is None or gain_base is None else gain_har - gain_base,
        }
        decision["worth_to_a_maker"] = bool(
            decision["har_beats_simple"]
            and decision["extra_pause_gain_bp"] is not None
            and decision["extra_pause_gain_bp"] >= MIN_GAIN_BP
        )
    out["decision"] = decision
    return out


def _f(x: float | None, fmt: str) -> str:
    return "n/a" if x is None else format(x, fmt)


def summarize(res: Mapping[str, Any]) -> str:
    sc = res["screen"]
    b = res["har"]["beta"]
    lines = [
        f"volatility forecasts for a maker's heavy days, test {res['test'][0]} .. {res['test'][1]}, "
        f"{len(res['pairs'])} pairs; HAR slopes (yesterday, 5 days, 22 days) "
        f"{b[0]:.2f} {b[1]:.2f} {b[2]:.2f}; medians over pairs; exploration data",
        "  model        QLIKE  AUC heavy (pairs)  pause gain bp",
    ]
    for m in MODELS:
        s = sc[m]
        lines.append(
            f"  {m:10} {_f(s['qlike'], '7.3f')}  {_f(s['auc_heavy'], '.3f'):>9} ({s['pairs_with_auc']:2d})  "
            f"{_f(s['pause_gain_bp'], '+8.2f')}"
        )
    lines.append(f"  ex post                                 {_f(sc['ex_post']['pause_gain_bp'], '+8.2f')}")
    d = sc["decision"]
    if "median_ratio" in d:
        lines.append(
            f"decision: HAR / {d['baseline']} QLIKE median {d['median_ratio']:.3f} "
            f"[{d['interval'][0]:.3f}, {d['interval'][1]:.3f}] over {d['pairs']} pairs -> "
            f"{'HAR better' if d['har_beats_simple'] else 'HAR not better'}; extra pause gain "
            f"{_f(d['extra_pause_gain_bp'], '+.2f')} bp -> "
            f"{'worth something to a maker' if d['worth_to_a_maker'] else 'not worth it to a maker'}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Volatility forecasts for a maker's heavy days.")
    p.add_argument("dataset")
    p.add_argument("--universe", default="configs/universe_U001.json")
    p.add_argument("--start", default=START)
    p.add_argument("--fit-start", default=FIT_START)
    p.add_argument("--test-start", default=TEST_START)
    p.add_argument("--end", default=EXPLORATION_END)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.end > EXPLORATION_END:
        print(f"refused: exploration stays before {EXPLORATION_END}")
        return 2
    uni = json.loads(Path(a.universe).read_text())
    pairs = [x for s in sorted(uni["research"], key=int) for x in uni["research"][s]]
    args = [(Path(a.dataset), x, a.start, a.end) for x in pairs]
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            done = list(ex.map(pair_days, *zip(*args, strict=True)))
    else:
        done = [pair_days(*x) for x in args]
    days = {x: r for x, r in done if r is not None}
    res = evaluate(days, a.start, a.fit_start, a.test_start)
    res |= {
        "period": [a.start, a.end],
        "fit": [a.fit_start, (date.fromisoformat(a.test_start) - timedelta(days=1)).isoformat()],
        "test": [a.test_start, (date.fromisoformat(a.end) - timedelta(days=1)).isoformat()],
        "missing": [x for x, r in done if r is None],
        "days": days,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(summarize(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
