"""The full Gate order book, step 6: what the topology measured (docs/gatebook-plan.md).

Descriptive, registered after the track closed. On the development rows of step 4
(data/interim/gatebook/dev_twin.parquet), for each of the 29 topological features, the share of its variance
that plain columns explain out of sample (R^2):

- twin: the 14 plain statistics of the top-of-book cloud, linear;
- twin2: the same with their squares and pairwise products (119 terms);
- all: the 22 baselines and the 14 statistics, linear;
- all2: the 22 baselines, linear, and the 14 statistics with their squares and products (141 terms).

Each is an ordinary least-squares fit with an intercept on columns standardised on the fitting rows, fitted on
the rows of odd UTC days and scored on the rows of even ones, and the reverse; the share is the mean of the
two. A row lacking any of these columns is left out. Nothing at or after the first held-out instant is read.
No forecast is fitted and nothing is tested.

Step 7 (`--step7`), registered after the result of step 6, looks for the cause of its failure (the extreme
values of the plain statistics on the scoring half, the share of the error of `all2` in its worst rows, the
condition of its Gram matrix) and measures the shares again where nothing can extrapolate: gradient-boosted
trees on the raw columns (`gb_twin`, `gb_all`, the reading; `gb_all_ns` with the normal scores of each
feature as target), and the four designs of step 6 on normal scores of every column (`ns_*`).

Usage:
    python -m mmlab.orderbook.gate_redundancy --data data/interim/gatebook/dev_twin.parquet \\
        --out results/gatebook/redundancy.json
    python -m mmlab.orderbook.gate_redundancy --step7 --data data/interim/gatebook/dev_twin.parquet \\
        --out results/gatebook/redundancy7.json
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
import xgboost as xgb
from numpy.typing import NDArray
from scipy.special import ndtri
from scipy.stats import rankdata

from mmlab.orderbook import gate_dataset as gd

F = NDArray[np.float64]
Mask = NDArray[np.bool_]

BASELINES = (*gd.BASE, *gd.BASE_LONG, "eth")
TWIN = gd.TWIN
TOPO = gd.TOPO
# design: (with the baselines, with the squares and pairwise products of the plain statistics)
DESIGNS = {"twin": (False, False), "twin2": (False, True), "all": (True, False), "all2": (True, True)}
FAMILIES = {
    "profile_total": tuple(c for c in TOPO[:16] if c.endswith("_total")),
    "profile_other": tuple(c for c in TOPO[:16] if not c.endswith("_total")),
    "alpha_h0": tuple(c for c in TOPO if c.startswith("alpha_h0")),
    "alpha_h1": tuple(c for c in TOPO if c.startswith("alpha_h1")),
    "top_h0": tuple(c for c in TOPO if c.startswith("top_h0")),
    "top_h1": tuple(c for c in TOPO if c.startswith("top_h1")),
}
READ_ON = "all2"
ACTIVITY = 0.9  # a share at least this large: the feature is activity in these data
NOT_ACTIVITY = 0.5  # below this: at least half of its variance is not activity as these columns describe it
DAY_MS = 86_400_000
CHUNK = 50_000
RIDGE = 1e-10  # relative to the mean diagonal of the Gram matrix; only for numerical safety
# step 7
WORST = 0.001  # the worst share of scoring rows whose part of the error is reported
READ_ON_7 = "gb_all"
TREE_ROUNDS = 300
TREE_PARAMS: dict[str, Any] = {
    "objective": "reg:squarederror",
    "eta": 0.1,
    "max_depth": 6,
    "min_child_weight": 20.0,
    "lambda": 1.0,
    "tree_method": "hist",
    "verbosity": 0,
}
TREE_THREADS = 16
SEED_TREES = 20261230


def expand(z: F, quad: bool) -> F:
    """The standardised plain statistics, with their squares and pairwise products when quad."""
    if not quad:
        return z
    i, j = np.triu_indices(z.shape[1])
    return np.hstack([z, z[:, i] * z[:, j]])


def design(zb: F, zt: F, with_base: bool, quad: bool) -> F:
    parts = [np.ones((len(zt), 1)), *([zb] if with_base else []), expand(zt, quad)]
    return np.hstack(parts)


def _standardise(x: F, fit: Mask) -> F:
    mu = x[fit].mean(axis=0)
    sd = x[fit].std(axis=0)
    return (x - mu) / np.where(sd > 0, sd, 1.0)


def fit_ls(zb: F, zt: F, y: F, fit: Mask, with_base: bool, quad: bool) -> tuple[F, F]:
    """Least-squares coefficients on the rows in fit, and the Gram matrix they came from."""
    width = design(zb[:1], zt[:1], with_base, quad).shape[1]
    g = np.zeros((width, width))
    b = np.zeros((width, y.shape[1]))
    for s in range(0, len(y), CHUNK):
        m = fit[s : s + CHUNK]
        if m.any():
            x = design(zb[s : s + CHUNK][m], zt[s : s + CHUNK][m], with_base, quad)
            g += x.T @ x
            b += x.T @ y[s : s + CHUNK][m]
    beta = np.linalg.solve(g + RIDGE * np.trace(g) / width * np.eye(width), b)
    return np.asarray(beta, dtype=np.float64), g


def squared_errors(zb: F, zt: F, y: F, beta: F, rows: Mask, with_base: bool, quad: bool) -> F:
    """Squared errors of the fitted map on the rows in rows, in their order."""
    out = []
    for s in range(0, len(y), CHUNK):
        m = rows[s : s + CHUNK]
        if m.any():
            x = design(zb[s : s + CHUNK][m], zt[s : s + CHUNK][m], with_base, quad)
            out.append((y[s : s + CHUNK][m] - x @ beta) ** 2)
    return np.vstack(out) if out else np.zeros((0, y.shape[1]))


def r2_once(xb: F, xt: F, y: F, fit: Mask, with_base: bool, quad: bool) -> F:
    """Out-of-sample R^2 of each column of y: least squares fitted on the rows in fit, scored on the rest."""
    zb, zt = _standardise(xb, fit), _standardise(xt, fit)
    score = ~fit
    beta, _ = fit_ls(zb, zt, y, fit, with_base, quad)
    ys = y[score]
    sst = ((ys - ys.mean(axis=0)) ** 2).sum(axis=0)
    sse = squared_errors(zb, zt, y, beta, score, with_base, quad).sum(axis=0)
    return np.asarray(np.where(sst > 0, 1.0 - sse / np.where(sst > 0, sst, 1.0), np.nan), dtype=np.float64)


def reading(share: float) -> str:
    if share >= ACTIVITY:
        return "activity"
    if share < NOT_ACTIVITY:
        return "not activity"
    return "mostly activity"


def rows(df: pl.DataFrame) -> tuple[F, F, F, NDArray[np.int64]]:
    """Baselines, plain statistics, topological features and times of the development rows with every
    column, in time order."""
    end = int(gd.DEV_END.timestamp() * 1000)
    sub = (
        df.filter(pl.col("t_ms") < end)
        .with_columns((pl.col("market") == "ETH_USDT").cast(pl.Float64).alias("eth"))
        .select("t_ms", *BASELINES, *TWIN, *TOPO)
        .drop_nulls()
        .drop_nans()
        .sort("t_ms")
    )
    return (
        sub.select(BASELINES).to_numpy().astype(np.float64),
        sub.select(TWIN).to_numpy().astype(np.float64),
        sub.select(TOPO).to_numpy().astype(np.float64),
        sub["t_ms"].to_numpy().astype(np.int64),
    )


def measure(df: pl.DataFrame) -> dict[str, Any]:
    xb, xt, y, t = rows(df)
    odd = (t // DAY_MS) % 2 == 1
    shares: dict[str, F] = {}
    for name, (with_base, quad) in DESIGNS.items():
        shares[name] = 0.5 * (
            r2_once(xb, xt, y, odd, with_base, quad) + r2_once(xb, xt, y, ~odd, with_base, quad)
        )
    features = {
        c: {name: float(v[k]) for name, v in shares.items()} | {"reading": reading(float(shares[READ_ON][k]))}
        for k, c in enumerate(TOPO)
    }
    families = {
        f: {name: float(np.median([features[c][name] for c in cs])) for name in DESIGNS}
        | {"features": list(cs)}
        for f, cs in FAMILIES.items()
    }
    return {
        "config": {
            "baselines": list(BASELINES),
            "twin": list(TWIN),
            "topology": list(TOPO),
            "designs": {k: {"baselines": a, "squares_and_products": b} for k, (a, b) in DESIGNS.items()},
            "split": "fit on odd UTC days, score on even ones, and the reverse; mean of the two",
            "read_on": READ_ON,
            "activity": ACTIVITY,
            "not_activity": NOT_ACTIVITY,
        },
        "rows": len(y),
        "rows_by_market": {
            "BTC_USDT": int((xb[:, -1] == 0).sum()),
            "ETH_USDT": int((xb[:, -1] == 1).sum()),
        },
        "rows_fit_odd": int(odd.sum()),
        "features": features,
        "families": families,
        "readings": {
            r: [c for c in TOPO if features[c]["reading"] == r]
            for r in ("activity", "mostly activity", "not activity")
        },
    }


def run(path: Path) -> dict[str, Any]:
    cols = ["t_ms", "market", *[c for c in BASELINES if c != "eth"], *TWIN, *TOPO]
    return measure(pl.read_parquet(path, columns=cols))


def compact(res: dict[str, Any]) -> str:
    names = list(DESIGNS)
    lines = [f"rows {res['rows']} ({', '.join(f'{k} {v}' for k, v in res['rows_by_market'].items())})"]
    lines.append("family            " + "  ".join(f"{n:>6}" for n in names))
    for f, v in res["families"].items():
        lines.append(f"{f:<17} " + "  ".join(f"{v[n]:>6.3f}" for n in names))
    lines.append("feature           " + "  ".join(f"{n:>6}" for n in names) + "  reading")
    for c, v in res["features"].items():
        lines.append(f"{c:<17} " + "  ".join(f"{v[n]:>6.3f}" for n in names) + f"  {v['reading']}")
    for r, cs in res["readings"].items():
        lines.append(f"{r}: {len(cs)}")
    return "\n".join(lines)


# ---------------------------------------------------------------- step 7


def normal_scores(x: F) -> F:
    """Each column replaced by the normal quantile of its mid-rank (ties share their mean rank)."""
    n = len(x)
    out = np.empty_like(x)
    for j in range(x.shape[1]):
        out[:, j] = ndtri((rankdata(x[:, j], method="average") - 0.5) / n)
    return out


def _day(t_ms: int) -> str:
    return str(np.datetime64(t_ms // DAY_MS, "D"))


def diagnose(xb: F, xt: F, y: F, t: NDArray[np.int64], odd: Mask) -> dict[str, Any]:
    """For each direction of the split of step 6: the largest standardised value of each plain statistic on
    the scoring half (and on the fitting half), the condition of the Gram matrix of `all2`, and for each
    topological feature its `all2` share in that direction, the part of its error in the worst WORST of
    the scoring rows, and the plain statistic most often extreme in those rows."""
    out: dict[str, Any] = {}
    for name, fit in (("fit_odd_score_even", odd), ("fit_even_score_odd", ~odd)):
        score = ~fit
        zb, zt = _standardise(xb, fit), _standardise(xt, fit)
        zs, ts = np.abs(zt[score]), t[score]
        extremes = {}
        for j, c in enumerate(TWIN):
            k = int(np.argmax(zs[:, j]))
            extremes[c] = {
                "max_abs_z_scoring": float(zs[k, j]),
                "day": _day(int(ts[k])),
                "max_abs_z_fitting": float(np.abs(zt[fit, j]).max()),
            }
        beta, g = fit_ls(zb, zt, y, fit, True, True)
        err = squared_errors(zb, zt, y, beta, score, True, True)
        ys = y[score]
        sst = ((ys - ys.mean(axis=0)) ** 2).sum(axis=0)
        n_worst = max(1, int(np.ceil(WORST * len(err))))
        features = {}
        for k, c in enumerate(TOPO):
            order = np.argsort(err[:, k])[::-1][:n_worst]
            top = np.bincount(np.argmax(zs[order], axis=1), minlength=len(TWIN))
            features[c] = {
                "all2": float(1.0 - err[:, k].sum() / sst[k]) if sst[k] > 0 else float("nan"),
                "worst_error_share": float(err[order, k].sum() / err[:, k].sum())
                if err[:, k].sum() > 0
                else 0.0,
                "worst_extreme_statistic": TWIN[int(np.argmax(top))],
                "worst_extreme_share": float(np.max(top) / n_worst),
                "worst_median_max_abs_z": float(np.median(zs[order].max(axis=1))),
            }
        out[name] = {
            "rows_scored": int(score.sum()),
            "gram_log10_condition": float(np.log10(np.linalg.cond(g))),
            "extremes": extremes,
            "features": features,
        }
    return out


def tree_r2(x: F, y: F, fit: Mask, rounds: int, seed: int) -> F:
    """Out-of-sample R^2 of each column of y from gradient-boosted trees fitted on the rows in fit."""
    score = ~fit
    dtr = xgb.DMatrix(x[fit])
    dte = xgb.DMatrix(x[score])
    params = TREE_PARAMS | {"nthread": TREE_THREADS, "seed": seed}
    out = np.empty(y.shape[1])
    for k in range(y.shape[1]):
        dtr.set_label(y[fit, k])
        booster = xgb.train(params, dtr, num_boost_round=rounds)
        pred = np.asarray(booster.predict(dte), dtype=np.float64)
        ys = y[score, k]
        sst = float(((ys - ys.mean()) ** 2).sum())
        out[k] = 1.0 - float(((ys - pred) ** 2).sum()) / sst if sst > 0 else np.nan
    return out


def measure7(df: pl.DataFrame, rounds: int = TREE_ROUNDS) -> dict[str, Any]:
    xb, xt, y, t = rows(df)
    odd = (t // DAY_MS) % 2 == 1
    diagnosis = diagnose(xb, xt, y, t, odd)
    nb, nt, ny = normal_scores(xb), normal_scores(xt), normal_scores(y)
    shares: dict[str, F] = {}
    for name, (with_base, quad) in DESIGNS.items():
        shares[f"ns_{name}"] = 0.5 * (
            r2_once(nb, nt, ny, odd, with_base, quad) + r2_once(nb, nt, ny, ~odd, with_base, quad)
        )
    for name, x, target in (
        ("gb_twin", xt, y),
        ("gb_all", np.hstack([xb, xt]), y),
        ("gb_all_ns", np.hstack([xb, xt]), ny),
    ):
        shares[name] = 0.5 * (
            tree_r2(x, target, odd, rounds, SEED_TREES) + tree_r2(x, target, ~odd, rounds, SEED_TREES + 1)
        )
    features = {
        c: {name: float(v[k]) for name, v in shares.items()}
        | {"reading": reading(float(shares[READ_ON_7][k]))}
        for k, c in enumerate(TOPO)
    }
    families = {
        f: {name: float(np.median([features[c][name] for c in cs])) for name in shares}
        | {"features": list(cs)}
        for f, cs in FAMILIES.items()
    }
    return {
        "config": {
            "worst": WORST,
            "normal_scores": "normal quantile of the mid-rank of each column over all development rows",
            "trees": "gb_twin and gb_all: raw columns, raw feature; gb_all_ns: raw columns, normal scores",
            "tree_params": TREE_PARAMS,
            "tree_rounds": rounds,
            "seed": SEED_TREES,
            "read_on": READ_ON_7,
            "activity": ACTIVITY,
            "not_activity": NOT_ACTIVITY,
        },
        "rows": len(y),
        "diagnosis": diagnosis,
        "features": features,
        "families": families,
        "readings": {
            r: [c for c in TOPO if features[c]["reading"] == r]
            for r in ("activity", "mostly activity", "not activity")
        },
    }


def run7(path: Path, rounds: int = TREE_ROUNDS) -> dict[str, Any]:
    cols = ["t_ms", "market", *[c for c in BASELINES if c != "eth"], *TWIN, *TOPO]
    return measure7(pl.read_parquet(path, columns=cols), rounds)


def compact7(res: dict[str, Any]) -> str:
    lines = [f"rows {res['rows']}"]
    for d, v in res["diagnosis"].items():
        lines.append(f"{d}: Gram log10 condition {v['gram_log10_condition']:.1f}")
        top = sorted(v["extremes"].items(), key=lambda kv: -kv[1]["max_abs_z_scoring"])[:5]
        for c, e in top:
            lines.append(
                f"  {c:<12} max |z| scoring {e['max_abs_z_scoring']:>10.1f} on {e['day']}"
                f" (fitting {e['max_abs_z_fitting']:.1f})"
            )
        for c in FAMILIES["top_h0"] + FAMILIES["top_h1"]:
            f = v["features"][c]
            lines.append(
                f"  {c:<17} all2 {f['all2']:>9.3f}  worst {WORST:.1%} of rows:"
                f" {f['worst_error_share']:.1%} of error,"
                f" extreme {f['worst_extreme_statistic']} in {f['worst_extreme_share']:.0%}"
            )
    names = [n for n in next(iter(res["features"].values())) if n != "reading"]
    lines.append("family            " + "  ".join(f"{n:>9}" for n in names))
    for fam, v in res["families"].items():
        lines.append(f"{fam:<17} " + "  ".join(f"{v[n]:>9.3f}" for n in names))
    lines.append("feature           " + "  ".join(f"{n:>9}" for n in names) + "  reading")
    for c, v in res["features"].items():
        lines.append(f"{c:<17} " + "  ".join(f"{v[n]:>9.3f}" for n in names) + f"  {v['reading']}")
    for r, cs in res["readings"].items():
        lines.append(f"{r}: {len(cs)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="The full Gate order book, steps 6 and 7: what the topology measured."
    )
    p.add_argument("--data", required=True, help="data/interim/gatebook/dev_twin.parquet")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--step7", action="store_true", help="step 7: the cause of the failure of step 6, and trees"
    )
    p.add_argument("--rounds", type=int, default=TREE_ROUNDS, help="boosting rounds (step 7)")
    a = p.parse_args(argv)
    if a.step7:
        res = run7(Path(a.data), a.rounds)
        text = compact7(res)
    else:
        res = run(Path(a.data))
        text = compact(res)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
