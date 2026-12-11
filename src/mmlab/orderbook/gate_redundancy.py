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

Usage:
    python -m mmlab.orderbook.gate_redundancy --data data/interim/gatebook/dev_twin.parquet \\
        --out results/gatebook/redundancy.json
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


def r2_once(xb: F, xt: F, y: F, fit: Mask, with_base: bool, quad: bool) -> F:
    """Out-of-sample R^2 of each column of y: least squares fitted on the rows in fit, scored on the rest."""
    zb, zt = _standardise(xb, fit), _standardise(xt, fit)
    score = ~fit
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
    ys = y[score]
    sst = ((ys - ys.mean(axis=0)) ** 2).sum(axis=0)
    sse = np.zeros(y.shape[1])
    for s in range(0, len(y), CHUNK):
        m = score[s : s + CHUNK]
        if m.any():
            x = design(zb[s : s + CHUNK][m], zt[s : s + CHUNK][m], with_base, quad)
            sse += ((y[s : s + CHUNK][m] - x @ beta) ** 2).sum(axis=0)
    return np.asarray(np.where(sst > 0, 1.0 - sse / np.where(sst > 0, sst, 1.0), np.nan), dtype=np.float64)


def reading(share: float) -> str:
    if share >= ACTIVITY:
        return "activity"
    if share < NOT_ACTIVITY:
        return "not activity"
    return "mostly activity"


def measure(df: pl.DataFrame) -> dict[str, Any]:
    end = int(gd.DEV_END.timestamp() * 1000)
    sub = (
        df.filter(pl.col("t_ms") < end)
        .with_columns((pl.col("market") == "ETH_USDT").cast(pl.Float64).alias("eth"))
        .select("t_ms", *BASELINES, *TWIN, *TOPO)
        .drop_nulls()
        .drop_nans()
        .sort("t_ms")
    )
    xb = sub.select(BASELINES).to_numpy().astype(np.float64)
    xt = sub.select(TWIN).to_numpy().astype(np.float64)
    y = sub.select(TOPO).to_numpy().astype(np.float64)
    odd = (sub["t_ms"].to_numpy() // DAY_MS) % 2 == 1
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
        "rows": len(sub),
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


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="The full Gate order book, step 6: what the topology measured.")
    p.add_argument("--data", required=True, help="data/interim/gatebook/dev_twin.parquet")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    res = run(Path(a.data))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(compact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
