"""Step 17 of docs/vortex-plan.md: which of the two links between the imbalances does the tick change?

x is the class of the imbalance at the best price, y that of the band behind it. While the best prices stand,
the mean change of x per move is regressed on x and y, and so is that of y:

    E dx = .. x + beta y,    E dy = alpha x + .. y.

beta is how the best price follows the band and alpha how the band follows the best price. Their difference is
the area by construction; which of the two goes with the tick is not. The change of each imbalance is then
split into the part made by added and the part made by removed volume.

Usage:
    python -m mmlab.mftda.vortex_link --root data/raw/gate_vortex --workers 8 \\
        --parts data/raw/gate_vortex_parts17 --out results/mftda/vortex_link.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmlab.data_ingestion import bybit_book_file as bb
from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_reach as rc
from mmlab.mftda import vortex_turn as vt
from mmlab.mftda import vortex_venue as vv
from mmlab.mftda import vortex_wide as vw

F = NDArray[np.float64]

START = date(2023, 4, 3)
LENGTH = 24
FIT = (2, 8, 14, 20)
CONTRACTS = (*rc.OLD, *rc.NEW)
CLASSES = ("small", "between", "large")

STATE = np.arange(25)
X, Y = STATE // 5 - 2.0, STATE % 5 - 2.0

# the readings fixed before the run (docs/vortex-plan.md, step 17)
CLASS_MIN = 10
POSITIVE, FLAT = 0.8, 0.25  # W1
FALL, NEAR, OPPOSITE = -0.5, 0.5, 2 / 3  # W2
MOST = 0.7  # W3, W4
TIME_MIN = 600.0  # seconds of each age that W4 needs


def split_days() -> tuple[list[str], list[str]]:
    d = [(START + timedelta(days=i)).isoformat() for i in range(LENGTH)]
    return [d[i] for i in FIT], [x for i, x in enumerate(d) if i not in FIT]


def links(counts: NDArray[Any]) -> tuple[float, float]:
    """beta and alpha in classes per 1,000 moves, from the counts of the moves between the 25 states."""
    w = counts / counts.sum()
    o = w.sum(axis=1)
    x, y = X - o @ X, Y - o @ Y
    dx, dy = (w * (X[None] - X[:, None])).sum(axis=1), (w * (Y[None] - Y[:, None])).sum(axis=1)
    g = np.array([[o @ x**2, o @ (x * y)], [o @ (x * y), o @ y**2]])
    beta = np.linalg.solve(g, [dx @ x, dx @ y])[1]
    alpha = np.linalg.solve(g, [dy @ x, dy @ y])[0]
    return 1000.0 * float(beta), 1000.0 * float(alpha)


def jackknife(days: Sequence[NDArray[Any]]) -> tuple[float, float]:
    """Standard errors of beta and alpha from leaving out one day at a time."""
    total, n = np.sum(days, axis=0), len(days)
    v = np.array([links(total - d) for d in days])
    se = np.sqrt((n - 1) / n * ((v - v.mean(axis=0)) ** 2).sum(axis=0))
    return float(se[0]), float(se[1])


def by_orders(days: Sequence[dict[str, Any]]) -> dict[str, float]:
    """beta and alpha of the imbalances themselves (per 1,000 messages), by added and by removed volume. The
    own side enters with its cube, since added volume brings an imbalance back not quite linearly."""
    g = np.sum([d["gram"] for d in days], axis=0)
    c = np.sum([d["cross"] for d in days], axis=0)
    out = {}
    for name, use, cols in (("beta", [0, 1, 2, 3], (0, 1)), ("alpha", [0, 3, 4, 1], (2, 3))):
        b = np.linalg.solve(g[np.ix_(use, use)], c[np.ix_(use, cols)])[-1]
        out[f"{name}_added"], out[f"{name}_removed"] = 1000.0 * float(b[0]), 1000.0 * float(b[1])
    return out


def by_age(days: Sequence[list[list[float]]]) -> dict[str, list[float | None]]:
    """Seconds and the correlation of x and y, by the time since the last change of a best price."""
    s = np.sum(days, axis=0)
    rho: list[float | None] = []
    for w, a, b, aa, bb_, ab in s:
        va, vb = (aa / w - (a / w) ** 2, bb_ / w - (b / w) ** 2) if w > 0 else (0.0, 0.0)
        rho.append(float((ab / w - a * b / w**2) / np.sqrt(va * vb)) if va > 0 and vb > 0 else None)
    return {"seconds": [float(r[0]) for r in s], "rho": rho}


def contract(name: str, root: Path, base: str, workers: int, seed: Sequence[int]) -> dict[str, Any]:
    fit_days, test_days = split_days()
    symbol = f"{name}USDT"
    fit = vc._map(vv._day, [(symbol, d, str(root), base, None) for d in fit_days], workers)
    good = [r for r in fit if r["ok"]]
    info: dict[str, Any] = {"fit_skipped": vw._errors(fit), "enters": False}
    if len(good) < 3:
        return info
    grid = vv.make_grid(good)
    bp = float(np.median([r["tick_bp"] for r in good]))
    info.update(grid=grid, fit_tick_bp=bp, tick_class=rc.tick_class(bp))
    jobs = [(symbol, d, str(root), base, grid | {"orders": True}) for d in test_days]
    res = vc._map(vv._day, jobs, workers)
    ok = [r for r in res if r["ok"]]
    ticks = Counter(r["tick"] for r in [*good, *ok])
    info.update(skipped=vw._errors(res), ticks=dict(ticks))
    if len(ok) < vv.ENTER * len(res) or len(ticks) != 1:
        return info
    counts = [np.asarray(r["counts"], dtype=np.float64) for r in ok]
    beta, alpha = links(np.sum(counts, axis=0))
    info |= vv.measure({r["day"]: r["counts"] for r in ok}, float(np.mean([r["spread"] for r in ok])), seed)
    return info | {
        "enters": True,
        "tick_bp": float(np.median([r["tick_bp"] for r in ok])),
        "beta": beta,
        "alpha": alpha,
        "se": jackknife(counts),
        "orders": by_orders([r["orders"] for r in ok]),
        "ages": by_age([r["ages"] for r in ok]),
    }


def score(ms: dict[str, Any]) -> dict[str, Any]:
    on = [r for r in ms.values() if r["enters"]]
    kind = {c: [r for r in on if r["tick_class"] == c] for c in CLASSES}
    size = {c: len(v) for c, v in kind.items()}
    if min(size["small"], size["large"]) < CLASS_MIN:
        return {"outcome": "not tested", "entered": size}
    tick, beta, alpha = (np.array([r[k] for r in on]) for k in ("tick_bp", "beta", "alpha"))
    rho = {n: float(vt.ranks(v) @ vt.ranks(tick)) for n, v in (("beta", beta), ("alpha", alpha))}
    median = {
        c: {k: float(np.median([r[k] for r in v])) for k in ("beta", "alpha")} for c, v in kind.items() if v
    }
    positive = {c: [int(sum(r["beta"] > 0 for r in v)), len(v)] for c, v in kind.items()}
    opposite = int(sum(r["beta"] * r["alpha"] < 0 for r in kind["large"]))
    w1 = all(k >= POSITIVE * n for k, n in positive.values()) and abs(rho["beta"]) <= FLAT
    near = abs(median["large"]["alpha"]) <= NEAR * abs(median["large"]["beta"])
    w2 = rho["alpha"] <= FALL and near and opposite < OPPOSITE * size["large"]
    added = {
        c: [int(sum(r["orders"]["beta_added"] > r["orders"]["beta_removed"] for r in v)), len(v)]
        for c, v in kind.items()
    }
    a_all, n_all = (sum(v[i] for v in added.values()) for i in (0, 1))
    w3 = a_all >= MOST * n_all and all(2 * k > n for k, n in added.values() if n)
    removed = a_all <= (1 - MOST) * n_all and all(2 * k < n for k, n in added.values() if n)
    grown = [
        r["ages"]["rho"][-1] > r["ages"]["rho"][0]
        for r in kind["large"]
        if min(r["ages"]["seconds"][0], r["ages"]["seconds"][-1]) >= TIME_MIN
        and None not in (r["ages"]["rho"][0], r["ages"]["rho"][-1])
    ]
    w4 = len(grown) >= CLASS_MIN and sum(grown) >= MOST * len(grown)
    if w1 and w2:
        outcome = "the tick changes one link"
    elif rho["alpha"] <= FALL:
        outcome = "the tick changes the link from the best price to the band, and not only as said"
    else:
        outcome = "the picture of one link fails"
    return {
        "W1": bool(w1),
        "W2": bool(w2),
        "W3": bool(w3),
        "W4": bool(w4),
        "entered": size,
        "rank_with_tick": rho,
        "median": median,
        "beta_positive": positive,
        "opposite_large": [opposite, size["large"]],
        "beta_more_by_added": added,
        "beta_made_by": "added volume" if w3 else "removed volume" if removed else "both or unclear",
        "rho_grows_with_age": [int(sum(grown)), len(grown)],
        "outcome": outcome,
    }


def run(
    root: Path, parts: Path, base: str = bb.BASE_URL, workers: int = 1, seed: int = 20270203
) -> dict[str, Any]:
    parts.mkdir(parents=True, exist_ok=True)
    ms: dict[str, Any] = {}
    for i, m in enumerate(CONTRACTS):
        part = parts / f"{m}.json"
        if not part.exists():
            t0 = time.time()
            tmp = part.with_suffix(".tmp")
            tmp.write_text(json.dumps(contract(m, root, base, workers, (seed, i))))
            tmp.replace(part)
            print(f"{m}: done in {time.time() - t0:.0f} s", flush=True)
        ms[m] = json.loads(part.read_text())
    return {"days": split_days()[1], "markets": ms, "score": score(ms)}


def report(res: dict[str, Any]) -> str:
    lines = [
        "contract | tick bp | beta (se) | alpha (se) | beta by added, removed | alpha by added, removed | "
        "correlation by age < 1, 10, 60, > 60 s | area"
    ]
    rows = {m: r for m, r in res["markets"].items() if r["enters"]}
    for m, r in sorted(rows.items(), key=lambda x: float(x[1]["tick_bp"])):
        o = r["orders"]
        ages = " ".join("  nan" if v is None else f"{v:+.2f}" for v in r["ages"]["rho"])
        lines.append(
            f"{m:>7} | {r['tick_bp']:5.2f} | {r['beta']:+6.1f} ({r['se'][0]:.1f}) | "
            f"{r['alpha']:+6.1f} ({r['se'][1]:.1f}) | {o['beta_added']:+.3f} {o['beta_removed']:+.3f} | "
            f"{o['alpha_added']:+.3f} {o['alpha_removed']:+.3f} | {ages} | {r['turn']['area']:+6.1f}"
        )
    for m, r in res["markets"].items():
        if not r["enters"]:
            lines.append(f"{m:>7} | does not enter {r['fit_skipped']} {r.get('skipped')} {r.get('ticks')}")
    return "\n".join([*lines, json.dumps(res["score"])])


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--parts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    t0 = time.time()
    res = run(args.root, args.parts, workers=args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(report(res))
    print(f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
