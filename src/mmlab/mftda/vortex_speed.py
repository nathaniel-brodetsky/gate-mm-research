"""Step 16 of docs/vortex-plan.md: does the quicker of the two imbalances lead?

The picture to be tested: a hidden pressure z acts on the imbalance x at the best price and on the imbalance y
in the band. Each follows it at a speed of its own and is shaken by its own noise,

    dz = -g z dt + noise,   dx = kx (a z - x) dt + noise,   dy = ky (b z - y) dt + noise.

Then the area swept in unit time has the sign of a b (kx - ky): the quicker one leads. The speeds are found
from the two autocorrelations and the symmetric part of the cross-correlation. None of these changes when
time is reversed, and the area changes its sign, so they do not hold the answer.

Usage:
    python -m mmlab.mftda.vortex_speed --root data/raw/gate_vortex --workers 8 \\
        --parts data/raw/gate_vortex_parts16 --out results/mftda/vortex_speed.json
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
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import least_squares

from mmlab.data_ingestion import bybit_book_file as bb
from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_reach as rc
from mmlab.mftda import vortex_turn as vt
from mmlab.mftda import vortex_venue as vv
from mmlab.mftda import vortex_wide as vw

F = NDArray[np.float64]

START = date(2023, 6, 5)
LENGTH = 24
FIT = (2, 8, 14, 20)
CONTRACTS = (*rc.OLD, *rc.NEW)

LAGS = vv.LAGS  # of 100 ms
SECONDS = LAGS * 0.1
PAIRS_MIN = 1000
STARTS = ((0, 0, -2), (1, -1, -2), (-1, 1, -2), (0, 0, 0), (1, -1, 0), (-1, 1, 0))
KINDS = ("model", "integral", "ar1", "turnover")  # the first one decides

# the readings fixed before the run (docs/vortex-plan.md, step 16)
ALPHA = 0.01
CLASS_MIN = 10
RIGHT, STOP, BETWEEN = 0.85, 0.70, 0.75  # V1, the rule to stop, V2
PARTIAL, FALL = 0.3, -0.5  # V3, V4
PERMUTATIONS = 99_999


def split_days() -> tuple[list[str], list[str]]:
    d = [(START + timedelta(days=i)).isoformat() for i in range(LENGTH)]
    return [d[i] for i in FIT], [x for i, x in enumerate(d) if i not in FIT]


def correlations(days: Sequence[dict[str, list[float]]]) -> tuple[F, F, F, F]:
    """Pairs at every lag, the two autocorrelations and the symmetric cross-correlation."""
    s = {k: np.sum([d[k] for d in days], axis=0) for k in days[0]}
    vx, vy = np.sqrt(s["x0"] * s["x1"]), np.sqrt(s["y0"] * s["y1"])
    return s["n"], s["xx"] / vx, s["yy"] / vy, s["xy"] / np.sqrt(vx * vy)


def model(p: F) -> tuple[F, float, float]:
    """The three correlations of the picture at all lags, and the parts of the variances that z explains."""
    kx, ky, g = np.exp(p[:3])
    a, b = p[3], p[4]
    vx, vy = a * a * kx / (kx + g), b * b * ky / (ky + g)
    k = np.array([[g, 0.0, 0.0], [-kx * a, kx, 0.0], [-ky * b, 0.0, ky]])
    s = solve_continuous_lyapunov(-k, -2 * np.diag([g, kx * (1 - vx), ky * (1 - vy)]))
    w, q = np.linalg.eig(k)
    e = np.exp(-np.outer(SECONDS, w))
    c = np.real(np.einsum("ij,tj,jk->tik", q, e, np.linalg.solve(q, s.astype(complex))))
    return np.r_[c[:, 1, 1], c[:, 2, 2], (c[:, 1, 2] + c[:, 2, 1]) / 2], float(vx), float(vy)


def fit_model(n: F, cx: F, cy: F, cs: F) -> dict[str, float]:
    use = n >= PAIRS_MIN
    weight = np.tile(np.sqrt(np.where(use, n, 0.0) / n[0]), 3)
    data = np.where(np.tile(use, 3), np.nan_to_num(np.r_[cx, cy, cs]), 0.0)

    def rest(p: F) -> F:
        try:
            m, vx, vy = model(p)
        except (np.linalg.LinAlgError, ValueError):
            return np.full(len(data) + 2, 10.0)
        r = np.r_[(m - data) * weight, 10 * max(vx - 1, 0.0), 10 * max(vy - 1, 0.0)]
        return r if np.isfinite(r).all() else np.full(len(data) + 2, 10.0)

    bounds = ([-7.0] * 3 + [-3.0] * 2, [4.0] * 3 + [3.0] * 2)
    best = min(
        (least_squares(rest, [*s, 0.5, 0.5], bounds=bounds, max_nfev=300) for s in STARTS),
        key=lambda r: float(r.cost),
    )
    kx, ky, g = np.exp(best.x[:3])
    return {
        "best": float(kx),
        "band": float(ky),
        "pressure": float(g),
        "load_best": float(best.x[3]),
        "load_band": float(best.x[4]),
        "cost": float(best.cost),
    }


def speeds(days: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    n, cx, cy, cs = correlations([d["lags"] for d in days])
    use = n >= PAIRS_MIN
    one = int(np.flatnonzero(LAGS == 10)[0])
    out = {"model": fit_model(n, cx, cy, cs)}
    for name, c in (("best", cx), ("band", cy)):
        area = float(np.trapezoid(c[use], SECONDS[use]))
        out.setdefault("integral", {})[name] = 1 / area if area > 0 else float("inf")
        ok = use[one] and c[one] > 0
        out.setdefault("ar1", {})[name] = float(-np.log(min(c[one], 1.0))) if ok else float("inf")
        flow = sum(d["turnover"][name][0] for d in days)
        out.setdefault("turnover", {})[name] = flow / sum(d["turnover"][name][1] for d in days)
    return out


def said(s: dict[str, float]) -> int:
    """+1 if the best price is the quicker, -1 if the band is. With loads of opposite sign the area turns."""
    side = np.sign(s["best"] - s["band"])
    return int(side * np.sign(s.get("load_best", 1.0) * s.get("load_band", 1.0)))


def contract(name: str, root: Path, base: str, workers: int, seed: Sequence[int]) -> dict[str, Any]:
    fit_days, test_days = split_days()
    symbol = f"{name}USDT"
    fit = vc._map(vv._day, [(symbol, d, str(root), base, None) for d in fit_days], workers)
    good = [r for r in fit if r["ok"]]
    info: dict[str, Any] = {"fit_skipped": vw._errors(fit), "enters": False}
    if len(good) < 3:
        return info
    grid = vv.make_grid(good)
    again = [(symbol, r["day"], str(root), base, grid | {"speed": True}) for r in good]
    slow = [r for r in vc._map(vv._day, again, workers) if r["ok"]]
    bp = float(np.median([r["tick_bp"] for r in good]))
    info.update(grid=grid, fit_tick_bp=bp, tick_class=rc.tick_class(bp))
    if len(slow) < 3:
        return info
    info["fit_one_tick"] = float(np.mean([r["spread"] for r in good]))
    info["speeds"] = speeds(slow)
    info["said"] = {k: said(info["speeds"][k]) for k in KINDS}
    info["correlations"] = [c.tolist() for c in correlations([r["lags"] for r in slow])]
    res = vc._map(vv._day, [(symbol, d, str(root), base, grid) for d in test_days], workers)
    ok = [r for r in res if r["ok"]]
    ticks = Counter(r["tick"] for r in [*good, *ok])
    info.update(skipped=vw._errors(res), ticks=dict(ticks))
    if len(ok) < vv.ENTER * len(res) or len(ticks) != 1:
        return info
    info["enters"] = True
    info["tick_bp"] = float(np.median([r["tick_bp"] for r in ok]))
    return info | vv.measure(
        {r["day"]: r["counts"] for r in ok}, float(np.mean([r["spread"] for r in ok])), seed
    )


def partial_rank(x: F, y: F, z: F, seed: int) -> dict[str, float]:
    """Rank correlation of x and y without what both share with z; p from random pairings of the rests."""
    a, b, c = (vt.ranks(v) for v in (x, y, z))

    def rest(v: F) -> F:
        r = v - (v @ c) / (c @ c) * c
        return np.asarray(r / np.sqrt(r @ r))

    u, w = rest(a), rest(b)
    obs = float(u @ w)
    rng = np.random.default_rng(seed)
    null = np.array([float(rng.permutation(w) @ u) for _ in range(PERMUTATIONS)])
    return {
        "rho": obs,
        "p": float((1 + (null >= obs - 1e-12).sum()) / (1 + PERMUTATIONS)),
        "n": float(len(x)),
    }


def score(ms: dict[str, Any], seed: int = 20270202) -> dict[str, Any]:
    on = {m: r for m, r in ms.items() if r["enters"]}
    sure = {m: r for m, r in on.items() if r["turn"]["p"] <= ALPHA}

    def table(kind: str, rows: dict[str, Any]) -> dict[str, Any]:
        cell: dict[str, Any] = {}
        for name, sign in (("positive", 1), ("negative", -1)):
            g = [r["said"][kind] == sign for r in rows.values() if sign * r["turn"]["area"] > 0]
            cell[name] = [int(sum(g)), len(g)]
        parts = [k / n for k, n in cell.values() if n]
        return cell | {"balanced": float(np.mean(parts)) if len(parts) == 2 else None}

    tables = {k: table(k, sure) for k in KINDS}
    main = tables[KINDS[0]]
    middle = {m: r for m, r in sure.items() if r["tick_class"] == "between"}
    inside = [bool(r["said"][KINDS[0]] * r["turn"]["area"] > 0) for r in middle.values()]
    ratio, area, tick = (
        np.array(v, dtype=np.float64)
        for v in zip(
            *(
                (
                    np.log(r["speeds"][KINDS[0]]["best"] / r["speeds"][KINDS[0]]["band"]),
                    r["turn"]["area"],
                    r["tick_bp"],
                )
                for r in on.values()
            ),
            strict=True,
        )
    )
    beyond = partial_rank(ratio, area, tick, seed)
    fall = float(vt.ranks(ratio) @ vt.ranks(tick))
    v1 = all(n >= CLASS_MIN and k >= RIGHT * n for k, n in (main["positive"], main["negative"]))
    v2 = len(inside) >= CLASS_MIN and sum(inside) >= BETWEEN * len(inside)
    v3 = beyond["rho"] >= PARTIAL and beyond["p"] <= ALPHA
    if min(main["positive"][1], main["negative"][1]) < CLASS_MIN:
        outcome = "not tested"
    elif v1 and v2 and v3:
        outcome = "the quicker one leads"
    elif main["balanced"] >= STOP:
        outcome = "the quicker one leads in part"
    else:
        outcome = "the speeds do not tell who leads"
    return {
        "V1": v1,
        "V2": v2,
        "V3": v3,
        "V4": fall <= FALL,
        "entered": len(on),
        "sure": len(sure),
        "right": tables,
        "between": [int(sum(inside)), len(inside)],
        "beyond_the_tick": beyond,
        "ratio_against_tick": fall,
        "outcome": outcome,
    }


def run(
    root: Path, parts: Path, base: str = bb.BASE_URL, workers: int = 1, seed: int = 20270202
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
    return {"days": split_days()[1], "markets": ms, "score": score(ms, seed)}


def report(res: dict[str, Any]) -> str:
    lines = [
        "contract | tick bp | speed of best, band, pressure (1/s) | said: " + ", ".join(KINDS) + " | area (p)"
    ]
    rows = {m: r for m, r in res["markets"].items() if r["enters"]}
    for m, r in sorted(rows.items(), key=lambda x: float(x[1]["fit_tick_bp"])):
        s = r["speeds"]["model"]
        signs = " ".join("+" if r["said"][k] > 0 else "-" if r["said"][k] < 0 else "0" for k in KINDS)
        lines.append(
            f"{m:>7} | {r['fit_tick_bp']:5.2f} | {s['best']:8.3f} {s['band']:8.3f} {s['pressure']:8.3f} | "
            f"{signs} | {r['turn']['area']:+6.1f} ({r['turn']['p']:.4f})"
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
