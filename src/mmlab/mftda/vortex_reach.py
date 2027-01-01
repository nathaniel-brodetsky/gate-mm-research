"""Step 15 of docs/vortex-plan.md: the tick, or the distance of the band in price?

With a band of six ticks the direction of the flow went with the tick (step 14). But six ticks reach further
in price when the tick is large. Here every contract is counted with a band of every width, and contracts
with a small and with a large tick are compared at bands that end at about the same distance from the best
price (30 and 60 basis points). Within a contract the tick is the same and only the distance changes.

Usage:
    python -m mmlab.mftda.vortex_reach --root data/raw/gate_vortex --workers 8 \\
        --parts data/raw/gate_vortex_parts15 --out results/mftda/vortex_reach.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from mmlab.data_ingestion import bybit_book_file as bb
from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_shock as sh
from mmlab.mftda import vortex_sign as sg
from mmlab.mftda import vortex_tick as tk
from mmlab.mftda import vortex_turn as vt
from mmlab.mftda import vortex_venue as vv
from mmlab.mftda import vortex_wide as vw

START = date(2023, 7, 3)
LENGTH = 24
FIT = (2, 8, 14, 20)

OLD = (*sg.OLD, *sg.NEW)
NEW = (
    *("AGLD", "API3", "ARPA", "BICO", "CFX", "CHR", "CKB", "CTSI", "CVC", "CVX"),
    *("DAR", "DENT", "DODO", "DUSK", "FLM", "FXS", "GAL", "GLMR", "GMX", "HIGH"),
    *("HNT", "HOOK", "HOT", "ILV", "JST", "LQTY", "NKN", "OMG", "PHB", "RLC"),
    *("RNDR", "SC", "SCRT", "SKL", "SLP", "SSV", "STG", "SXP", "TRB", "ZEN"),
)

# the readings fixed before the run (docs/vortex-plan.md, step 15)
SMALL, LARGE = 3.5, 7.0  # basis points
REACH = (30, 60)  # basis points
FACTOR = 1.4  # a band counts as reaching this far if it ends within this factor of it
SIX = 6
PAIR = {"small": (6, 20), "large": (3, 10)}  # the near and the far band within a contract
ALPHA = 0.01
CLASS_MIN = 10
SIGN_P = 0.70
LEFT = 0.25
FLIPS = 99_999


def split_days() -> tuple[list[str], list[str]]:
    d = [(START + timedelta(days=i)).isoformat() for i in range(LENGTH)]
    return [d[i] for i in FIT], [x for i, x in enumerate(d) if i not in FIT]


def tick_class(tick_bp: float) -> str:
    return "small" if tick_bp <= SMALL else "large" if tick_bp >= LARGE else "between"


def width_at(tick_bp: float, reach: float) -> int | None:
    """The width in ticks that ends nearest to `reach` basis points, if it is near enough."""
    w = min(vv.WIDTHS, key=lambda x: abs(math.log(x * tick_bp / reach)))
    return w if abs(math.log(w * tick_bp / reach)) <= math.log(FACTOR) else None


def contract(name: str, root: Path, base: str, workers: int, seed: Sequence[int]) -> dict[str, Any]:
    fit_days, test_days = split_days()
    symbol = f"{name}USDT"
    fit = vc._map(vv._day, [(symbol, d, str(root), base, None) for d in fit_days], workers)
    good = [r for r in fit if r["ok"]]
    info: dict[str, Any] = {"fit_skipped": vw._errors(fit), "enters": False}
    if len(good) < 3:
        return info
    grid = vv.make_grid(good)
    grid["bands"] = {
        str(w): [
            float(e) for e in vc.edges_of(np.concatenate([r["band"][w] for r in good]).astype(np.float64))
        ]
        for w in vv.WIDTHS
    }
    bp = float(np.median([r["tick_bp"] for r in good]))
    info.update(
        grid=grid,
        fit_tick_bp=bp,
        fit_one_tick=float(np.mean([r["spread"] for r in good])),
        tick_class=tick_class(bp),
        width_at={str(x): width_at(bp, x) for x in REACH},
    )
    res = vc._map(vv._day, [(symbol, d, str(root), base, grid) for d in test_days], workers)
    ok = sorted((r for r in res if r["ok"]), key=lambda r: str(r["day"]))
    ticks = Counter(r["tick"] for r in [*good, *ok])
    info.update(skipped=vw._errors(res), ticks=dict(ticks))
    if len(ok) < vv.ENTER * len(res) or len(ticks) != 1:
        return info
    info["enters"] = True
    info["days"] = len(ok)
    info["tick_bp"] = float(np.median([r["tick_bp"] for r in ok]))
    info["spread_one_tick"] = float(np.mean([r["spread"] for r in ok]))
    flips = sh.sign_flips(len(ok), vv.FLIPS, np.random.default_rng(list(seed)))
    info["turn"], info["counts"] = {}, {}
    for w in vv.WIDTHS:
        c = np.array([r["counts_by_width"][w] for r in ok])
        info["turn"][str(w)] = vt.turn_test(c, flips)
        info["counts"][str(w)] = c.sum(axis=0).tolist()
    return info


def paired(x: Sequence[float], seed: int) -> dict[str, float]:
    """Mean of differences within contracts, and the share of random signs with at least that mean."""
    d = np.array(x, dtype=np.float64)
    flips = sh.sign_flips(len(d), FLIPS, np.random.default_rng(seed))
    obs = float(d.mean())
    null = flips @ d / len(d)
    return {
        "mean": obs,
        "above": float((d > 0).sum()),
        "n": float(len(d)),
        "p": float((1 + (null >= obs - 1e-12).sum()) / (1 + FLIPS)),
    }


def score(ms: dict[str, Any], seed: int = 20270121) -> dict[str, Any]:
    on = {m: r for m, r in ms.items() if r["enters"]}

    def at(cls: str, reach: int) -> dict[str, dict[str, float]]:
        """The turn of each contract of a class at the band that ends at `reach`."""
        rows = {m: r for m, r in on.items() if r["tick_class"] == cls and r["width_at"][str(reach)]}
        return {m: r["turn"][str(r["width_at"][str(reach)])] for m, r in rows.items()}

    equal: dict[str, Any] = {}
    for reach in REACH:
        cell: dict[str, Any] = {}
        for cls, sign in (("small", 1), ("large", -1)):
            t = at(cls, reach)
            cell[cls] = {
                "contracts": len(t),
                "median": float(np.median([v["area"] for v in t.values()])) if t else None,
                "positive_p": sum(v["area"] > 0 and v["p"] <= ALPHA for v in t.values()),
                "negative_p": sum(v["area"] < 0 and v["p"] <= ALPHA for v in t.values()),
            }
            k = cell[cls]["positive_p" if sign > 0 else "negative_p"]
            cell[cls]["sign_as_at_six"] = sg.share(k, len(t), SIGN_P, CLASS_MIN)
        names = [*at("small", reach), *at("large", reach)]
        if min(cell[c]["contracts"] for c in ("small", "large")) >= CLASS_MIN:
            far = [[v["area"] for v in at(c, reach).values()] for c in ("small", "large")]
            cell["equal_reach"] = tk.mean_difference(far[0], far[1], seed)
            six = {
                c: [on[m]["turn"][str(SIX)]["area"] for m in names if on[m]["tick_class"] == c]
                for c in ("small", "large")
            }
            cell["six_ticks"] = tk.mean_difference(six["small"], six["large"], seed)
            cell["left"] = cell["equal_reach"]["difference"] / cell["six_ticks"]["difference"]
        equal[str(reach)] = cell

    within = {}
    for cls, (near, far_w) in PAIR.items():
        x = [
            r["turn"][str(near)]["area"] - r["turn"][str(far_w)]["area"]
            for r in on.values()
            if r["tick_class"] == cls
        ]
        within[cls] = paired(x, seed) if len(x) >= CLASS_MIN else None

    tested = all("equal_reach" in c for c in equal.values()) and all(w is not None for w in within.values())
    u1 = all(equal[str(REACH[0])][c]["sign_as_at_six"] for c in ("small", "large"))
    by_tick = [
        "equal_reach" in c and c["equal_reach"]["difference"] > 0 and c["equal_reach"]["p"] <= ALPHA
        for c in equal.values()
    ]
    by_reach = [w is not None and w["mean"] > 0 and w["p"] <= ALPHA for w in within.values()]
    gone = tested and all(abs(c["left"]) <= LEFT for c in equal.values())
    if not tested:
        outcome = "not tested"
    elif all(by_tick) and all(by_reach):
        outcome = "the tick and the distance both count"
    elif all(by_tick) and not any(by_reach):
        outcome = "the tick counts and the distance is not seen to"
    elif all(by_reach) and not any(by_tick) and gone:
        outcome = "the distance accounts for the direction"
    else:
        outcome = "not separated"
    return {
        "U1": u1,
        "U2": all(by_tick),
        "U3": all(by_reach),
        "equal": equal,
        "within": within,
        "entered": len(on),
        "classes": dict(Counter(r["tick_class"] for r in on.values())),
        "outcome": outcome,
    }


def run(
    root: Path, parts: Path, base: str = bb.BASE_URL, workers: int = 1, seed: int = 20270121
) -> dict[str, Any]:
    parts.mkdir(parents=True, exist_ok=True)
    ms: dict[str, Any] = {}
    for i, m in enumerate((*OLD, *NEW)):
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
        f"contract | tick in bp | area at a band of {' '.join(map(str, vv.WIDTHS))} ticks, * p <= {ALPHA}"
    ]
    rows = {m: r for m, r in res["markets"].items() if r["enters"]}
    for m, r in sorted(rows.items(), key=lambda x: float(x[1]["fit_tick_bp"])):
        cells = " ".join(
            f"{r['turn'][str(w)]['area']:+6.1f}{'*' if r['turn'][str(w)]['p'] <= ALPHA else ' '}"
            for w in vv.WIDTHS
        )
        at = " ".join(f"{k}bp:{v}" for k, v in r["width_at"].items())
        lines.append(
            f"  {m:>6} | {r['fit_tick_bp']:5.2f} {r['tick_class']:>7} | {cells} | {at} | d{r['days']}"
        )
    for m, r in res["markets"].items():
        if not r["enters"]:
            why = f"{r['fit_skipped']} {r.get('skipped')} {r.get('ticks')}"
            lines.append(f"  {m:>6} | does not enter {why}")
    lines.append(json.dumps(res["score"]))
    return "\n".join(lines)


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
