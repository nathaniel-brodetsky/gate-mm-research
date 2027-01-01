"""Step 13 of docs/vortex-plan.md: does the tick relative to the price set the form of the flow?

On 2023-02-04 and 2023-02-25 Bybit made the tick of many contracts 5 to 20 times smaller. The common flow of
step 12 is the template. A contract whose tick goes from 7 basis points of the price or more to 3.5 or less
should not have the common flow before the change and should have it after. Contracts whose tick did not
change are read over the same weeks: for the drift of the market, and as a second test of the rule, with the
label of each given by its tick alone. None of these contracts was read before.

Bin edges and band are fitted in every period apart, on days that are not tested.

Usage:
    python -m mmlab.mftda.vortex_tick --root data/raw/gate_vortex --workers 8 \\
        --parts data/raw/gate_vortex_parts13 --out results/mftda/vortex_tick.json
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
from mmlab.mftda import vortex_venue as vv
from mmlab.mftda import vortex_wide as vw

F = NDArray[np.float64]

# first days of the periods of 16 days; the day of a change and the day before it are in none
P1, P2 = date(2023, 1, 18), date(2023, 2, 5)  # around 2023-02-04
P3, P4 = date(2023, 2, 8), date(2023, 2, 26)  # around 2023-02-25
LENGTH = 16
FIT = (1, 5, 9, 13)

EARLY = ("THETA", "ICP", "KAVA", "WAVES", "NEO", "STX", "ROSE", "IMX")
LATE = ("FTM", "LRC", "MASK")
SWITCH = EARLY + LATE  # from at least 7 to at most 3.5 basis points: these decide
NEAR_RULE = ("HBAR", "MANA", "AXS", "DYDX", "ONE")  # changed on 2023-02-25, too close to the bounds: reported
STILL = (
    "APE",
    "VET",
    "EGLD",
    "ZIL",
    "1INCH",
    "COMP",
    "MKR",
    "SNX",
    "DASH",
    "ZEC",
    "XMR",
    "XTZ",
    "CHZ",
    "LDO",
    "ENS",
    "RUNE",
    "IOTA",
    "KSM",
    "GRT",
    "CRV",
    "GMT",
    "SUSHI",
    "JASMY",
    "CELO",
)  # the tick did not change

STEP12 = Path("results/mftda/vortex_common.json")
PERMUTATIONS = 99_999

# the readings fixed before the run (docs/vortex-plan.md, step 13)
IN_MAX, OUT_MIN = 3.5, 7.0  # basis points
LIKE, UNLIKE = 0.7, 0.5
ALPHA = 0.01
SWITCH_MIN, SWITCH_PART = 8, 5  # of eleven
LABEL_SHARE, LABEL_MIN = 0.75, 3


def periods(name: str) -> tuple[date, date]:
    if name in EARLY:
        return P1, P2
    if name in STILL:
        return P1, P4
    return P3, P4


def split_days(start: date) -> tuple[list[str], list[str]]:
    d = [(start + timedelta(days=i)).isoformat() for i in range(LENGTH)]
    return [d[i] for i in FIT], [x for i, x in enumerate(d) if i not in FIT]


def label(tick_bp: float) -> str:
    return "in" if tick_bp <= IN_MAX else "out" if tick_bp >= OUT_MIN else "between"


def period(
    name: str, start: date, root: Path, base: str, workers: int, common: F, seed: Sequence[int]
) -> dict[str, Any]:
    fit_days, test_days = split_days(start)
    symbol = f"{name}USDT"
    fit = vc._map(vv._day, [(symbol, d, str(root), base, None) for d in fit_days], workers)
    good = [r for r in fit if r["ok"]]
    info: dict[str, Any] = {"start": start.isoformat(), "fit_skipped": vw._errors(fit), "enters": False}
    if len(good) < 3:
        return info
    grid = vv.make_grid(good)
    res = vc._map(vv._day, [(symbol, d, str(root), base, grid) for d in test_days], workers)
    ok = [r for r in res if r["ok"]]
    ticks = Counter(r["tick"] for r in [*good, *ok])
    info.update(grid=grid, skipped=vw._errors(res), ticks=dict(ticks))
    if len(ok) < vv.ENTER * len(res) or len(ticks) != 1:
        return info
    info["enters"] = True
    info["tick_bp"] = float(np.median([r["tick_bp"] for r in ok]))
    info["label"] = label(info["tick_bp"])
    info |= vv.measure({r["day"]: r["counts"] for r in ok}, float(np.mean([r["spread"] for r in ok])), seed)
    info["like"] = float(np.corrcoef(vw.clean_z(info["counts"]), common)[0, 1])
    return info


def jump(m: dict[str, Any]) -> float | None:
    """The change of the likeness from the first period to the second."""
    a, b = m["before"], m["after"]
    return b["like"] - a["like"] if a["enters"] and b["enters"] else None


def mean_difference(x: Sequence[float], y: Sequence[float], seed: int) -> dict[str, float]:
    """Mean of x less mean of y, and the share of random relabellings with at least that difference."""
    z = np.array([*x, *y], dtype=np.float64)
    n = len(x)
    rng = np.random.default_rng(seed)
    obs = float(z[:n].mean() - z[n:].mean())
    null = np.empty(PERMUTATIONS)
    for i in range(PERMUTATIONS):
        q = rng.permutation(z)
        null[i] = q[:n].mean() - q[n:].mean()
    return {"difference": obs, "p": float((1 + (null >= obs - 1e-12).sum()) / (1 + PERMUTATIONS))}


def score(ms: dict[str, Any], seed: int = 20270108) -> dict[str, Any]:
    moved = {m: ms[m] for m in SWITCH if jump(ms[m]) is not None}
    # a switch is valid if the ticks of its days obey the rule that put it on the list
    valid = {m: r for m, r in moved.items() if r["before"]["label"] == "out" and r["after"]["label"] == "in"}
    made = [m for m, r in valid.items() if r["before"]["like"] < UNLIKE and r["after"]["like"] > LIKE]
    turned = [
        m for m, r in valid.items() if r["after"]["turn"]["area"] > 0 and r["after"]["turn"]["p"] <= ALPHA
    ]
    still = [j for m in STILL if (j := jump(ms[m])) is not None]
    test = (
        mean_difference([r["after"]["like"] - r["before"]["like"] for r in valid.values()], still, seed)
        if len(valid) >= SWITCH_PART and len(still) >= SWITCH_PART
        else None
    )
    classes: dict[str, list[bool]] = {"in": [], "out": []}
    for m in STILL:
        for k in ("before", "after"):
            r = ms[m][k]
            if r["enters"] and r["label"] in classes:
                classes[r["label"]].append((r["like"] > LIKE) == (r["label"] == "in"))
    right = {k: (sum(v), len(v)) for k, v in classes.items()}
    s2 = test is not None and test["difference"] > 0 and test["p"] <= ALPHA
    if len(valid) < SWITCH_MIN:
        outcome = "not tested"
    elif len(made) >= SWITCH_MIN and s2:
        outcome = "the tick sets the form"
    elif len(made) >= SWITCH_PART and s2:
        outcome = "the tick sets the form in part"
    else:
        outcome = "the tick does not set the form"
    return {
        "S1": len(made) >= SWITCH_MIN,
        "S2": s2,
        "S3": all(n >= LABEL_MIN and k >= LABEL_SHARE * n for k, n in right.values()),
        "S4": len(turned) >= SWITCH_MIN,
        "valid_switches": len(valid),
        "form_appears": made,
        "turn_after": turned,
        "switch_against_still": test,
        "labels_right": right,
        "outcome": outcome,
    }


def run(
    root: Path,
    parts: Path,
    base: str = bb.BASE_URL,
    workers: int = 1,
    template: Sequence[float] | None = None,
    seed: int = 20270108,
) -> dict[str, Any]:
    common = np.array(json.loads(STEP12.read_text())["template"] if template is None else template)
    parts.mkdir(parents=True, exist_ok=True)
    ms: dict[str, Any] = {}
    for i, m in enumerate((*SWITCH, *NEAR_RULE, *STILL)):
        part = parts / f"{m}.json"
        if not part.exists():
            t0 = time.time()
            info = {
                k: period(m, d, root, base, workers, common, (seed, i, j))
                for j, (k, d) in enumerate(zip(("before", "after"), periods(m), strict=True))
            }
            tmp = part.with_suffix(".tmp")
            tmp.write_text(json.dumps(info))
            tmp.replace(part)
            print(f"{m}: done in {time.time() - t0:.0f} s", flush=True)
        ms[m] = json.loads(part.read_text())
    return {"markets": ms, "score": score(ms, seed)}


def report(res: dict[str, Any]) -> str:
    lines = []
    for title, group in (("SWITCH", SWITCH), ("NEAR THE BOUNDS", NEAR_RULE), ("STILL", STILL)):
        lines.append(f"{title}: contract | tick in bp, label, like the common flow, area (p), one-tick share")
        for m in group:
            cells = []
            for k in ("before", "after"):
                r = res["markets"][m][k]
                cells.append(
                    f"{r['tick_bp']:5.2f} {r['label']:>7} {r['like']:+.2f} {r['turn']['area']:+6.1f} "
                    f"({r['turn']['p']:.4f}) {r['spread_one_tick']:.3f} d{r['days']}"
                    if r["enters"]
                    else f"does not enter {r['fit_skipped']} {r.get('skipped')} {r.get('ticks')}"
                )
            lines.append(f"  {m:>6} | {cells[0]} | {cells[1]}")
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
