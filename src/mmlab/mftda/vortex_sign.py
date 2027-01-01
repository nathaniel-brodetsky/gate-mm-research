"""Step 14 of docs/vortex-plan.md: do the tick and the spread set the direction of the flow?

After step 13B the sign of the area went with the tick relative to the price: at 7 basis points or more the
band moved first (negative), at 3.5 or less with a spread of one tick the best price did (positive). Here the
sign is predicted for every contract before its flow is counted, from the tick and the spread on days that
are not tested: forty contracts of step 13 on new days, and forty contracts read by no step of this plan.

The band is counted in ticks, so at a large tick it also lies further away in price. Every day is therefore
counted a second time with a band of 20 ticks.

Usage:
    python -m mmlab.mftda.vortex_sign --root data/raw/gate_vortex --workers 8 \\
        --parts data/raw/gate_vortex_parts14 --out results/mftda/vortex_sign.json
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
from mmlab.mftda import vortex_shock as sh
from mmlab.mftda import vortex_tick as tk
from mmlab.mftda import vortex_turn as vt
from mmlab.mftda import vortex_venue as vv
from mmlab.mftda import vortex_wide as vw

F = NDArray[np.float64]

START = date(2023, 5, 6)
LENGTH = 24
FIT = (2, 8, 14, 20)
FAR = 20  # ticks

OLD = (*tk.SWITCH, *tk.NEAR_RULE, *tk.STILL)
NEW = (
    *("BAT", "ZRX", "YFI", "ENJ", "KNC", "COTI", "IOST", "LINA", "LIT", "LPT"),
    *("MTL", "OGN", "ONT", "QTUM", "SFP", "WOO", "XEM", "BAND", "BEL", "C98"),
    *("CELR", "FLOW", "GTC", "ICX", "KLAY", "PEOPLE", "REEF", "ALICE", "ALPHA", "AR"),
    *("ANKR", "AUDIO", "BSV", "INJ", "MINA", "MAGIC", "TWT", "RSR", "STORJ", "RVN"),
)

PERMUTATIONS = 99_999

# the readings fixed before the run (docs/vortex-plan.md, step 14)
SMALL, LARGE, TIGHT = 3.5, 7.0, 0.95
ALPHA = 0.01
CLASS_MIN, NEW_MIN = 10, 5
SIGN, SIGN_P, SIGN_NEW = 0.85, 0.70, 0.80  # T1, T2, T3
RANK_SPREAD, RANK_MAX = 0.9, -0.5  # T4
FAR_SHARE = 0.70  # T5


def split_days() -> tuple[list[str], list[str]]:
    d = [(START + timedelta(days=i)).isoformat() for i in range(LENGTH)]
    return [d[i] for i in FIT], [x for i, x in enumerate(d) if i not in FIT]


def predicted(tick_bp: float, one_tick: float) -> int:
    """The sign of the area said in advance; 0 if nothing is said."""
    if tick_bp >= LARGE:
        return -1
    return 1 if tick_bp <= SMALL and one_tick >= TIGHT else 0


def contract(name: str, root: Path, base: str, workers: int, seed: Sequence[int]) -> dict[str, Any]:
    fit_days, test_days = split_days()
    symbol = f"{name}USDT"
    fit = vc._map(vv._day, [(symbol, d, str(root), base, None) for d in fit_days], workers)
    good = [r for r in fit if r["ok"]]
    info: dict[str, Any] = {"fit_skipped": vw._errors(fit), "enters": False}
    if len(good) < 3:
        return info
    grid = vv.make_grid(good)
    far = np.concatenate([r["band"][FAR] for r in good]).astype(np.float64)
    grid["far"] = {"width": FAR, "band": [float(e) for e in vc.edges_of(far)]}
    fit_bp = float(np.median([r["tick_bp"] for r in good]))
    fit_spread = float(np.mean([r["spread"] for r in good]))
    info.update(
        grid=grid, fit_tick_bp=fit_bp, fit_one_tick=fit_spread, predicted=predicted(fit_bp, fit_spread)
    )
    res = vc._map(vv._day, [(symbol, d, str(root), base, grid) for d in test_days], workers)
    ok = [r for r in res if r["ok"]]
    ticks = Counter(r["tick"] for r in [*good, *ok])
    info.update(skipped=vw._errors(res), ticks=dict(ticks))
    if len(ok) < vv.ENTER * len(res) or len(ticks) != 1:
        return info
    info["enters"] = True
    info["tick_bp"] = float(np.median([r["tick_bp"] for r in ok]))
    info |= vv.measure({r["day"]: r["counts"] for r in ok}, float(np.mean([r["spread"] for r in ok])), seed)
    c = np.array([r["counts_far"] for r in sorted(ok, key=lambda r: str(r["day"]))])
    flips = sh.sign_flips(len(c), vv.FLIPS, np.random.default_rng([*seed, 1]))
    info["turn_far"] = vt.turn_test(c, flips)
    return info


def share(k: int, n: int, need: float, least: int) -> bool:
    return n >= least and k >= need * n


def rank_test(x: Sequence[float], y: Sequence[float], seed: int) -> dict[str, float]:
    """Rank correlation, and the share of random pairings that are at least as negative."""
    a, b = vt.ranks(np.array(x, dtype=np.float64)), vt.ranks(np.array(y, dtype=np.float64))
    rng = np.random.default_rng(seed)
    obs = float(a @ b)
    null = np.array([float(rng.permutation(b) @ a) for _ in range(PERMUTATIONS)])
    return {
        "rho": obs,
        "p": float((1 + (null <= obs + 1e-12).sum()) / (1 + PERMUTATIONS)),
        "n": float(len(x)),
    }


def score(ms: dict[str, Any], seed: int = 20270114) -> dict[str, Any]:
    on = {m: r for m, r in ms.items() if r["enters"]}
    cells: dict[str, dict[str, Any]] = {}
    for name, sign in (("positive", 1), ("negative", -1)):
        rows = {m: r for m, r in on.items() if r["predicted"] == sign}
        new = {m: r for m, r in rows.items() if m in NEW}

        def right(rs: dict[str, Any], key: str = "turn", p: float = 1.0, s: int = sign) -> int:
            return sum(s * r[key]["area"] > 0 and r[key]["p"] <= p for r in rs.values())

        cells[name] = {
            "contracts": len(rows),
            "sign_right": right(rows),
            "sign_right_p": right(rows, p=ALPHA),
            "wrong": [m for m, r in rows.items() if sign * r["turn"]["area"] <= 0],
            "new_contracts": len(new),
            "new_sign_right": right(new),
            "far_sign_right_p": right(rows, "turn_far", ALPHA),
        }
    both = cells.values()
    t1 = all(share(c["sign_right"], c["contracts"], SIGN, CLASS_MIN) for c in both)
    t2 = all(share(c["sign_right_p"], c["contracts"], SIGN_P, CLASS_MIN) for c in both)
    t3 = all(share(c["new_sign_right"], c["new_contracts"], SIGN_NEW, NEW_MIN) for c in both)
    line = [r for r in on.values() if r["spread_one_tick"] >= RANK_SPREAD]
    rank = (
        rank_test([r["tick_bp"] for r in line], [r["turn"]["area"] for r in line], seed)
        if len(line) >= CLASS_MIN
        else None
    )
    pos = cells["positive"]
    if any(c["contracts"] < CLASS_MIN for c in both):
        outcome = "not tested"
    elif t1 and t2 and t3:
        outcome = "the tick and the spread set the direction"
    elif t1:
        outcome = "the direction goes with the tick and the spread in part"
    else:
        outcome = "the tick and the spread do not set the direction"
    return {
        "T1": t1,
        "T2": t2,
        "T3": t3,
        "T4": rank is not None and rank["rho"] <= RANK_MAX and rank["p"] <= ALPHA,
        "T5": share(pos["far_sign_right_p"], pos["contracts"], FAR_SHARE, CLASS_MIN),
        "classes": cells,
        "area_against_tick": rank,
        "entered": len(on),
        "outcome": outcome,
    }


def run(
    root: Path, parts: Path, base: str = bb.BASE_URL, workers: int = 1, seed: int = 20270114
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
    said = {1: "+", -1: "-", 0: "none"}
    lines = []
    for title, group in (("CONTRACTS OF STEP 13", OLD), ("NEW CONTRACTS", NEW)):
        lines.append(f"{title}: tick in bp, one-tick share (fit days) | said | area (p) | band {FAR}")
        for m in group:
            r = res["markets"][m]
            if not r["enters"]:
                lines.append(
                    f"  {m:>6} | does not enter {r['fit_skipped']} {r.get('skipped')} {r.get('ticks')}"
                )
                continue
            a, b = r["turn"], r["turn_far"]
            lines.append(
                f"  {m:>6} | {r['fit_tick_bp']:5.2f} {r['fit_one_tick']:.3f} | {said[r['predicted']]:>4} | "
                f"{a['area']:+6.1f} ({a['p']:.4f}) | {b['area']:+6.1f} ({b['p']:.4f}) | "
                f"W {r['grid']['width']} d{r['days']}"
            )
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
