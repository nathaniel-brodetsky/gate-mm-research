"""Step 12 of docs/vortex-plan.md: is there one common flow where the spread is tight?

After step 11 eight contracts of Bybit had nearly the same cyclic flow at unchanged best prices, all with a
spread of one tick nearly all the time. Here that flow is a fixed template, and sixteen contracts that this
line has never read are compared with it, on days that step 11 did not read. Reader, states, fit days and
tests are those of step 11 (`vortex_venue`).

Usage:
    python -m mmlab.mftda.vortex_common --root data/raw/gate_vortex --workers 8 \\
        --parts data/raw/gate_vortex_parts12 --out results/mftda/vortex_common.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmlab.data_ingestion import bybit_book_file as bb
from mmlab.mftda import vortex_turn as vt
from mmlab.mftda import vortex_venue as vv
from mmlab.mftda import vortex_wide as vw

F = NDArray[np.float64]

EIGHT = (
    "SOL_USDT",
    "DOGE_USDT",
    "XRP_USDT",
    "BNB_USDT",
    "AVAX_USDT",
    "DOT_USDT",
    "FIL_USDT",
    "MATIC_USDT",
)
NEW = (
    "ADA_USDT",
    "LINK_USDT",
    "LTC_USDT",
    "ETC_USDT",
    "BCH_USDT",
    "TRX_USDT",
    "EOS_USDT",
    "XLM_USDT",
    "ATOM_USDT",
    "UNI_USDT",
    "AAVE_USDT",
    "OP_USDT",
    "APT_USDT",
    "SAND_USDT",
    "GALA_USDT",
    "ALGO_USDT",
)
OFFSET = 2  # of every ninth day; step 11 read the offset 0
STEP11 = Path("results/mftda/vortex_venue.json")
PERMUTATIONS = 99_999

# the readings fixed before the run (docs/vortex-plan.md, step 12)
ALPHA = 0.01
TIGHT = 0.95  # share of the time with a spread of one tick
LIKE = 0.7
SHARE = 2 / 3
MIN_TIGHT, MIN_LOOSE = 8, 4
BROKEN_SHARE = 0.85  # R1
ALPHA_RANK = 0.05  # R4


def template(step11: dict[str, Any]) -> F:
    """The mean of the cyclic flows of the eight contracts on Bybit, each scaled to length one."""
    z = [vw.clean_z(step11[m]["bybit"]["counts"]) for m in EIGHT]
    out: F = np.mean([x / np.sqrt((x**2).sum()) for x in z], axis=0)
    return out


def rank_test(x: Sequence[float], y: Sequence[float], seed: int) -> dict[str, float]:
    """Rank correlation and its one-sided (positive) permutation p-value."""
    a, b = vt.ranks(np.array(x, dtype=np.float64)), vt.ranks(np.array(y, dtype=np.float64))
    rng = np.random.default_rng(seed)
    s = float(a @ b)
    null = np.array([rng.permutation(b) for _ in range(PERMUTATIONS)]) @ a
    return {"rho": s, "p": float((1 + (null >= s - 1e-12).sum()) / (1 + PERMUTATIONS))}


def score(ms: dict[str, Any], seed: int = 20270107) -> dict[str, Any]:
    use = {m: r for m, r in ms.items() if r["enters"]}
    tight = [r for r in use.values() if r["spread_one_tick"] >= TIGHT]
    loose = len(use) - len(tight)
    broken = sum(r["cyclic"]["p"] <= ALPHA for r in use.values())
    alike = [r["like"] > LIKE for r in tight]
    turns = [r["turn"]["area"] > 0 and r["turn"]["p"] <= ALPHA for r in tight]
    both = sum(a and t for a, t in zip(alike, turns, strict=True))
    rank = (
        rank_test([r["spread_one_tick"] for r in use.values()], [r["like"] for r in use.values()], seed)
        if loose >= MIN_LOOSE
        else None
    )
    n = len(tight)
    if n < MIN_TIGHT:
        outcome = "not tested"
    elif both >= SHARE * n:
        outcome = "a common flow is confirmed"
    elif both >= n / 3:
        outcome = "common to a part of the contracts"
    else:
        outcome = "no common flow"
    return {
        "R1": bool(use) and broken >= BROKEN_SHARE * len(use),
        "R2": n >= MIN_TIGHT and sum(alike) >= SHARE * n,
        "R3": n >= MIN_TIGHT and sum(turns) >= SHARE * n,
        "R4": None if rank is None else rank["rho"] > 0 and rank["p"] <= ALPHA_RANK,
        "entered": len(use),
        "irreversible": int(broken),
        "tight": n,
        "tight_alike": int(sum(alike)),
        "tight_turning": int(sum(turns)),
        "tight_both": int(both),
        "rank": rank,
        "outcome": outcome,
    }


def run(
    root: Path,
    parts: Path,
    base: str = bb.BASE_URL,
    workers: int = 1,
    step11: dict[str, Any] | None = None,
    seed: int = 20270107,
) -> dict[str, Any]:
    test = vv.days(vv.TEST_STEP, OFFSET)
    if set(test) & {*vv.days(vv.TEST_STEP), *vv.days(vv.FIT_STEP, vv.FIT_OFFSET)}:
        raise ValueError("a test day was read before")
    old = json.loads(STEP11.read_text())["markets"] if step11 is None else step11
    if set(NEW) & set(old):
        raise ValueError("a contract was read before")
    common = template(old)
    parts.mkdir(parents=True, exist_ok=True)
    ms: dict[str, Any] = {}
    for i, m in enumerate(NEW):
        part = parts / f"{m}.json"
        if not part.exists():
            t0 = time.time()
            info = vv.bybit(m, root, base, workers, (seed, i), test)
            if info["enters"]:
                info["like"] = float(np.corrcoef(vw.clean_z(info["counts"]), common)[0, 1])
            tmp = part.with_suffix(".tmp")
            tmp.write_text(json.dumps(info))
            tmp.replace(part)
            print(f"{m}: done in {time.time() - t0:.0f} s", flush=True)
        ms[m] = json.loads(part.read_text())
    return {"markets": ms, "days": test, "template": common.tolist(), "score": score(ms, seed)}


def report(res: dict[str, Any]) -> str:
    lines = []
    for m, r in res["markets"].items():
        if not r["enters"]:
            lines.append(f"{m}: does not enter; fit {r['fit_skipped']}, test {r.get('skipped')}")
            continue
        t, c, g = r["turn"], r["cyclic"], r["grid"]
        lines.append(
            f"{m}: days {r['days']}, skipped {r['skipped']}, ticks {r['ticks']}; spread of one tick "
            f"{r['spread_one_tick']:.3f}; level 5 at {g['level5_ticks']:.1f}, band 1..{g['width']}, empty "
            f"{r['zero_band']:.3f}"
        )
        lines.append(
            f"  like the common flow {r['like']:+.2f}; area per 1000 {t['area']:+.1f} (se {t['se']:.1f}) p "
            f"{t['p']:.4f}; cyclic rms {c['rms']:.4f} p {c['p']:.4f}; quiet moves {t['moves']:.0f}"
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
