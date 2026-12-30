"""Step 3c of docs/vortex-plan.md: the shape census with the flicker of the state taken out.

Step 3b found that about half of the moves of the chain of shapes are followed at once by a return to the
state they left. Two filters are compared with the plain chain, on the same hours and the same bins:

- hysteresis: the imbalance leaves its bin only after it has crossed the edge by a margin (a Schmitt
  trigger on the value); the margin is 10% or 15% of the mean bin width (0.04 and 0.06 of the imbalance);
- debounce: a change of the whole state counts only when the new state is seen in two steps in a row.

Also counted: the marginals of the state (the effective number of states) and the changes of the mid that
leave the shape as it was. Development months only; nothing about circulation is estimated.

Usage:
    python -m mmlab.mftda.vortex_filter --root data/raw/gate_vortex --workers 8 \\
        --out results/mftda/vortex_filter.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmlab.data_ingestion.gate_archive import BASE_URL
from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_shape as vs

I64 = NDArray[np.int64]
F = NDArray[np.float64]

MEAN_BIN = 2.0 / 5.0  # the imbalance runs over [-1, 1] in five bins
MARGINS = {"hyst10": 0.10 * MEAN_BIN, "hyst15": 0.15 * MEAN_BIN}
VARIANTS = ("plain", "hyst10", "hyst15", "debounce2")
REF_N = 200
RETURNS_RANGE_H10 = (0.30, 0.45)  # F1
RETURNS_RANGE_H15 = (0.25, 0.42)  # F2
RETURNS_MAX_DEB = 0.30  # F3
ONCE_MAX = 0.30  # F4
BOTH_MIN = 0.6  # F4
EFF_STATES_MAX = 8.0  # F5


def hysteresis_bins(imb: F, edges: F, margin: float) -> I64:
    """Bins of the imbalance with a margin: a step stays in the bin it was in while the imbalance is inside
    the bin widened by `margin` on both sides; once outside, it takes the plain bin of its value."""
    raw = np.searchsorted(edges, imb, side="right").astype(np.int64)
    lo = np.r_[-np.inf, edges]
    hi = np.r_[edges, np.inf]
    out = np.empty_like(raw)
    cur = int(raw[0])
    for i in range(len(imb)):
        x = imb[i]
        if x < lo[cur] - margin or x >= hi[cur] + margin:
            cur = int(raw[i])
        out[i] = cur
    return out


def debounce(s: I64) -> I64:
    """The state follows the input only when the input has held for two steps in a row; the first state
    is kept. A run of one step is ignored."""
    out = s.copy()
    for t in range(1, len(s)):
        out[t] = s[t] if s[t] == s[t - 1] else out[t - 1]
    return out


def ids_for(variant: str, r: dict[str, Any], edges: F) -> I64:
    sp = r["sp"].astype(np.int64)
    imb = r["imb"].astype(np.float64)
    if variant == "plain":
        return vs.shape_ids(sp, imb, edges)
    if variant in MARGINS:
        ib = hysteresis_bins(imb, edges, MARGINS[variant])
        return np.ravel_multi_index((sp, ib), vs.SHAPE).astype(np.int64)
    if variant == "debounce2":
        return debounce(vs.shape_ids(sp, imb, edges))
    raise ValueError(variant)


def invisible_stats(cen: Sequence[dict[str, Any]], edges: F) -> dict[str, float]:
    """Changes of the mid that leave the plain shape as it was: how many, and at which spread. At a
    spread of one or two ticks (exact), an unchanged spread with a changed mid is a shift of both best
    prices by the same amount."""
    n = par = up = 0
    for r in cen:
        s = vs.shape_ids(r["sp"].astype(np.int64), r["imb"].astype(np.float64), edges)
        dm = r["dm"].astype(np.int64)
        idx = np.flatnonzero(dm[vs.HEAD :] != 2) + vs.HEAD
        idx = idx[s[idx] == s[idx - 1]]
        sp = r["sp"].astype(np.int64)[idx]
        n += len(idx)
        par += int((sp <= 1).sum())
        up += int((dm[idx] > 2).sum())
    return {
        "invisible": float(n),
        "at_spread_le2": par / n if n else float("nan"),
        "up_share": up / n if n else float("nan"),
    }


def run_market(fit: Sequence[dict[str, Any]], cen: Sequence[dict[str, Any]]) -> dict[str, Any]:
    edges = vc.edges_of(np.concatenate([r["imb"].astype(np.float64) for r in fit]))
    out: dict[str, Any] = {"variants": {}}
    for v in VARIANTS:
        info = vs.census_market(fit, cen, ids_fn=lambda r, e, v=v: ids_for(v, r, e))
        out["variants"][v] = info
    out["invisible_plain"] = invisible_stats(cen, edges)
    return out


def score(res: dict[str, Any]) -> dict[str, bool]:
    ms = res["markets"]

    def every(f: Any) -> bool:
        return all(f(ms[m]["variants"]) for m in ms)

    def ret(v: dict[str, Any], k: str) -> float:
        return float(v[k]["chatter_share"])

    return {
        "F1": every(lambda v: RETURNS_RANGE_H10[0] <= ret(v, "hyst10") <= RETURNS_RANGE_H10[1]),
        "F2": every(
            lambda v: (
                RETURNS_RANGE_H15[0] <= ret(v, "hyst15") <= RETURNS_RANGE_H15[1]
                and ret(v, "hyst15") < ret(v, "hyst10")
            )
        ),
        "F3": every(lambda v: ret(v, "debounce2") < RETURNS_MAX_DEB),
        "F4": every(
            lambda v: (
                v["debounce2"]["move_windows"][str(REF_N)]["once"]["median"] < ONCE_MAX
                and v["debounce2"]["move_windows"][str(REF_N)]["both_ways"]["median"] >= BOTH_MIN
            )
        ),
        "F5": every(lambda v: v["plain"]["effective_states"] <= EFF_STATES_MAX),
    }


def run(
    root: Path,
    hours_csv: Path = vc.HOURS_CSV,
    base: str = BASE_URL,
    workers: int = 1,
    every: int = vc.EVERY,
    offsets: tuple[int, int] = (vc.FIT_OFFSET, vc.CENSUS_OFFSET),
) -> dict[str, Any]:
    out: dict[str, Any] = {"markets": {}}
    for m in vc.MARKETS:
        hs = vc.good_hours(hours_csv, m)
        fit_h, cen_h = vc.pick(hs, offsets[0], every), vc.pick(hs, offsets[1], every)
        assert not set(fit_h) & set(cen_h)
        res = vc._map(vc._hour, [(m, h, str(root), base) for h in fit_h + cen_h], workers)
        fit = [r for r in res[: len(fit_h)] if r["ok"]]
        cen = [r for r in res[len(fit_h) :] if r["ok"]]
        info = run_market(fit, cen)
        info.update(
            fit_hours=len(fit),
            census_hours=len(cen),
            skipped=dict(Counter(r.get("error", "?") for r in res if not r["ok"])),
        )
        out["markets"][m] = info
    out["score"] = score(out)
    return out


def report(res: dict[str, Any]) -> str:
    lines = []
    for m, r in res["markets"].items():
        iv = r["invisible_plain"]
        lines.append(
            f"{m}: hours fit {r['fit_hours']} census {r['census_hours']}, skipped {r['skipped']}; "
            f"effective states {r['variants']['plain']['effective_states']:.1f}; changes of the mid that "
            f"leave the shape as it was: {iv['invisible']:.0f}, at a spread of 1 or 2 ticks "
            f"{iv['at_spread_le2']:.3f}"
        )
        for v, d in r["variants"].items():
            w = d["move_windows"][str(REF_N)]
            t = d["time_windows"]["300"]
            lines.append(
                f"  {v:>9}: returns {d['chatter_share']:.3f}, moves/300 s {t['moves']['median']:.0f}, "
                f"pairs/300 s {t['pairs_und']['median']:.0f}, at {REF_N} moves "
                f"once {w['once']['median']:.2f} "
                f"both ways {w['both_ways']['median']:.2f}, L1<=1 {d['share_l1']:.3f}, mid changes "
                f"invisible {d['mid_changes_invisible']:.3f}"
            )
    lines.append(json.dumps(res["score"]))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--hours-csv", type=Path, default=vc.HOURS_CSV)
    args = ap.parse_args(argv)
    t0 = time.time()
    res = run(args.root, args.hours_csv, workers=args.workers)
    res.update(margins=MARGINS, variants=list(VARIANTS))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(report(res))
    print(f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
