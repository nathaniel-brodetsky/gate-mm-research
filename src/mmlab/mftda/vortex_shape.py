"""Step 3b of docs/vortex-plan.md: the census again on the shape of the book alone, in event time.

The state is the shape of the top of the book: the spread in ticks (1, 2, 3 or more) and the imbalance at
the best price in five bins (the edges of step 3, fitted on the fit hours): 15 states. The change of the
mid is not part of the state. The chain is read at its moves, the 100 ms steps that leave the state; the
stays are dropped. Windows are counted in moves as well as in seconds. Same hours as step 3, same
development months, nothing about circulation is estimated.

Usage:
    python -m mmlab.mftda.vortex_shape --root data/raw/gate_vortex --workers 8 \\
        --out results/mftda/vortex_shape.json
"""

from __future__ import annotations

import argparse
import json
import math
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

I64 = NDArray[np.int64]
F = NDArray[np.float64]

SHAPE = (3, 5)
NSTATE = 15
PAIRS_UND = NSTATE * (NSTATE - 1) // 2
HEAD = vc.HEAD_S * 10
TIME_S = (60, 300, 900)
MOVES = (100, 200, 400, 800)
REF_N = 200
# step 3 (results/mftda/vortex_census.json): median moves in a 300 s window on the 75-state grid
STEP3_MOVES_300 = {"BTC_USDT": 202.0, "ETH_USDT": 295.5}

# the readings fixed before the run (docs/vortex-plan.md, step 3b)
PAIRS_BAND_300 = (20.0, 70.0)
ONCE_MAX = 0.30
BOTH_MIN = 0.6
CHATTER_MIN = 0.30
PRICE_BAND = (0.10, 0.50)
INVISIBLE_MIN = 0.2


def shape_ids(sp: I64, imb: F, edges: F) -> I64:
    ib = np.searchsorted(edges, imb, side="right").astype(np.int64)
    return np.ravel_multi_index((sp, ib), SHAPE).astype(np.int64)


def jump_chain(s: I64) -> tuple[I64, I64]:
    """The states at the moves of a sequence (a state is kept when it differs from the one before it, the
    first one always) and the indices of those steps."""
    keep = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    return s[keep], keep


def jump_stats(seq: I64, nstate: int = NSTATE) -> dict[str, float]:
    """Counts of one window of a jump chain (no stays): distinct pairs, how often each is crossed, the
    pairs crossed both ways, and the moves that are followed at once by a return to the state they left."""
    u, v = seq[:-1], seq[1:]
    n = np.bincount(u * nstate + v, minlength=nstate * nstate).reshape(nstate, nstate)
    iu = np.triu_indices(nstate, 1)
    c = (n + n.T)[iu]
    pairs = int((c > 0).sum())
    both = int(((n[iu] > 0) & (n.T[iu] > 0)).sum())
    back = float(np.mean(seq[2:] == seq[:-2])) if len(seq) > 2 else math.nan
    return {
        "moves": float(len(u)),
        "states": float(len(np.unique(seq))),
        "pairs_und": float(pairs),
        "pairs_dir": float((n > 0).sum()),
        "both_ways": both / pairs if pairs else math.nan,
        "once": float((c == 1).sum() / pairs) if pairs else math.nan,
        "twice": float((c == 2).sum() / pairs) if pairs else math.nan,
        "five_plus": float((c >= 5).sum() / pairs) if pairs else math.nan,
        "returns": back,
    }


def move_windows(n_moves: int, length: int) -> list[tuple[int, int]]:
    """Non-overlapping windows of `length` moves (length + 1 states) of a jump chain of n_moves moves."""
    return [(k * length, k * length + length + 1) for k in range(n_moves // length)]


def hour_census(r: dict[str, Any], edges: F, ids_fn: Any = None) -> dict[str, Any]:
    """Per hour: the jump chains of the time windows and of the move windows, and the counts of the hour.
    `ids_fn(r, edges)` gives the states of the steps; by default the plain bins of `shape_ids`."""
    if ids_fn is None:
        s = shape_ids(r["sp"].astype(np.int64), r["imb"].astype(np.float64), edges)
    else:
        s = ids_fn(r, edges)
    dm = r["dm"].astype(np.int64)
    out: dict[str, Any] = {"time": {}, "moves": {}}
    for w in TIME_S:
        out["time"][w] = [jump_stats(jump_chain(s[a:b])[0]) for a, b in vc.windows(len(s), w)]
    seq = jump_chain(s[HEAD:])[0]
    for n in MOVES:
        out["moves"][n] = [jump_stats(seq[a:b]) for a, b in move_windows(len(seq) - 1, n)]
    step = np.flatnonzero(s[HEAD + 1 :] != s[HEAD:-1]) + HEAD + 1
    mid_moves = np.flatnonzero(dm[HEAD:] != 2) + HEAD
    out["n_steps"] = len(s) - HEAD
    out["n_moves"] = len(seq) - 1
    out["price_in_moves"] = int((dm[step] != 2).sum())
    out["mid_changes"] = len(mid_moves)
    out["mid_changes_without_move"] = int((s[mid_moves] == s[mid_moves - 1]).sum())
    out["returns"] = int((seq[2:] == seq[:-2]).sum())
    out["return_base"] = max(len(seq) - 2, 0)
    d = np.abs(np.diff(np.column_stack(np.unravel_index(seq, SHAPE)), axis=0))
    out["l1_le1"] = int((d.sum(axis=1) <= 1).sum())
    out["linf_le1"] = int((d.max(axis=1) <= 1).sum())
    out["imb_jump2"] = int((d[:, 1] >= 2).sum())
    out["visits"] = np.bincount(seq, minlength=NSTATE).tolist()
    return out


def pooled(hours: Sequence[dict[str, Any]], key: str, k: int) -> dict[str, Any]:
    rows = [w for h in hours for w in h[key][k]]
    res: dict[str, Any] = {"windows": len(rows)}
    for stat in (
        "moves",
        "states",
        "pairs_und",
        "pairs_dir",
        "both_ways",
        "once",
        "twice",
        "five_plus",
        "returns",
    ):
        res[stat] = vc.quantiles([w[stat] for w in rows]) if rows else {"n": 0}
    return res


def census_market(
    fit: Sequence[dict[str, Any]], cen: Sequence[dict[str, Any]], ids_fn: Any = None
) -> dict[str, Any]:
    edges = vc.edges_of(np.concatenate([r["imb"].astype(np.float64) for r in fit]))
    hours = [hour_census(r, edges, ids_fn) for r in cen]
    tot = {k: sum(h[k] for h in hours) for k in hours[0] if k not in ("time", "moves", "visits")}
    visits = np.sum([h["visits"] for h in hours], axis=0).astype(np.float64)
    share = visits / visits.sum()
    nz = share[share > 0]
    moves = tot["n_moves"]
    sp = np.concatenate([r["sp"] for r in cen])
    return {
        "edges": [float(e) for e in edges],
        "visit_share": [float(x) for x in share],
        "effective_states": float(np.exp(-(nz * np.log(nz)).sum())),
        "spread_share": [float(x) for x in np.bincount(sp, minlength=3) / len(sp)],
        "stay_share": 1.0 - moves / tot["n_steps"],
        "price_share_of_moves": tot["price_in_moves"] / moves,
        "mid_changes_invisible": tot["mid_changes_without_move"] / tot["mid_changes"],
        "chatter_share": tot["returns"] / tot["return_base"],
        "share_l1": tot["l1_le1"] / moves,
        "share_linf": tot["linf_le1"] / moves,
        "share_imb_jump": tot["imb_jump2"] / moves,
        "time_windows": {str(w): pooled(hours, "time", w) for w in TIME_S},
        "move_windows": {str(n): pooled(hours, "moves", n) for n in MOVES},
    }


def score(res: dict[str, Any]) -> dict[str, bool]:
    ms = res["markets"]

    def every(f: Any) -> bool:
        return all(f(m, ms[m]) for m in ms)

    return {
        "D1": every(lambda k, m: m["time_windows"]["300"]["moves"]["median"] < STEP3_MOVES_300[k]),
        "D2": every(
            lambda k, m: (
                PAIRS_BAND_300[0] <= m["time_windows"]["300"]["pairs_und"]["median"] <= PAIRS_BAND_300[1]
            )
        ),
        "D3": every(lambda k, m: m["move_windows"][str(REF_N)]["once"]["median"] < ONCE_MAX),
        "D4": every(lambda k, m: m["move_windows"][str(REF_N)]["both_ways"]["median"] >= BOTH_MIN),
        "D5": every(lambda k, m: m["chatter_share"] >= CHATTER_MIN),
        "D6": every(lambda k, m: PRICE_BAND[0] <= m["price_share_of_moves"] <= PRICE_BAND[1]),
        "D7": every(lambda k, m: m["mid_changes_invisible"] >= INVISIBLE_MIN),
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
        info = census_market(fit, cen)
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
        lines.append(
            f"{m}: hours fit {r['fit_hours']} census {r['census_hours']}, skipped {r['skipped']}\n"
            f"  stays {r['stay_share']:.3f}; moves with a mid change {r['price_share_of_moves']:.3f}; mid "
            f"changes without a move {r['mid_changes_invisible']:.3f}; returns {r['chatter_share']:.3f}; "
            f"L1<=1 {r['share_l1']:.3f}, Linf<=1 {r['share_linf']:.3f}"
        )
        for w, d in r["time_windows"].items():
            lines.append(
                f"  {w:>4} s: windows {d['windows']}, moves {d['moves']['median']:.0f}, "
                f"pairs {d['pairs_und']['median']:.0f}/{PAIRS_UND}, once {d['once']['median']:.2f}, "
                f"both ways {d['both_ways']['median']:.2f}"
            )
        for n, d in r["move_windows"].items():
            lines.append(
                f"  {n:>4} moves: windows {d['windows']}, pairs {d['pairs_und']['median']:.0f}/{PAIRS_UND}, "
                f"once {d['once']['median']:.2f}, both ways {d['both_ways']['median']:.2f}, "
                f"returns {d['returns']['median']:.2f}"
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
    res.update(shape=list(SHAPE), time_s=list(TIME_S), moves=list(MOVES))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(report(res))
    print(f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
