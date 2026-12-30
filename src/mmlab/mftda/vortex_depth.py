"""Step 4 of docs/vortex-plan.md: a second coordinate from the depth of the book.

Step 3c showed that the chain of shapes is one coordinate in practice (the imbalance at the best price; the
spread is one tick in 99% of the steps) and that its returns are not threshold chatter. A cycle needs a
second coordinate that varies. This step adds one: the imbalance of the summed sizes on levels 2 to 5 of
each side, (bid - ask) / (bid + ask), in five bins with equal frequency fitted on the fit hours. The state
is the pair (imbalance at the best price, imbalance on levels 2 to 5): 25 states, 300 pairs. The chain is
read at its moves. Two readings are compared: the plain bins and a hysteresis of 0.04 on both imbalances.

Also reported, without a prediction: the correlation between the 100 ms changes of the two imbalances at
lags from -10 to +10 steps. Same hours and development months as steps 3 to 3c. Nothing about circulation
is estimated: no area, no flux, no test.

Usage:
    python -m mmlab.mftda.vortex_depth --root data/raw/gate_vortex --workers 8 \\
        --out results/mftda/vortex_depth.json
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmlab.data_ingestion.gate_archive import BASE_URL, archive_ref
from mmlab.data_ingestion.gate_download import fetch
from mmlab.data_ingestion.gate_orderbook_file import iter_orderbook_file
from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_filter as vf
from mmlab.mftda import vortex_shape as vs
from mmlab.orderbook import gate_survey as gs
from mmlab.orderbook.gate_replay import replay
from mmlab.orderbook.l2 import L2Book

I64 = NDArray[np.int64]
F = NDArray[np.float64]

SHAPE = (5, 5)
NSTATE = 25
PAIRS_UND = NSTATE * (NSTATE - 1) // 2
DEEP_LEVELS = 5  # levels 2 to 5 are the deep ones
MARGIN = vf.MARGINS["hyst10"]
VARIANTS = ("plain", "hyst10")
LAGS = tuple(range(-10, 11))
REF_N = 200
# step 3b, plain (results/mftda/vortex_shape.json): median distinct pairs in a window of 300 s
STEP3B_PAIRS_300 = {"BTC_USDT": 14.0, "ETH_USDT": 16.0}

# the readings fixed before the run (docs/vortex-plan.md, step 4)
RETURNS_RANGE = (0.30, 0.50)  # G1
PAIRS_BAND_300 = (20.0, 60.0)  # G2
DEEP_MOVE_BAND = (0.15, 0.60)  # G3
EFF_STATES_MIN = 10.0  # G4
DIAG_MAX = 0.15  # G5
L1_MIN = 0.55  # G6
RETURNS_MAX_OTHER = 0.25  # G7 (the second assistant's guess)
PAIRS_GAIN_MIN = 2.0  # G8 (the second assistant's guess)


def depth_states(events: Any, hour_us: int) -> dict[str, Any]:
    """As `vortex_census.hour_states`, with the summed sizes on levels 2 to 5 of each side added."""
    tick: list[Any] = []
    n = vc.SLOTS
    bid = np.zeros(n, dtype=np.int64)
    ask = np.zeros(n, dtype=np.int64)
    qb, qa, db, da = (np.zeros(n) for _ in range(4))
    seen = np.zeros(n, dtype=bool)
    start: list[tuple[int, int, float, float, float, float]] = []

    def state(book: L2Book, t: Any) -> tuple[int, int, float, float, float, float] | None:
        bb, ba = book.best_bid(), book.best_ask()
        if bb is None or ba is None:
            return None
        deep_b = sum(float(q) for _, q in book.levels("bid", DEEP_LEVELS)[1:])
        deep_a = sum(float(q) for _, q in book.levels("ask", DEEP_LEVELS)[1:])
        return (
            int(bb / t),
            int(ba / t),
            float(book.qty("bid", bb)),
            float(book.qty("ask", ba)),
            deep_b,
            deep_a,
        )

    def on_snapshot(book: L2Book) -> None:
        tick.append(vc.tick_of(book))
        s = state(book, tick[0])
        if s is not None:
            start.append(s)

    def on_batch(ts: int, book: L2Book, rep: Any) -> None:
        k = (ts - hour_us) // vc.STEP_US
        if not 0 <= k < n or not tick:
            return
        s = state(book, tick[0])
        if s is None:
            return
        bid[k], ask[k], qb[k], qa[k], db[k], da[k] = s
        seen[k] = True

    _, rep = replay(events, on_snapshot=on_snapshot, on_batch=on_batch)
    if not start:
        raise ValueError("no two-sided book at the snapshot")
    last = start[0]
    for k in range(n):
        if seen[k]:
            last = (int(bid[k]), int(ask[k]), float(qb[k]), float(qa[k]), float(db[k]), float(da[k]))
        else:
            bid[k], ask[k], qb[k], qa[k], db[k], da[k] = last
    return {
        "tick": str(tick[0]),
        "clean": rep.clean,
        "batches": rep.batches,
        "bid": bid,
        "ask": ask,
        "qb": qb,
        "qa": qa,
        "db": db,
        "da": da,
    }


def deep_imbalance(db: F, da: F) -> F:
    """Per step from slot 1: (bid - ask) / (bid + ask) of the sizes on levels 2 to 5, or 0 if both are 0."""
    tot = db + da
    return np.where(tot > 0, (db - da) / np.where(tot > 0, tot, 1.0), 0.0)[1:]


def _hour(task: tuple[str, str, str, str]) -> dict[str, Any]:
    market, hour_s, root_s, base = task
    h = datetime.strptime(hour_s, "%Y-%m-%dT%H").replace(tzinfo=UTC)
    if h < gs.START or h + timedelta(hours=1) > vc.DEV_END:
        raise ValueError(f"hour outside the development months: {hour_s}")
    out: dict[str, Any] = {"market": market, "hour": hour_s, "ok": False}
    root = Path(root_s) / f"{market}-{hour_s}"
    try:
        ref = archive_ref(gs.BIZ, "orderbooks", market, h.strftime("%Y%m"), h.day, h.hour, base)
        path = fetch(ref, root)
        if path is None:
            out["error"] = "missing"
            return out
        events: Any = iter_orderbook_file(path, "futures")
        hs = depth_states(events, int(h.timestamp()) * 1_000_000)
        out["tick"], out["clean"], out["batches"] = hs["tick"], hs["clean"], hs["batches"]
        if not hs["clean"]:
            out["error"] = "replay not clean"
            return out
        dm, sp, imb = vc.steps(hs["bid"], hs["ask"], hs["qb"], hs["qa"])
        out.update(
            dm=dm.astype(np.int8),
            sp=sp.astype(np.int8),
            imb=imb.astype(np.float32),
            deep=deep_imbalance(hs["db"], hs["da"]).astype(np.float32),
            ok=True,
        )
    except Exception as e:  # one unreadable hour is recorded and skipped
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return out


def bins_for(variant: str, x: F, edges: F) -> I64:
    if variant == "plain":
        return np.searchsorted(edges, x, side="right").astype(np.int64)
    if variant == "hyst10":
        return vf.hysteresis_bins(x, edges, MARGIN)
    raise ValueError(variant)


def depth_ids(variant: str, r: dict[str, Any], e1: F, e2: F) -> I64:
    b1 = bins_for(variant, r["imb"].astype(np.float64), e1)
    b2 = bins_for(variant, r["deep"].astype(np.float64), e2)
    return np.ravel_multi_index((b1, b2), SHAPE).astype(np.int64)


def lag_corr(x: F, y: F, lags: Sequence[int] = LAGS) -> list[float]:
    """Correlation of the changes dx(t) and dy(t + k) for each lag k (NaN where a series is constant)."""
    dx, dy = np.diff(x), np.diff(y)
    out = []
    for k in lags:
        a, b = (dx[: len(dx) - k], dy[k:]) if k >= 0 else (dx[-k:], dy[: len(dy) + k])
        if len(a) < 3 or a.std() == 0 or b.std() == 0:
            out.append(math.nan)
        else:
            out.append(float(np.corrcoef(a, b)[0, 1]))
    return out


def hour_census(r: dict[str, Any], variant: str, e1: F, e2: F) -> dict[str, Any]:
    s = depth_ids(variant, r, e1, e2)
    out: dict[str, Any] = {"time": {}, "moves": {}}
    for w in vs.TIME_S:
        out["time"][w] = [vs.jump_stats(vs.jump_chain(s[a:b])[0], NSTATE) for a, b in vc.windows(len(s), w)]
    seq = vs.jump_chain(s[vs.HEAD :])[0]
    for n in vs.MOVES:
        out["moves"][n] = [vs.jump_stats(seq[a:b], NSTATE) for a, b in vs.move_windows(len(seq) - 1, n)]
    c = np.column_stack(np.unravel_index(seq, SHAPE))
    d = np.abs(np.diff(c, axis=0))
    out["n_steps"] = len(s) - vs.HEAD
    out["n_moves"] = len(seq) - 1
    out["returns"] = int((seq[2:] == seq[:-2]).sum())
    out["return_base"] = max(len(seq) - 2, 0)
    out["l1_le1"] = int((d.sum(axis=1) <= 1).sum())
    out["linf_le1"] = int((d.max(axis=1) <= 1).sum())
    out["moves_best"] = int((d[:, 0] > 0).sum())
    out["moves_deep"] = int((d[:, 1] > 0).sum())
    out["moves_both"] = int(((d[:, 0] > 0) & (d[:, 1] > 0)).sum())
    out["deep_jump2"] = int((d[:, 1] >= 2).sum())
    out["visits"] = np.bincount(seq, minlength=NSTATE).tolist()
    return out


def pooled(hours: Sequence[dict[str, Any]], key: str, k: int) -> dict[str, Any]:
    rows = [w for h in hours for w in h[key][k]]
    res: dict[str, Any] = {"windows": len(rows)}
    for stat in ("moves", "states", "pairs_und", "both_ways", "once", "twice", "five_plus", "returns"):
        res[stat] = vc.quantiles([w[stat] for w in rows]) if rows else {"n": 0}
    return res


def census_variant(variant: str, cen: Sequence[dict[str, Any]], e1: F, e2: F) -> dict[str, Any]:
    hours = [hour_census(r, variant, e1, e2) for r in cen]
    tot = {k: sum(h[k] for h in hours) for k in hours[0] if k not in ("time", "moves", "visits")}
    visits = np.sum([h["visits"] for h in hours], axis=0).astype(np.float64)
    share = visits / visits.sum()
    nz = share[share > 0]
    mv = tot["n_moves"]
    return {
        "visit_share": [float(x) for x in share],
        "effective_states": float(np.exp(-(nz * np.log(nz)).sum())),
        "stay_share": 1.0 - mv / tot["n_steps"],
        "chatter_share": tot["returns"] / tot["return_base"],
        "share_l1": tot["l1_le1"] / mv,
        "share_linf": tot["linf_le1"] / mv,
        "share_move_best": tot["moves_best"] / mv,
        "share_move_deep": tot["moves_deep"] / mv,
        "share_move_both": tot["moves_both"] / mv,
        "share_deep_jump2": tot["deep_jump2"] / mv,
        "time_windows": {str(w): pooled(hours, "time", w) for w in vs.TIME_S},
        "move_windows": {str(n): pooled(hours, "moves", n) for n in vs.MOVES},
    }


def census_market(fit: Sequence[dict[str, Any]], cen: Sequence[dict[str, Any]]) -> dict[str, Any]:
    e1 = vc.edges_of(np.concatenate([r["imb"].astype(np.float64) for r in fit]))
    e2 = vc.edges_of(np.concatenate([r["deep"].astype(np.float64) for r in fit]))
    corr = np.array(
        [lag_corr(r["imb"].astype(np.float64), r["deep"].astype(np.float64)) for r in cen], dtype=np.float64
    )
    return {
        "edges_best": [float(e) for e in e1],
        "edges_deep": [float(e) for e in e2],
        "deep_zero_share": float(np.mean(np.concatenate([r["deep"] == 0 for r in cen]))),
        "lag_corr": {
            "lags": list(LAGS),
            "mean": [float(x) for x in np.nanmean(corr, axis=0)],
            "hours_positive": [int((corr[:, i] > 0).sum()) for i in range(len(LAGS))],
            "hours": len(cen),
        },
        "variants": {v: census_variant(v, cen, e1, e2) for v in VARIANTS},
    }


def score(res: dict[str, Any]) -> dict[str, bool]:
    ms = res["markets"]

    def every(f: Any) -> bool:
        return all(f(k, m["variants"]["plain"]) for k, m in ms.items())

    def pairs(m: dict[str, Any]) -> float:
        return float(m["time_windows"]["300"]["pairs_und"]["median"])

    return {
        "G1": every(lambda k, m: RETURNS_RANGE[0] <= m["chatter_share"] <= RETURNS_RANGE[1]),
        "G2": every(lambda k, m: PAIRS_BAND_300[0] <= pairs(m) <= PAIRS_BAND_300[1]),
        "G3": every(lambda k, m: DEEP_MOVE_BAND[0] <= m["share_move_deep"] <= DEEP_MOVE_BAND[1]),
        "G4": every(lambda k, m: m["effective_states"] >= EFF_STATES_MIN),
        "G5": every(lambda k, m: m["share_move_both"] <= DIAG_MAX),
        "G6": every(lambda k, m: m["share_l1"] >= L1_MIN),
        "G7": every(lambda k, m: m["chatter_share"] < RETURNS_MAX_OTHER),
        "G8": every(lambda k, m: pairs(m) >= PAIRS_GAIN_MIN * STEP3B_PAIRS_300[k]),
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
        res = vc._map(_hour, [(m, h, str(root), base) for h in fit_h + cen_h], workers)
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


def med(q: dict[str, Any]) -> float:
    return float(q.get("median", math.nan))


def report(res: dict[str, Any]) -> str:
    lines = []
    for m, r in res["markets"].items():
        lc = r["lag_corr"]
        i0 = lc["lags"].index(0)
        best = max(range(len(lc["lags"])), key=lambda i: abs(lc["mean"][i]))
        lines.append(
            f"{m}: hours fit {r['fit_hours']} census {r['census_hours']}, skipped {r['skipped']}; "
            f"deep imbalance exactly 0 in {r['deep_zero_share']:.3f} of the steps; corr of changes at lag 0 "
            f"{lc['mean'][i0]:.3f}, largest {lc['mean'][best]:.3f} at lag {lc['lags'][best]}"
        )
        for v, d in r["variants"].items():
            lines.append(
                f"  {v}: effective states {d['effective_states']:.1f}/{NSTATE}; stays {d['stay_share']:.3f}; "
                f"returns {d['chatter_share']:.3f}; L1<=1 {d['share_l1']:.3f}; moves changing best "
                f"{d['share_move_best']:.3f}, deep {d['share_move_deep']:.3f}, "
                f"both {d['share_move_both']:.3f}"
            )
            for w, t in d["time_windows"].items():
                lines.append(
                    f"    {w:>4} s: moves {med(t['moves']):.0f}, pairs {med(t['pairs_und']):.0f}/"
                    f"{PAIRS_UND}, once {med(t['once']):.2f}, both ways {med(t['both_ways']):.2f}"
                )
            for n, t in d["move_windows"].items():
                lines.append(
                    f"    {n:>4} moves: pairs {med(t['pairs_und']):.0f}/{PAIRS_UND}, once "
                    f"{med(t['once']):.2f}, both ways {med(t['both_ways']):.2f}, "
                    f"returns {med(t['returns']):.2f}"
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
    res.update(shape=list(SHAPE), time_s=list(vs.TIME_S), moves=list(vs.MOVES), margin=MARGIN)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(report(res))
    print(f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
