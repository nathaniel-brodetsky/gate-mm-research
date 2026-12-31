"""Step 8 of docs/vortex-plan.md: does the flow at an unchanged price survive a fixed grid of prices?

Step 7 left a part of the net flow that turns while the best prices stand still. Two mechanical causes were
open: the levels 2 to 5 are renumbered when a level appears or empties among them, and the price can move
and come back inside one 100 ms batch. This step removes both.

- The deep imbalance is taken over a band of prices at 1 to W ticks behind the best price of its side. As
  long as both best prices stand still the band is the same set of prices, so nothing is renumbered.
- The rows of a batch are in the order of the update ids. The best prices are followed row by row, and a slot
  in which one of them left its place and came back is marked as hidden.

Moves are of three kinds: price (a best price differs between the ends of the slot), hidden, clean. The
statistic is the cyclic part (step 7) of the net flow of the clean moves on the fixed band.

Usage:
    python -m mmlab.mftda.vortex_fixed --root data/raw/gate_vortex --workers 8 \\
        --out results/mftda/vortex_fixed.json
"""

from __future__ import annotations

import argparse
import bisect
import json
import shutil
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmlab.data_ingestion.gate_archive import BASE_URL, archive_ref
from mmlab.data_ingestion.gate_download import fetch
from mmlab.data_ingestion.gate_orderbook_file import BookEvent, iter_orderbook_file
from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_depth as vd
from mmlab.mftda import vortex_price as vp
from mmlab.mftda import vortex_shape as vs
from mmlab.mftda import vortex_shock as sh
from mmlab.orderbook import gate_survey as gs
from mmlab.orderbook.gate_replay import replay
from mmlab.orderbook.l2 import L2Book

I64 = NDArray[np.int64]
F = NDArray[np.float64]
Bools = NDArray[np.bool_]

NSTATE = vd.NSTATE
OFFSETS = (7, 22, 37, 52)  # steps 3 to 7 read the offsets 0, 15, 30 and 45
READ_BEFORE = (0, 15, 30, 45)
WIDTHS = (3, 6, 10, 20, 50, 100)  # ticks; W is the smallest one that reaches level 5 in the fit hours
KINDS = ("price", "hidden", "clean")
VARIANTS = ("rank", "band", "near", "far")  # levels 2-5; 1..W ticks; 1..3 ticks; 4..6 ticks
FLIPS = 9_999
ALPHA = 0.025

# the readings fixed before the run (docs/vortex-plan.md, step 8)
P_VORTEX = 0.01
KEEP_MIN = 0.5
HIDDEN_MIN = 0.03  # M2


# ---------------------------------------------------------------- one hour


def book_slots(events: Iterable[BookEvent], hour_us: int) -> dict[str, Any]:
    """The book at the end of every 100 ms slot of an hour, and the slots in which a best price moved at any
    row of the batch (`stirred`)."""
    n = vc.SLOTS
    cols = 6 + 2 * len(WIDTHS)
    x = np.zeros((n, cols))
    seen, stirred = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    level5 = np.zeros(n)
    held: list[L2Book] = []
    tick: list[Decimal] = []
    first: list[F] = []
    anchor: list[Any] = [None, None]  # the best prices at the end of the batch before

    def state(book: L2Book) -> tuple[F, float] | None:
        bb, ba = book.best_bid(), book.best_ask()
        if bb is None or ba is None:
            return None
        t = tick[0]
        row = np.zeros(cols)
        row[:4] = int(bb / t), int(ba / t), float(book.qty("bid", bb)), float(book.qty("ask", ba))
        far = 0.0
        reach = t * WIDTHS[-1]
        for i, side in enumerate(("bid", "ask")):
            lv = book.levels("bid" if side == "bid" else "ask", vd.DEEP_LEVELS)
            row[4 + i] = sum(float(q) for _, q in lv[1:])
            far += float(abs(lv[-1][0] - lv[0][0]) / t) / 2.0
            j = 6 + i * len(WIDTHS)
            for d, q in book.behind("bid" if side == "bid" else "ask", reach):
                row[j + bisect.bisect_left(WIDTHS, int(d / t))] += float(q)
        return row, far

    def followed() -> Iterator[BookEvent]:
        for ev in events:
            yield ev
            # the replay asks for the next row after it has applied this one
            if held and ev.action != "set":
                b = held[0]
                if b.best_bid() != anchor[0] or b.best_ask() != anchor[1]:
                    k = (ev.ts_us - hour_us) // vc.STEP_US
                    if 0 <= k < n:
                        stirred[k] = True

    def on_snapshot(book: L2Book) -> None:
        held.append(book)
        tick.append(vc.tick_of(book))
        anchor[:] = book.best_bid(), book.best_ask()
        s = state(book)
        if s is not None:
            first.append(s[0])

    def on_batch(ts: int, book: L2Book, rep: Any) -> None:
        anchor[:] = book.best_bid(), book.best_ask()
        k = (ts - hour_us) // vc.STEP_US
        if not 0 <= k < n:
            return
        s = state(book)
        if s is not None:
            x[k], level5[k] = s
            seen[k] = True

    book, rep = replay(followed(), on_snapshot=on_snapshot, on_batch=on_batch)
    if not first:
        raise ValueError("no two-sided book at the snapshot")
    at = np.maximum.accumulate(np.where(seen, np.arange(n), -1))
    full = np.where((at >= 0)[:, None], x[np.maximum(at, 0)], first[0])
    w = len(WIDTHS)
    return {
        "clean": rep.clean,
        "book": book,
        "replay": rep,
        "tick": str(tick[0]),
        "bid": full[:, 0].astype(np.int64),
        "ask": full[:, 1].astype(np.int64),
        "qb": full[:, 2],
        "qa": full[:, 3],
        "db": full[:, 4],
        "da": full[:, 5],
        "bands_b": np.cumsum(full[:, 6 : 6 + w], axis=1),
        "bands_a": np.cumsum(full[:, 6 + w :], axis=1),
        "stirred": stirred,
        "level5": float(np.median(level5[seen])) if seen.any() else float("nan"),
    }


def kinds_of(bid: I64, ask: I64, stirred: Bools) -> I64:
    """Per step from slot 1: 0 price, 1 hidden, 2 clean."""
    moved = (np.diff(bid) != 0) | (np.diff(ask) != 0)
    return np.where(moved, 0, np.where(stirred[1:], 1, 2)).astype(np.int64)


def variant_imbalance(h: dict[str, Any], variant: str, width: int) -> F:
    if variant == "rank":
        return vd.deep_imbalance(h["db"], h["da"])
    b, a = h["bands_b"], h["bands_a"]
    if variant == "band":
        i = WIDTHS.index(width)
        return vd.deep_imbalance(b[:, i], a[:, i])
    if variant == "near":
        return vd.deep_imbalance(b[:, 0], a[:, 0])
    if variant == "far":
        return vd.deep_imbalance(b[:, 1] - b[:, 0], a[:, 1] - a[:, 0])
    raise ValueError(variant)


def split_kinds(s: I64, kind: I64) -> I64:
    """Moves by kind x from x to; kind[i] is the kind of the slot in which s[i - 1] became s[i]."""
    u, v, k = s[:-1], s[1:], kind[1:]
    m = u != v
    key = (k[m] * NSTATE + u[m]) * NSTATE + v[m]
    n = len(KINDS)
    return np.bincount(key, minlength=n * NSTATE**2).reshape(n, NSTATE, NSTATE).astype(np.int64)


def states(best: F, deep: F, e1: F, e2: F) -> I64:
    b = np.searchsorted(e1, best, side="right")
    d = np.searchsorted(e2, deep, side="right")
    return (b * vd.SHAPE[1] + d).astype(np.int64)


def _hour(task: tuple[str, str, str, str, dict[str, Any] | None]) -> dict[str, Any]:
    """Without a grid: the imbalances of the hour (fit). With one: the counts of the moves (test)."""
    market, hour_s, root_s, base, grid = task
    h = datetime.strptime(hour_s, "%Y-%m-%dT%H").replace(tzinfo=UTC)
    if h < gs.START or h + timedelta(hours=1) > vc.DEV_END:
        raise ValueError(f"hour outside the development months: {hour_s}")
    out: dict[str, Any] = {"market": market, "hour": hour_s, "ok": False}
    root = Path(root_s) / f"fixed-{market}-{hour_s}"
    try:
        ref = archive_ref(gs.BIZ, "orderbooks", market, h.strftime("%Y%m"), h.day, h.hour, base)
        path = fetch(ref, root)
        if path is None:
            return out | {"error": "missing"}
        b = book_slots(iter_orderbook_file(path, "futures"), int(h.timestamp()) * 1_000_000)
        if not b["clean"]:
            return out | {"error": "replay not clean"}
        out["level5"] = b["level5"]
        if grid is None:
            out["imb"] = {
                (v, w): variant_imbalance(b, v, w)[vs.HEAD :].astype(np.float32)
                for v in VARIANTS
                for w in (WIDTHS if v == "band" else WIDTHS[:1])
            }
        else:
            best = vd.deep_imbalance(b["qb"], b["qa"])
            kind = kinds_of(b["bid"], b["ask"], b["stirred"])[vs.HEAD :]
            split, empty = [], []
            for v in VARIANTS:
                deep = variant_imbalance(b, v, grid["width"])
                s = states(best, deep, np.array(grid["best"]), np.array(grid[v]))[vs.HEAD :]
                split.append(split_kinds(s, kind))
                empty.append(float((deep == 0).mean()))
            out["split"], out["zero"] = np.array(split), empty
            out["slots"] = np.bincount(kind, minlength=len(KINDS)).tolist()
        out["ok"] = True
    except Exception as e:  # one unreadable hour is recorded and skipped
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return out


# ---------------------------------------------------------------- the hours together


def make_grid(fit: Sequence[dict[str, Any]], best: Sequence[float]) -> dict[str, Any]:
    reach = float(np.median([r["level5"] for r in fit]))
    width = next((w for w in WIDTHS if w >= reach), WIDTHS[-1])
    grid: dict[str, Any] = {"level5_ticks": reach, "width": width, "best": list(best)}
    for v in VARIANTS:
        x = np.concatenate([r["imb"][(v, width if v == "band" else WIDTHS[0])] for r in fit])
        grid[v] = [float(e) for e in vc.edges_of(x.astype(np.float64))]
    return grid


def cyclic(c: I64, flips: F) -> dict[str, float]:
    """The cyclic part of the net flow of the counts c (hours x from x to), its p-value and its rms."""
    n = (c + c.transpose(0, 2, 1)).sum(axis=0)[vp.IU].astype(np.float64)
    w = np.divide(1.0, n, out=np.zeros_like(n), where=n > 0)
    moves = float(n.sum())
    e = vp.energy(vp.upper(c) @ vp.cyclic_projector(n).T, w, flips)
    return e | {"moves": moves, "rms": float(np.sqrt(max(e["excess"], 0.0) / moves))}


def price_share(split: I64) -> float:
    """Share of the net flow carried by price moves; each half of the hours is measured along the other."""
    tot = split.sum(axis=(0, 1))
    n = (tot + tot.T)[vp.IU].astype(np.float64)
    w = np.divide(1.0, n, out=np.zeros_like(n), where=n > 0)
    halves = [split[::2].sum(axis=0), split[1::2].sum(axis=0)]
    part = whole = 0.0
    for a, b in (halves, halves[::-1]):
        along = vp.upper(b.sum(axis=0)) * w
        part += float(vp.upper(a[0]) @ along)
        whole += float(vp.upper(a.sum(axis=0)) @ along)
    return part / whole


def analyse(split: I64, flips: F) -> dict[str, Any]:
    """One variant: hours x kind x from x to."""
    tot = split.sum(axis=1)
    moves = split.sum(axis=(0, 2, 3)).astype(np.float64)
    n = (tot + tot.transpose(0, 2, 1)).sum(axis=0)[vp.IU].astype(np.float64)
    w = np.divide(1.0, n, out=np.zeros_like(n), where=n > 0)
    e = vp.energy(vp.upper(tot), w, flips)
    return {
        "moves": dict(zip(KINDS, moves.tolist(), strict=True)),
        "all": e | {"rms": float(np.sqrt(max(e["excess"], 0.0) / moves.sum()))},
        "price_share_flow": price_share(split),
        "quiet_cyclic": cyclic(split[:, 1] + split[:, 2], flips),
        "clean_cyclic": cyclic(split[:, 2], flips),
        "ratchet": sh.mean_test(vp.ratchet(tot)[:, None], flips),
        "ratchet_clean": sh.mean_test(vp.ratchet(split[:, 2])[:, None], flips),
        "counts": {k: split[:, i].sum(axis=0).tolist() for i, k in enumerate(KINDS)},
    }


def verdict(m: dict[str, Any]) -> dict[str, Any]:
    p = m["variants"]["band"]["clean_cyclic"]
    ref = m["variants"]["rank"]["quiet_cyclic"]
    kept = p["rms"] / ref["rms"] if ref["rms"] > 0 else None
    if kept is None or ref["p"] > ALPHA:
        what = "nothing to explain"
    elif p["p"] <= P_VORTEX:
        what = "V" if kept >= KEEP_MIN else "R with a remainder"
    else:
        what = "R" if kept < KEEP_MIN else "undecided"
    return {"p": p["p"], "kept": kept, "verdict": what}


def score(res: dict[str, Any]) -> dict[str, bool]:
    ms = res["markets"].values()

    def every(f: Any) -> bool:
        return all(bool(f(m, m["variants"]["rank"], m["variants"]["band"])) for m in ms)

    def hidden(m: dict[str, Any]) -> float:
        x = m["variants"]["rank"]["moves"]
        return float(x["hidden"] / (x["hidden"] + x["clean"]))

    return {
        "M1": every(lambda m, r, b: r["quiet_cyclic"]["p"] <= ALPHA),
        "M2": every(lambda m, r, b: hidden(m) >= HIDDEN_MIN),
        "M3": every(lambda m, r, b: r["clean_cyclic"]["rms"] < r["quiet_cyclic"]["rms"]),
        "M4": every(lambda m, r, b: m["verdict"]["kept"] is not None and m["verdict"]["kept"] < KEEP_MIN),
        "M5": every(lambda m, r, b: b["clean_cyclic"]["p"] <= P_VORTEX),
        "M6": every(lambda m, r, b: b["all"]["p"] <= ALPHA),
        "M7": every(lambda m, r, b: b["ratchet"]["p"] <= ALPHA and b["ratchet"]["mean"][0] > 0),
    }


def run(
    root: Path,
    hours_csv: Path = vc.HOURS_CSV,
    base: str = BASE_URL,
    workers: int = 1,
    every: int = vc.EVERY,
    fit_offset: int = vc.FIT_OFFSET,
    offsets: Sequence[int] = OFFSETS,
    read_before: Sequence[int] = READ_BEFORE,
    edges: dict[str, Any] | None = None,
    seed: int = 20270103,
) -> dict[str, Any]:
    edges = json.loads(sh.EDGES.read_text())["markets"] if edges is None else edges
    out: dict[str, Any] = {"markets": {}, "offsets": list(offsets), "variants": list(VARIANTS)}
    for mi, m in enumerate(vc.MARKETS):
        good = vc.good_hours(hours_csv, m)
        hs = sorted(h for o in offsets for h in vc.pick(good, o, every))
        if set(hs) & {h for o in read_before for h in vc.pick(good, o, every)}:
            raise ValueError("an hour of this step was read before")
        fit = vc._map(
            _hour, [(m, h, str(root), base, None) for h in vc.pick(good, fit_offset, every)], workers
        )
        grid = make_grid([r for r in fit if r["ok"]], edges[m]["edges_best"])
        res = vc._map(_hour, [(m, h, str(root), base, grid) for h in hs], workers)
        ok = [r for r in res if r["ok"]]
        split = np.array([r["split"] for r in ok])
        flips = sh.sign_flips(len(ok), FLIPS, np.random.default_rng([seed, mi]))
        info: dict[str, Any] = {
            "hours": len(ok),
            "skipped": dict(Counter(r.get("error", "?") for r in res if not r["ok"])),
            "fit_skipped": dict(Counter(r.get("error", "?") for r in fit if not r["ok"])),
            "grid": grid,
            "slots": dict(zip(KINDS, np.sum([r["slots"] for r in ok], axis=0).tolist(), strict=True)),
            "zero_deep": dict(zip(VARIANTS, np.mean([r["zero"] for r in ok], axis=0).tolist(), strict=True)),
            "variants": {v: analyse(split[:, i], flips) for i, v in enumerate(VARIANTS)},
        }
        info["verdict"] = verdict(info)
        out["markets"][m] = info
    out["score"] = score(out)
    return out


def report(res: dict[str, Any]) -> str:
    lines = []
    for m, r in res["markets"].items():
        g, t = r["grid"], sum(r["slots"].values())
        lines.append(
            f"{m}: hours {r['hours']}, skipped {r['skipped']}, fit skipped {r['fit_skipped']}; level 5 at "
            f"{g['level5_ticks']:.1f} ticks, band 1..{g['width']} ticks"
        )
        lines.append(
            "  slots: "
            + ", ".join(f"{k} {x / t:.4f}" for k, x in r["slots"].items())
            + "; deep imbalance exactly 0: "
            + ", ".join(f"{k} {x:.3f}" for k, x in r["zero_deep"].items())
        )
        for v, a in r["variants"].items():
            x = a["moves"]
            q, c = a["quiet_cyclic"], a["clean_cyclic"]
            lines.append(
                f"  {v:>4}: moves price {x['price']:.0f} hidden {x['hidden']:.0f} clean {x['clean']:.0f}; "
                f"all rms {a['all']['rms']:.4f} p {a['all']['p']:.4f}; share of the flow in price moves "
                f"{a['price_share_flow']:.3f}"
            )
            lines.append(
                f"        cyclic part, price unchanged: rms {q['rms']:.4f} p {q['p']:.4f}; without hidden "
                f"moves: rms {c['rms']:.4f} p {c['p']:.4f}"
            )
            lines.append(
                f"        ratchet {a['ratchet']['mean'][0]:+.4f} p {a['ratchet']['p']:.4f}; clean moves "
                f"{a['ratchet_clean']['mean'][0]:+.4f} p {a['ratchet_clean']['p']:.4f}"
            )
        k = r["verdict"]["kept"]
        lines.append(
            f"  verdict: {r['verdict']['verdict']} (p {r['verdict']['p']:.4f}, kept "
            f"{'none' if k is None else format(k, '.3f')} of the rms of the levels)"
        )
    lines.append(json.dumps(res["score"]))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    t0 = time.time()
    res = run(args.root, workers=args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(report(res))
    print(f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
