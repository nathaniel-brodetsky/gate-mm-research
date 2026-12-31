"""Step 9 of docs/vortex-plan.md: the flow at fixed prices on other contracts of the same venue.

The statistic, the three kinds of moves and the verdict are those of step 8 (`vortex_fixed`). New are the
contracts and the rule for a good hour. The archive has no slices for these contracts, so an hour is good if
its replay is clean, its last row comes at least 50 minutes after the snapshot and the book at its end equals
the snapshot of the next hour, level by level. Hours are taken from a fixed grid over the development months,
the same for every contract. The edges of both imbalances and the width of the band are fitted per contract
on its own fit hours.

Usage:
    python -m mmlab.mftda.vortex_wide --root data/raw/gate_vortex --workers 8 \\
        --parts data/raw/gate_vortex_parts9 --out results/mftda/vortex_wide.json
"""

from __future__ import annotations

import argparse
import json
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
from mmlab.mftda import vortex_depth as vd
from mmlab.mftda import vortex_fixed as vf
from mmlab.mftda import vortex_price as vp
from mmlab.mftda import vortex_shape as vs
from mmlab.mftda import vortex_shock as sh
from mmlab.orderbook import gate_survey as gs
from mmlab.orderbook.gate_coverage import TRUNCATED_S
from mmlab.orderbook.gate_replay import check_chain

F = NDArray[np.float64]

MAIN = ("SOL_USDT", "DOGE_USDT", "XRP_USDT")
WIDE = ("BNB_USDT", "AVAX_USDT", "DOT_USDT", "FIL_USDT", "MATIC_USDT", "NEAR_USDT")
STEP = 71  # hours; has no common factor with 24, so all hours of the day come in turn
TEST_OFFSET = 10
FIT_STEP, FIT_OFFSET = 284, 45
FLIPS = 9_999
ENTER = 0.7  # share of good hours that a contract needs, in the fit and in the test hours
STEP8 = Path("results/mftda/vortex_fixed.json")

# the readings fixed before the run (docs/vortex-plan.md, step 9)
ALPHA = 0.01
LIKE_MIN = 0.5  # N4
WIDE_MIN = 4  # N5, N6: of the six contracts


def grid_hours(step: int, offset: int, start: datetime = gs.START, end: datetime = vc.DEV_END) -> list[str]:
    """Every `step`-th hour from `offset`; the hour after each is also before `end`."""
    n = int((end - start).total_seconds() // 3600) - 1
    return [(start + timedelta(hours=i)).strftime("%Y-%m-%dT%H") for i in range(offset, n, step)]


def _hour(task: tuple[str, str, str, str, dict[str, Any] | None]) -> dict[str, Any]:
    """Without a grid: the imbalances of a fit hour. With one: the counts of the moves of a test hour."""
    market, hour_s, root_s, base, grid = task
    h = datetime.strptime(hour_s, "%Y-%m-%dT%H").replace(tzinfo=UTC)
    nxt = h + timedelta(hours=1)
    if h < gs.START or nxt + timedelta(hours=1) > vc.DEV_END:
        raise ValueError(f"hour outside the development months: {hour_s}")
    out: dict[str, Any] = {"market": market, "hour": hour_s, "ok": False}
    root = Path(root_s) / f"wide-{market}-{hour_s}"
    try:
        path, after = (
            fetch(archive_ref(gs.BIZ, "orderbooks", market, t.strftime("%Y%m"), t.day, t.hour, base), root)
            for t in (h, nxt)
        )
        if path is None or after is None:
            return out | {"error": "missing"}
        b = vf.book_slots(iter_orderbook_file(path, "futures"), int(h.timestamp()) * 1_000_000)
        rep = b["replay"]
        if not b["clean"]:
            return out | {"error": "replay not clean"}
        if (rep.last_ts_us - rep.snapshot_ts_us) / 1e6 < TRUNCATED_S:
            return out | {"error": "hour not complete"}
        if not check_chain(b["book"], rep, *gs._snapshot(after)).ok:
            return out | {"error": "next hour does not link"}
        out["level5"], out["tick"] = b["level5"], b["tick"]
        best = vd.deep_imbalance(b["qb"], b["qa"])
        if grid is None:
            out["best"] = best[vs.HEAD :].astype(np.float32)
            out["imb"] = {
                (v, w): vf.variant_imbalance(b, v, w)[vs.HEAD :].astype(np.float32)
                for v in vf.VARIANTS
                for w in (vf.WIDTHS if v == "band" else vf.WIDTHS[:1])
            }
        else:
            kind = vf.kinds_of(b["bid"], b["ask"], b["stirred"])[vs.HEAD :]
            split, zero = [], []
            for v in vf.VARIANTS:
                deep = vf.variant_imbalance(b, v, grid["width"])
                s = vf.states(best, deep, np.array(grid["best"]), np.array(grid[v]))[vs.HEAD :]
                split.append(vf.split_kinds(s, kind))
                zero.append(float((deep == 0).mean()))
            out["split"], out["zero"] = np.array(split), zero
            out["slots"] = np.bincount(kind, minlength=len(vf.KINDS)).tolist()
            out["spread"] = float((b["ask"] - b["bid"] == 1).mean())
        out["ok"] = True
    except Exception as e:  # one unreadable hour is recorded and skipped
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return out


def clean_z(counts: Any) -> F:
    """The standardised cyclic part of the net flow of the clean moves, over the pairs."""
    c = np.array(counts, dtype=np.float64)
    n = (c + c.T)[vp.IU]
    y = vp.cyclic_projector(n) @ (c - c.T)[vp.IU]
    out: F = np.divide(y, np.sqrt(n), out=np.zeros_like(n), where=n > 0)
    return out


def mirror(z: F) -> float:
    """Correlation of the flow with its image under the exchange of bid and ask."""
    m = np.zeros((vf.NSTATE, vf.NSTATE))
    m[vp.IU] = z
    m -= m.T
    return float(np.corrcoef(z, m[::-1, ::-1][vp.IU])[0, 1])


def _errors(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(r.get("error", "?") for r in rows if not r["ok"]))


def contract(
    market: str,
    root: Path,
    base: str,
    workers: int,
    hours: tuple[Sequence[str], Sequence[str]],
    template: F,
    seed: Sequence[int],
) -> dict[str, Any]:
    fit = vc._map(_hour, [(market, h, str(root), base, None) for h in hours[0]], workers)
    good = [r for r in fit if r["ok"]]
    info: dict[str, Any] = {"fit_hours": len(good), "fit_skipped": _errors(fit), "enters": False}
    if len(good) < ENTER * len(fit):
        return info
    edges = vc.edges_of(np.concatenate([r["best"] for r in good]).astype(np.float64))
    grid = vf.make_grid(good, [float(e) for e in edges])
    info["grid"] = grid
    res = vc._map(_hour, [(market, h, str(root), base, grid) for h in hours[1]], workers)
    ok = [r for r in res if r["ok"]]
    info.update(hours=len(ok), skipped=_errors(res), ticks=dict(Counter(r["tick"] for r in ok)))
    if len(ok) < ENTER * len(res):
        return info
    split = np.array([r["split"] for r in ok])
    flips = sh.sign_flips(len(ok), FLIPS, np.random.default_rng(list(seed)))
    info["enters"] = True
    info["slots"] = dict(zip(vf.KINDS, np.sum([r["slots"] for r in ok], axis=0).tolist(), strict=True))
    info["zero_deep"] = dict(zip(vf.VARIANTS, np.mean([r["zero"] for r in ok], axis=0).tolist(), strict=True))
    info["spread_one_tick"] = float(np.mean([r["spread"] for r in ok]))
    info["variants"] = {v: vf.analyse(split[:, i], flips) for i, v in enumerate(vf.VARIANTS)}
    info["verdict"] = vf.verdict(info)
    z = clean_z(info["variants"]["band"]["counts"]["clean"])
    info["like_step8"] = float(np.corrcoef(z, template)[0, 1])
    info["mirror"] = mirror(z)
    return info


def repeats(m: dict[str, Any]) -> bool:
    """Verdict V, and a positive ratchet of the clean moves on the band."""
    if not m["enters"]:
        return False
    r = m["variants"]["band"]["ratchet_clean"]
    return bool(m["verdict"]["verdict"] == "V" and r["p"] <= ALPHA and r["mean"][0] > 0)


def score(ms: dict[str, Any]) -> dict[str, Any]:
    main = [ms[m] for m in MAIN]
    wide = [ms[m] for m in WIDE]

    def every(f: Any) -> bool:
        return all(m["enters"] and bool(f(m)) for m in main)

    n_main, n_wide = sum(map(repeats, main)), sum(map(repeats, wide))
    if sum(m["enters"] for m in main) < 2:
        outcome = "not tested"
    elif n_main == len(MAIN) and n_wide >= WIDE_MIN:
        outcome = "repeats"
    elif n_main >= 2:
        outcome = "repeats on part of the contracts"
    else:
        outcome = "does not repeat"
    return {
        "N1": every(lambda m: m["variants"]["band"]["all"]["p"] <= ALPHA),
        "N2": every(lambda m: m["verdict"]["verdict"] == "V"),
        "N3": every(
            lambda m: (
                m["variants"]["band"]["ratchet_clean"]["p"] <= ALPHA
                and m["variants"]["band"]["ratchet_clean"]["mean"][0] > 0
            )
        ),
        "N4": every(lambda m: m["like_step8"] > LIKE_MIN),
        "N5": sum(m["enters"] and m["verdict"]["verdict"] == "V" for m in wide) >= WIDE_MIN,
        "N6": n_wide >= WIDE_MIN,
        "main_repeats": n_main,
        "wide_repeats": n_wide,
        "outcome": outcome,
    }


def run(
    root: Path,
    parts: Path,
    base: str = BASE_URL,
    workers: int = 1,
    hours: tuple[Sequence[str], Sequence[str]] | None = None,
    step8: dict[str, Any] | None = None,
    seed: int = 20270104,
) -> dict[str, Any]:
    """Each contract is written to `parts` when it is done, so a run that is cut off goes on from there."""
    hours = (grid_hours(FIT_STEP, FIT_OFFSET), grid_hours(STEP, TEST_OFFSET)) if hours is None else hours
    if set(hours[0]) & set(hours[1]):
        raise ValueError("fit and test hours overlap")
    step8 = json.loads(STEP8.read_text())["markets"] if step8 is None else step8
    template = np.sum([clean_z(m["variants"]["band"]["counts"]["clean"]) for m in step8.values()], axis=0)
    parts.mkdir(parents=True, exist_ok=True)
    ms: dict[str, Any] = {}
    for i, m in enumerate(MAIN + WIDE):
        part = parts / f"{m}.json"
        if not part.exists():
            t0 = time.time()
            info = contract(m, root, base, workers, hours, template, (seed, i))
            tmp = part.with_suffix(".tmp")
            tmp.write_text(json.dumps(info))
            tmp.replace(part)
            print(f"{m}: done in {time.time() - t0:.0f} s", flush=True)
        ms[m] = json.loads(part.read_text())
    return {"markets": ms, "hours": {"fit": len(hours[0]), "test": len(hours[1])}, "score": score(ms)}


def report(res: dict[str, Any]) -> str:
    lines = []
    for m, r in res["markets"].items():
        head = f"{m} ({'main' if m in MAIN else 'wide'}): fit hours {r['fit_hours']} {r['fit_skipped']}"
        if "hours" in r:
            head += f", test hours {r['hours']} {r['skipped']}, ticks {r['ticks']}"
        lines.append(head)
        if not r["enters"]:
            lines.append("  does not enter: too few good hours")
            continue
        g, t = r["grid"], sum(r["slots"].values())
        lines.append(
            f"  level 5 at {g['level5_ticks']:.1f} ticks, band 1..{g['width']}; spread of one tick "
            f"{r['spread_one_tick']:.3f}; band empty {r['zero_deep']['band']:.3f}; slots: "
            + ", ".join(f"{k} {x / t:.4f}" for k, x in r["slots"].items())
        )
        a, q = r["variants"]["band"], r["variants"]["rank"]["quiet_cyclic"]
        c, w = a["clean_cyclic"], a["ratchet_clean"]
        lines.append(
            f"  band: clean moves {a['moves']['clean']:.0f}; all rms {a['all']['rms']:.4f} p "
            f"{a['all']['p']:.4f}; clean cyclic rms {c['rms']:.4f} p {c['p']:.4f}; levels, quiet cyclic rms "
            f"{q['rms']:.4f} p {q['p']:.4f}"
        )
        k = r["verdict"]["kept"]
        lines.append(
            f"  ratchet of clean moves {w['mean'][0]:+.4f} p {w['p']:.4f}; like BTC and ETH "
            f"{r['like_step8']:.2f}; mirror {r['mirror']:.2f}; verdict {r['verdict']['verdict']} (kept "
            f"{'none' if k is None else format(k, '.2f')}); repeats: {'yes' if repeats(r) else 'no'}"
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
