"""Step 10 of docs/vortex-plan.md: does the flow at fixed prices turn, and which way?

After step 9 the cyclic flow of the clean moves had a signed area of one sign in seven contracts and of the
other in XRP_USDT. This step measures that area on hours that no step has read, for the nine contracts of
step 9 and for BTC_USDT and ETH_USDT. States, bands and bin edges are those of steps 8 and 9; nothing is
fitted.

- The area is that of the cyclic part (step 7) of the net flow of the clean moves on the fixed band, in units
  of one bin, per 1,000 clean moves. The coordinates are (best, band). A negative area means that the band
  moves first and the best price follows. It changes sign when time runs backwards, so its null law comes from
  sign flips of whole hours.
- The share of the slots with a spread of one tick is set against the area across the contracts (a
  description: new hours are not new contracts), and across the hours of each contract, where the null law
  comes from shifting one series against the other in time.

Usage:
    python -m mmlab.mftda.vortex_turn --root data/raw/gate_vortex --workers 8 \\
        --parts data/raw/gate_vortex_parts10 --out results/mftda/vortex_turn.json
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
from mmlab.mftda import vortex_fixed as vf
from mmlab.mftda import vortex_price as vp
from mmlab.mftda import vortex_shock as sh
from mmlab.mftda import vortex_wide as vw

I64 = NDArray[np.int64]
F = NDArray[np.float64]

BIG = ("BTC_USDT", "ETH_USDT")
SEVEN = ("SOL_USDT", "DOGE_USDT", "BNB_USDT", "AVAX_USDT", "DOT_USDT", "MATIC_USDT", "NEAR_USDT")
OPPOSITE = "XRP_USDT"
FLAT = ("BTC_USDT", "ETH_USDT", "FIL_USDT")
MARKETS = (*BIG, *vw.MAIN, *vw.WIDE)
STEP9 = Path("results/mftda/vortex_wide.json")
OFFSET = 40  # of every 71st hour; step 9 read the offset 10 and, for its fit hours, 45 of 284
READ_BIG = (0, 7, 15, 22, 30, 37, 45, 52)  # of every 60th good hour of BTC and ETH, steps 3 to 8
BAND, CLEAN = vf.VARIANTS.index("band"), vf.KINDS.index("clean")
FLIPS = 9_999
MIN_MOVES = 200  # clean moves an hour needs for the comparison across hours

# the readings fixed before the run (docs/vortex-plan.md, step 10)
ALPHA = 0.01
FLAT_MAX = 30.0  # O3
RHO_MIN = 0.5  # O5
ALPHA_HOURS = 0.05  # O6


def turn_hours(market: str, hours_csv: Path = vc.HOURS_CSV) -> list[str]:
    """The hours of this step. For BTC and ETH those that steps 3 to 8 have read are taken out."""
    hs = vw.grid_hours(vw.STEP, OFFSET)
    if market not in BIG:
        return hs
    good = vc.good_hours(hours_csv, market)
    read = {h for o in READ_BIG for h in vc.pick(good, o, vc.EVERY)}
    return [h for h in hs if h not in read]


def hourly_area(c: I64) -> tuple[F, F]:
    """c: hours x from x to. The area of the cyclic part of the net flow of every hour (the cyclic part is
    taken in the metric of all hours together), and the number of moves of the hour."""
    n = (c + c.transpose(0, 2, 1)).sum(axis=0)[vp.IU].astype(np.float64)
    flow = vp.upper(c) @ vp.cyclic_projector(n).T
    area: F = flow @ vp.CROSS[vp.IU]
    return area, c.sum(axis=(1, 2)).astype(np.float64)


def turn_test(c: I64, flips: F) -> dict[str, float]:
    a, m = hourly_area(c)
    total, moves = float(a.sum()), float(m.sum())
    null = np.abs(flips @ a)
    rate = total / moves
    n = len(a)
    se = float(np.sqrt(((a - rate * m) ** 2).sum() * n / (n - 1)) / moves)
    return {
        "area": 1000.0 * rate,
        "se": 1000.0 * se,
        "p": float((1 + (null >= abs(total) * (1 - 1e-12)).sum()) / (1 + len(null))),
        "moves": moves,
        "hours": n,
    }


def ranks(x: F) -> F:
    """Centred ranks (ties share their mean rank) scaled to length one; missing values become 0."""
    out = np.zeros(len(x))
    ok = np.isfinite(x)
    v = x[ok]
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    r = r - r.mean() if len(r) else r
    norm = float(np.sqrt((r**2).sum()))
    out[ok] = r / norm if norm > 0 else 0.0
    return out


def hours_test(area: F, spread: F) -> dict[str, Any]:
    """contracts x hours, in time order, NaN where missing. The mean over the contracts of the rank
    correlation of the two, and its place among all circular shifts of the hours (one-sided, positive)."""
    ra = np.array([ranks(x) for x in area])
    rs = np.array([ranks(x) for x in spread])
    n = ra.shape[1]
    stat = np.array([(ra * np.roll(rs, k, axis=1)).sum(axis=1).mean() for k in range(n)])
    return {
        "rho": float(stat[0]),
        "p": float((stat >= stat[0] - 1e-12).mean()),
        "by_contract": (ra * rs).sum(axis=1).tolist(),
        "shifts": n,
    }


def contract(
    market: str,
    root: Path,
    base: str,
    workers: int,
    hours: Sequence[str],
    grid: dict[str, Any],
    seed: Sequence[int],
) -> dict[str, Any]:
    res = vc._map(vw._hour, [(market, h, str(root), base, grid) for h in hours], workers)
    ok = [r for r in res if r["ok"]]
    info: dict[str, Any] = {
        "hours": len(ok),
        "skipped": vw._errors(res),
        "ticks": dict(Counter(r["tick"] for r in ok)),
        "enters": len(ok) >= vw.ENTER * len(res),
    }
    if not info["enters"]:
        return info
    split = np.array([r["split"] for r in ok])
    c = split[:, BAND, CLEAN]
    flips = sh.sign_flips(len(ok), FLIPS, np.random.default_rng(list(seed)))
    area, moves = hourly_area(c)
    info["turn"] = turn_test(c, flips)
    info["clean_cyclic"] = vf.cyclic(c, flips)
    info["ratchet_clean"] = sh.mean_test(vp.ratchet(c)[:, None], flips)
    info["mirror"] = vw.mirror(vw.clean_z(c.sum(axis=0)))
    info["spread_one_tick"] = float(np.mean([r["spread"] for r in ok]))
    info["by_hour"] = {
        r["hour"]: [float(1000.0 * a / m) if m >= MIN_MOVES else None, float(r["spread"])]
        for r, a, m in zip(ok, area, moves, strict=True)
    }
    info["clean_counts"] = c.sum(axis=0).tolist()
    return info


def across(ms: dict[str, Any]) -> dict[str, Any]:
    """The two readings of the spread."""
    use = [m for m in MARKETS if ms[m]["enters"]]
    if len(use) < 5:
        return {"contracts": len(use), "rho_contracts": None, "hours": None}
    a = np.array([ms[m]["turn"]["area"] for m in use])
    s = np.array([ms[m]["spread_one_tick"] for m in use])
    hs = sorted({h for m in use for h in ms[m]["by_hour"]})
    x = np.full((2, len(use), len(hs)), np.nan)
    for i, m in enumerate(use):
        for j, h in enumerate(hs):
            v = ms[m]["by_hour"].get(h)
            if v is not None and v[0] is not None:
                x[:, i, j] = v
    return {
        "contracts": len(use),
        "rho_contracts": float(ranks(a) @ ranks(s)),
        "hours": hours_test(x[0], x[1]) | {"names": use},
    }


def score(ms: dict[str, Any], ac: dict[str, Any]) -> dict[str, Any]:
    def sign(m: str) -> int:
        """-1 or 1 where the area is significant, else 0."""
        r = ms[m]
        if not r["enters"] or r["turn"]["p"] > ALPHA:
            return 0
        return 1 if r["turn"]["area"] > 0 else -1

    def flat(m: str) -> bool:
        r = ms[m]
        return bool(r["enters"] and abs(r["turn"]["area"]) + 1.96 * r["turn"]["se"] < FLAT_MAX)

    neg, up = sum(sign(m) == -1 for m in SEVEN), sign(OPPOSITE) == 1
    if neg >= 6 and up:
        outcome = "the turn is confirmed"
    elif neg >= 4:
        outcome = "confirmed in part"
    else:
        outcome = "not confirmed"
    return {
        "O1": neg == len(SEVEN),
        "O2": up,
        "O3": all(flat(m) for m in FLAT),
        "O4": sign("ETH_USDT") == -1,
        "O5": ac["rho_contracts"] is not None and ac["rho_contracts"] > RHO_MIN,
        "O6": ac["hours"] is not None and ac["hours"]["p"] <= ALPHA_HOURS,
        "negative_of_seven": neg,
        "outcome": outcome,
    }


def run(
    root: Path,
    parts: Path,
    base: str = BASE_URL,
    workers: int = 1,
    hours: Sequence[str] | None = None,
    grids: dict[str, Any] | None = None,
    seed: int = 20270105,
) -> dict[str, Any]:
    if grids is None:
        both = [json.loads(p.read_text())["markets"] for p in (vw.STEP8, STEP9)]
        grids = {m: r["grid"] for d in both for m, r in d.items()}
    parts.mkdir(parents=True, exist_ok=True)
    ms: dict[str, Any] = {}
    for i, m in enumerate(MARKETS):
        part = parts / f"{m}.json"
        if not part.exists():
            t0 = time.time()
            hs = turn_hours(m) if hours is None else hours
            tmp = part.with_suffix(".tmp")
            tmp.write_text(json.dumps(contract(m, root, base, workers, hs, grids[m], (seed, i))))
            tmp.replace(part)
            print(f"{m}: done in {time.time() - t0:.0f} s", flush=True)
        ms[m] = json.loads(part.read_text())
    ac = across(ms)
    return {"markets": ms, "across": ac, "score": score(ms, ac)}


def report(res: dict[str, Any]) -> str:
    lines = []
    for m, r in res["markets"].items():
        if not r["enters"]:
            lines.append(f"{m}: hours {r['hours']}, skipped {r['skipped']}: does not enter")
            continue
        t, w = r["turn"], r["ratchet_clean"]
        lines.append(
            f"{m}: hours {r['hours']}, skipped {r['skipped']}, ticks {r['ticks']}; spread of one tick "
            f"{r['spread_one_tick']:.3f}"
        )
        lines.append(
            f"  area per 1000 clean moves {t['area']:+.1f} (se {t['se']:.1f}) p {t['p']:.4f}; clean cyclic "
            f"rms {r['clean_cyclic']['rms']:.4f} p {r['clean_cyclic']['p']:.4f}; ratchet "
            f"{w['mean'][0]:+.4f} p {w['p']:.4f}; mirror {r['mirror']:.2f}"
        )
    a = res["across"]
    if a["hours"] is not None:
        h = a["hours"]
        lines.append(
            f"area and share of one-tick spread, {a['contracts']} contracts: rank corr "
            f"{a['rho_contracts']:+.2f}"
        )
        lines.append(
            f"the same over the hours of each contract: mean rank corr {h['rho']:+.3f}, p {h['p']:.4f}; "
            + ", ".join(
                f"{m.split('_')[0]} {x:+.2f}" for m, x in zip(h["names"], h["by_contract"], strict=True)
            )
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
