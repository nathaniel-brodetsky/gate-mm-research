"""Step 11 of docs/vortex-plan.md: the flow at unchanged best prices on a second venue.

Bybit's daily book files of linear contracts, 2023-01-20 to 2023-08-31, against the Gate books of the same
contracts and the same days. The states are those of steps 8 to 10: the imbalance at the best price and that
of the band 1 to W ticks behind it, five bins each. The edges and W are fitted on five other days for Bybit;
for Gate they are those of steps 8 and 9.

A Bybit message holds the changes of about 100 ms without their order, so a price that left and came back
inside a message is not seen. On both venues the statistic is therefore taken on all quiet moves (both best
prices the same before and after), hidden ones included. The unit of every test is the day.

Usage:
    python -m mmlab.mftda.vortex_venue --root data/raw/gate_vortex --workers 8 \\
        --parts data/raw/gate_vortex_parts11 --out results/mftda/vortex_venue.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from array import array
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmlab.data_ingestion import bybit_book_file as bb
from mmlab.data_ingestion.gate_archive import BASE_URL
from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_depth as vd
from mmlab.mftda import vortex_fixed as vf
from mmlab.mftda import vortex_shock as sh
from mmlab.mftda import vortex_turn as vt
from mmlab.mftda import vortex_wide as vw

I64 = NDArray[np.int64]
F = NDArray[np.float64]

FIRST, LAST = date(2023, 1, 20), date(2023, 8, 31)
TEST_STEP, FIT_STEP, FIT_OFFSET = 9, 45, 4
GATE_HOURS = range(1, 24, 3)
WIDTHS = vf.WIDTHS
HEAD = 600  # messages left out at the start of a day
SAMPLE = 500  # messages between two readings of the distance of level 5
BAND = vf.VARIANTS.index("band")
FLIPS = 9_999
ENTER = 0.7
COVER_MS = 23 * 3600 * 1000  # a day has to reach this far

# the readings fixed before the run (docs/vortex-plan.md, step 11)
ALPHA = 0.01
# the sign of the turn on Gate from 2023-02 to 2023-08 in step 10, where |t| was above 3
SIGNS = {
    "BTC_USDT": 1,
    "ETH_USDT": -1,
    "SOL_USDT": -1,
    "DOT_USDT": -1,
    "NEAR_USDT": -1,
    "XRP_USDT": 1,
    "FIL_USDT": 1,
}
ALL_MIN = 9  # Q1, of eleven
LIKE, LIKE_MIN = 0.5, 6  # Q2
SIGN_MIN = 5  # Q3, Q4, of seven


def days(step: int, offset: int = 0) -> list[str]:
    n = (LAST - FIRST).days + 1
    return [(FIRST + timedelta(days=i)).isoformat() for i in range(offset, n, step)]


# ---------------------------------------------------------------- one Bybit day


def fifth(side: list[float], best: int, down: bool) -> int:
    """Distance in ticks from the best level to the fifth one."""
    seen, i, step = 1, best, -1 if down else 1
    while seen < vd.DEEP_LEVELS:
        i += step
        if not 0 < i < len(side):
            break
        seen += side[i] > 0
    return abs(i - best)


def net_changes(old: dict[int, float], side: list[float], first: int, last: int) -> tuple[float, float]:
    """Volume added to and taken from the levels first to last, net within each level. old: sizes before."""
    d = [side[i] - q for i, q in old.items() if first <= i <= last]
    return sum(v for v in d if v > 0), -sum(v for v in d if v < 0)


def read_day(path: Path, width: int | None = None) -> dict[str, Any]:
    """The best prices, the best sizes and the sizes of the bands after every message of a day, and whether
    the day is whole: no break in `u`, every later snapshot equal to the replayed book, 23 hours covered.
    With a width also the volume added to and taken from the band of that width since the last row (bid added,
    bid taken, ask added, ask taken); it is meant for rows with the best prices of the row before."""
    book: bb.TickBook | None = None
    out: dict[str, Any] = {"whole": False, "why": "", "tick": ""}
    price, size, stamp = array("q"), array("d"), array("q")
    level5: list[float] = []
    change = array("d")
    was_b: dict[int, float] = {}
    was_a: dict[int, float] = {}
    prev = first = last = 0
    for m in bb.messages(path):
        x = m["data"]
        if m["type"] == "snapshot":
            if book is None:
                book = bb.book_of(x)
                out["tick"] = str(book.tick)
                first = m["ts"]
                book.apply(x)
            elif x["u"] != prev:
                return out | {"why": "the stream starts again"}
            elif not book.equals(x):
                return out | {"why": "the book differs from a snapshot"}
        elif book is None:
            return out | {"why": "no snapshot at the start"}
        else:
            if x["u"] != prev + 1:
                return out | {"why": "break in u"}
            if width is not None:
                for p_, _ in x["b"]:
                    i = book.index(p_)
                    was_b.setdefault(i, book.b[i])
                for p_, _ in x["a"]:
                    i = round(float(p_) / float(book.tick))
                    if 0 < i < book.top:
                        was_a.setdefault(i, book.a[i])
            book.apply(x)
        prev, last = x["u"], m["ts"]
        i, j = book.bid, book.ask
        if i <= 0 or j <= 0 or i >= j:
            continue
        b, a = book.b, book.a
        row = [b[i], a[j]]
        row += [sum(b[max(i - w, 0) : i]) for w in WIDTHS]
        row += [sum(a[j + 1 : j + 1 + w]) for w in WIDTHS]
        price.extend((i, j))
        size.extend(row)
        stamp.append(m["ts"])
        if width is not None:
            change.extend(net_changes(was_b, b, i - width, i - 1))
            change.extend(net_changes(was_a, a, j + 1, j + width))
            was_b.clear()
            was_a.clear()
        if len(stamp) % SAMPLE == 0:
            level5.append((fifth(b, i, True) + fifth(a, j, False)) / 2.0)
    if last - first < COVER_MS:
        return out | {"why": "day not complete"}
    w = len(WIDTHS)
    p = np.frombuffer(price, dtype=np.int64).reshape(-1, 2)
    s = np.frombuffer(size, dtype=np.float64).reshape(-1, 2 + 2 * w)
    if width is not None:
        out["change"] = np.frombuffer(change, dtype=np.float64).reshape(-1, 4)[HEAD:]
    return out | {
        "whole": True,
        "price": p[HEAD:],
        "qb": s[HEAD:, 0],
        "qa": s[HEAD:, 1],
        "bands_b": s[HEAD:, 2 : 2 + w],
        "bands_a": s[HEAD:, 2 + w :],
        "ts": np.array(stamp, dtype=np.int64)[HEAD:],
        "level5": float(np.median(level5)),
    }


LAGS = np.array([0, 1, 2, 5, 10, 20, 50, 100, 200, 500])  # of 100 ms (step 16)


def imbalance(b: F, a: F) -> F:
    tot = b + a
    return np.where(tot > 0, (b - a) / np.where(tot > 0, tot, 1.0), 0.0)


def quiet_moves(s: I64, price: I64) -> I64:
    """Counts of the moves between two messages with the same best prices."""
    same = (price[1:] == price[:-1]).all(axis=1) & (s[1:] != s[:-1])
    key = s[:-1][same] * vf.NSTATE + s[1:][same]
    return np.bincount(key, minlength=vf.NSTATE**2).reshape(vf.NSTATE, vf.NSTATE).astype(np.int64)


def lag_sums(ts: I64, price: I64, x: F, y: F) -> dict[str, list[float]]:
    """Sums of products at every lag on a grid of 100 ms, over pairs with no change of price between."""
    t = np.arange(ts[0], ts[-1], 100)
    i = np.searchsorted(ts, t, side="right") - 1
    piece = np.r_[0, np.cumsum((np.diff(price, axis=0) != 0).any(axis=1))][i]
    u, v = x[i], y[i]
    out: dict[str, list[float]] = {k: [] for k in ("n", "xx", "yy", "xy", "x0", "x1", "y0", "y1")}
    for k in LAGS:
        h = max(len(t) - k, 0)
        m = piece[:h] == piece[k:]
        a, b, c, d = u[:h][m], u[k:][m], v[:h][m], v[k:][m]
        row = (m.sum(), a @ b, c @ d, (a @ d + b @ c) / 2, a @ a, b @ b, c @ c, d @ d)
        for name, value in zip(out, row, strict=True):
            out[name].append(float(value))
    return out


def refresh(ts: I64, price: I64, size: F) -> list[float]:
    """Volume added and taken away while both best prices stand, and volume times the seconds it stood."""
    still = (np.diff(price, axis=0) == 0).all(axis=1)
    flow = np.abs(np.diff(size, axis=0)).sum(axis=1)[still].sum()
    stood = (size[:-1].sum(axis=1) * np.diff(ts) / 1000.0)[still].sum()
    return [float(flow), float(stood)]


POWERS = 5  # 1, x, x^3, y, y^3
AGES = np.array([0.0, 1.0, 10.0, 60.0])  # seconds since the last change of a best price (step 17)


def order_sums(price: I64, best: F, band: F, change: F) -> dict[str, list[list[float]]]:
    """Sums of products for the regression of the changes of the two imbalances on the book before them, over
    messages that leave both best prices. The change of (b - a) / (b + a) is 2 (a0 db - b0 da) / (s0 s1)
    exactly, so it splits into a part by added and a part by removed volume: of x, then of y."""
    still = (price[1:] == price[:-1]).all(axis=1)
    still &= (band[1:].sum(axis=1) > 0) & (band[:-1].sum(axis=1) > 0)
    parts = []
    db, da = np.diff(best, axis=0)[still].T
    ch = change[1:][still]
    up_down = [
        (best, (np.maximum(db, 0), np.maximum(-db, 0), np.maximum(da, 0), np.maximum(-da, 0))),
        (band, ch.T),
    ]
    for q, (b_up, b_down, a_up, a_down) in up_down:
        b0, a0 = q[:-1][still].T
        w = 2.0 / ((b0 + a0) * q[1:][still].sum(axis=1))
        parts += [w * (a0 * b_up - b0 * a_up), w * (b0 * a_down - a0 * b_down)]
    x = imbalance(best[:-1, 0], best[:-1, 1])[still]
    y = imbalance(band[:-1, 0], band[:-1, 1])[still]
    u = np.column_stack([np.ones(len(x)), x, x**3, y, y**3])
    return {"gram": (u.T @ u).tolist(), "cross": (u.T @ np.column_stack(parts)).tolist()}


def age_sums(ts: I64, price: I64, x: F, y: F) -> list[list[float]]:
    """Time and its sums of x, y, xx, yy, xy by the time since the last change of a best price."""
    moved = np.r_[False, (np.diff(price, axis=0) != 0).any(axis=1)]
    last = np.maximum.accumulate(np.where(moved, np.arange(len(ts)), -1))[:-1]
    w = np.diff(ts) / 1000.0
    k = np.searchsorted(AGES, (ts[:-1] - ts[np.maximum(last, 0)]) / 1000.0, side="right") - 1
    a, b = x[:-1], y[:-1]
    cols = [w, w * a, w * b, w * a * a, w * b * b, w * a * b]
    return [[float(c[(last >= 0) & (k == i)].sum()) for c in cols] for i in range(len(AGES))]


def _day(task: tuple[str, str, str, str, dict[str, Any] | None]) -> dict[str, Any]:
    """Without a grid: the imbalances of a fit day (every tenth message). With one: the counts of a day."""
    symbol, day, root_s, base, grid = task
    out: dict[str, Any] = {"day": day, "ok": False}
    root = Path(root_s) / f"bybit-{symbol}-{day}"
    try:
        path = root / "day.zip"
        if not bb.download(bb.day_url(symbol, day, base), path):
            return out | {"error": "missing"}
        out["bytes"] = path.stat().st_size
        r = read_day(path, grid["width"] if grid is not None and "orders" in grid else None)
        if not r["whole"]:
            return out | {"error": r["why"]}
        best = imbalance(r["qb"], r["qa"])
        out["tick"], out["level5"] = r["tick"], r["level5"]
        out["tick_bp"] = 1e4 / float(np.median(r["price"].mean(axis=1)))  # the tick relative to the mid price
        held = np.diff(r["ts"]).astype(np.float64)
        tight = (r["price"][:-1, 1] - r["price"][:-1, 0]) == 1
        out["spread"] = float((held * tight).sum() / held.sum())
        if grid is None:
            out["best"] = best[::10].astype(np.float32)
            out["band"] = {
                w: imbalance(r["bands_b"][::10, i], r["bands_a"][::10, i]).astype(np.float32)
                for i, w in enumerate(WIDTHS)
            }
        else:
            i = WIDTHS.index(grid["width"])
            deep = imbalance(r["bands_b"][:, i], r["bands_a"][:, i])
            s = vf.states(best, deep, np.array(grid["best"]), np.array(grid["band"]))
            out["counts"] = quiet_moves(s, r["price"])
            out["zero"] = float((deep == 0).mean())
            if "far" in grid:  # the same day with a second, wider band (step 14)
                i = WIDTHS.index(grid["far"]["width"])
                deep = imbalance(r["bands_b"][:, i], r["bands_a"][:, i])
                s = vf.states(best, deep, np.array(grid["best"]), np.array(grid["far"]["band"]))
                out["counts_far"] = quiet_moves(s, r["price"])
            if "bands" in grid:  # the same day with a band of every width (step 15)
                out["counts_by_width"] = {}
                for i, w in enumerate(WIDTHS):
                    deep = imbalance(r["bands_b"][:, i], r["bands_a"][:, i])
                    s = vf.states(best, deep, np.array(grid["best"]), np.array(grid["bands"][str(w)]))
                    out["counts_by_width"][w] = quiet_moves(s, r["price"])
            if "speed" in grid:  # how fast each side is renewed, blind to the direction of time (step 16)
                i = WIDTHS.index(grid["width"])
                x = (s // vd.SHAPE[1] - 2).astype(np.float64)
                y = (s % vd.SHAPE[1] - 2).astype(np.float64)
                out["lags"] = lag_sums(r["ts"], r["price"], x, y)
                band = np.column_stack([r["bands_b"][:, i], r["bands_a"][:, i]])
                best_size = np.column_stack([r["qb"], r["qa"]])
                out["turnover"] = {
                    "best": refresh(r["ts"], r["price"], best_size),
                    "band": refresh(r["ts"], r["price"], band),
                }
            if (
                "orders" in grid
            ):  # which orders turn each side, and the link by the age of the price (step 17)
                i = WIDTHS.index(grid["width"])
                band = np.column_stack([r["bands_b"][:, i], r["bands_a"][:, i]])
                out["orders"] = order_sums(r["price"], np.column_stack([r["qb"], r["qa"]]), band, r["change"])
                x = (s // vd.SHAPE[1] - 2).astype(np.float64)
                y = (s % vd.SHAPE[1] - 2).astype(np.float64)
                out["ages"] = age_sums(r["ts"], r["price"], x, y)
        out["ok"] = True
    except Exception as e:  # one unreadable day is recorded and skipped
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return out


# ---------------------------------------------------------------- the days together


def make_grid(fit: Sequence[dict[str, Any]]) -> dict[str, Any]:
    reach = float(np.median([r["level5"] for r in fit]))
    width = next((w for w in WIDTHS if w >= reach), WIDTHS[-1])
    return {
        "level5_ticks": reach,
        "width": width,
        "best": [float(e) for e in vc.edges_of(np.concatenate([r["best"] for r in fit]).astype(np.float64))],
        "band": [
            float(e) for e in vc.edges_of(np.concatenate([r["band"][width] for r in fit]).astype(np.float64))
        ],
    }


def measure(by_day: dict[str, I64], spread: float, seed: Sequence[int]) -> dict[str, Any]:
    c = np.array([by_day[d] for d in sorted(by_day)])
    flips = sh.sign_flips(len(c), FLIPS, np.random.default_rng(list(seed)))
    area, moves = vt.hourly_area(c)
    return {
        "days": len(c),
        "turn": vt.turn_test(c, flips),
        "cyclic": vf.cyclic(c, flips),
        "spread_one_tick": spread,
        "mirror": vw.mirror(vw.clean_z(c.sum(axis=0))),
        "by_day": {d: float(1000.0 * a / m) for d, a, m in zip(sorted(by_day), area, moves, strict=True)},
        "counts": c.sum(axis=0).tolist(),
    }


def bybit(
    market: str,
    root: Path,
    base: str,
    workers: int,
    seed: Sequence[int],
    test: Sequence[str] | None = None,
) -> dict[str, Any]:
    symbol = market.replace("_", "")
    fit = vc._map(_day, [(symbol, d, str(root), base, None) for d in days(FIT_STEP, FIT_OFFSET)], workers)
    good = [r for r in fit if r["ok"]]
    info: dict[str, Any] = {"fit_days": len(good), "fit_skipped": vw._errors(fit), "enters": False}
    if len(good) < 3:
        return info
    grid = make_grid(good)
    res = vc._map(
        _day,
        [(symbol, d, str(root), base, grid) for d in (days(TEST_STEP) if test is None else test)],
        workers,
    )
    ok = [r for r in res if r["ok"]]
    info.update(
        grid=grid,
        skipped=vw._errors(res),
        ticks=dict(Counter(r["tick"] for r in [*good, *ok])),
        bytes=int(sum(r.get("bytes", 0) for r in [*fit, *res])),
    )
    if len(ok) < ENTER * len(res):
        return info
    info["enters"] = True
    info["zero_band"] = float(np.mean([r["zero"] for r in ok]))
    return info | measure(
        {r["day"]: r["counts"] for r in ok}, float(np.mean([r["spread"] for r in ok])), seed
    )


def gate(
    market: str, root: Path, base: str, workers: int, grid: dict[str, Any], seed: Sequence[int]
) -> dict[str, Any]:
    """The same days on Gate, eight hours of each."""
    hours = [f"{d}T{h:02d}" for d in days(TEST_STEP) for h in GATE_HOURS]
    end = vc.DEV_END - timedelta(hours=2)
    hours = [h for h in hours if datetime.strptime(h, "%Y-%m-%dT%H").replace(tzinfo=UTC) <= end]
    res = vc._map(vw._hour, [(market, h, str(root), base, grid) for h in hours], workers)
    ok = [r for r in res if r["ok"]]
    info: dict[str, Any] = {"hours": len(ok), "skipped": vw._errors(res), "enters": False}
    if len(ok) < ENTER * len(res):
        return info
    by_day: dict[str, I64] = defaultdict(lambda: np.zeros((vf.NSTATE, vf.NSTATE), dtype=np.int64))
    for r in ok:
        by_day[r["hour"][:10]] += r["split"][BAND, 1:].sum(axis=0)
    info["enters"] = True
    return info | measure(by_day, float(np.mean([r["spread"] for r in ok])), seed)


def like(m: dict[str, Any]) -> float | None:
    """Correlation of the cyclic quiet flow of a contract on the two venues."""
    if not (m["bybit"]["enters"] and m["gate"]["enters"]):
        return None
    return float(np.corrcoef(vw.clean_z(m["bybit"]["counts"]), vw.clean_z(m["gate"]["counts"]))[0, 1])


def signs(ms: dict[str, Any], venue: str) -> tuple[int, int]:
    """Of the contracts with a sign: how many have it, and how many the opposite one (p at most 0.01)."""
    same = opposite = 0
    for m, s in SIGNS.items():
        r = ms[m][venue]
        if r["enters"] and r["turn"]["p"] <= ALPHA:
            same += r["turn"]["area"] * s > 0
            opposite += r["turn"]["area"] * s < 0
    return int(same), int(opposite)


def score(ms: dict[str, Any]) -> dict[str, Any]:
    entered = sum(m["bybit"]["enters"] for m in ms.values())
    broken = sum(m["bybit"]["enters"] and m["bybit"]["cyclic"]["p"] <= ALPHA for m in ms.values())
    same, opposite = signs(ms, "bybit")
    gate_same, _ = signs(ms, "gate")
    alike = sum(m["like"] is not None and m["like"] > LIKE for m in ms.values())
    if entered < ALL_MIN:
        turn = "not tested"
    elif gate_same < SIGN_MIN:
        turn = "no reference: Gate itself does not repeat its signs on these days"
    elif same >= SIGN_MIN and opposite <= 1:
        turn = "carries over"
    elif opposite >= SIGN_MIN:
        turn = "is reversed"
    else:
        turn = "does not carry over"
    return {
        "Q1": broken >= ALL_MIN,
        "Q2": alike >= LIKE_MIN,
        "Q3": same >= SIGN_MIN and opposite <= 1,
        "Q4": gate_same >= SIGN_MIN,
        "irreversible": broken,
        "alike": alike,
        "same_sign": same,
        "opposite_sign": opposite,
        "gate_same_sign": gate_same,
        "turn": turn,
    }


def run(
    root: Path,
    parts: Path,
    base: str = bb.BASE_URL,
    gate_base: str = BASE_URL,
    workers: int = 1,
    seed: int = 20270106,
) -> dict[str, Any]:
    if set(days(TEST_STEP)) & set(days(FIT_STEP, FIT_OFFSET)):
        raise ValueError("fit and test days overlap")
    both = [json.loads(p.read_text())["markets"] for p in (vw.STEP8, vt.STEP9)]
    grids = {m: r["grid"] for d in both for m, r in d.items()}
    parts.mkdir(parents=True, exist_ok=True)
    ms: dict[str, Any] = {}
    for i, m in enumerate(vt.MARKETS):
        ms[m] = {}
        for k, venue in enumerate(("bybit", "gate")):
            part = parts / f"{venue}-{m}.json"
            if not part.exists():
                t0 = time.time()
                info = (
                    bybit(m, root, base, workers, (seed, i, k))
                    if venue == "bybit"
                    else gate(m, root, gate_base, workers, grids[m], (seed, i, k))
                )
                tmp = part.with_suffix(".tmp")
                tmp.write_text(json.dumps(info))
                tmp.replace(part)
                print(f"{venue} {m}: done in {time.time() - t0:.0f} s", flush=True)
            ms[m][venue] = json.loads(part.read_text())
        ms[m]["like"] = like(ms[m])
    return {"markets": ms, "days": days(TEST_STEP), "score": score(ms)}


def report(res: dict[str, Any]) -> str:
    lines = []
    for m, r in res["markets"].items():
        for venue in ("bybit", "gate"):
            v = r[venue]
            if not v["enters"]:
                lines.append(
                    f"{m} {venue}: does not enter; skipped {v.get('skipped')} {v.get('fit_skipped', '')}"
                )
                continue
            t, c = v["turn"], v["cyclic"]
            lines.append(
                f"{m} {venue}: days {v['days']}, skipped {v['skipped']}; quiet moves {t['moves']:.0f}; "
                f"spread of one tick {v['spread_one_tick']:.3f}"
            )
            if venue == "bybit":
                g = v["grid"]
                lines.append(
                    f"  tick {v['ticks']}, level 5 at {g['level5_ticks']:.1f}, band 1..{g['width']}, empty "
                    f"{v['zero_band']:.3f}, fit days {v['fit_days']}, {v['bytes'] / 1e6:.0f} MB"
                )
            lines.append(
                f"  cyclic rms {c['rms']:.4f} p {c['p']:.4f}; area per 1000 {t['area']:+.1f} "
                f"(se {t['se']:.1f}) p {t['p']:.4f}; mirror {v['mirror']:.2f}"
            )
        if r["like"] is not None:
            lines.append(f"  flow alike on the two venues: {r['like']:.2f}")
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
