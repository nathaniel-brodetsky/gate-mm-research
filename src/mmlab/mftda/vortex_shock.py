"""Step 6 of docs/vortex-plan.md: the net flow over all hours, and the path of the book after a trade.

Branch A (`net flow`). The moves between the 25 states of step 4 are counted per hour. J_h is the matrix of
net flows of hour h, N the pooled counts, and Q = sum over pairs of (sum_h J_h)^2 / (N_uv + N_vu). If the
book is reversible in time, J_h and -J_h have the same law, whatever the memory of the chain and however
the hours differ, so the null law of Q is obtained by flipping the sign of whole hours at random.

Branch B (`shock`). A shock is a 100 ms slot whose traded size is above the median of the traded slots of
its hour. C(tau) is the area swept around the centre of the grid in the tau moves after it. C is not zero in
a reversible book: a chain that starts away from its centre sweeps area on its way back. So a shock is
compared with slots of the same hour without a trade and with the same pair (state before, state after); D
is the difference. D says whether a trade changes the path beyond the state it leaves behind; it is not a
circulation of the book.

`calibrate` works on synthetic hours built from the symmetrised counts of the fit hours (step 5). `run`
reads the census hours of the development months and their trades.

Usage:
    python -m mmlab.mftda.vortex_shock calibrate --workers 8 --out results/mftda/vortex_shock_calib.json
    python -m mmlab.mftda.vortex_shock run --root data/raw/gate_vortex --workers 8 \\
        --out results/mftda/vortex_shock_rerun.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmlab.data_ingestion.gate_archive import BASE_URL, archive_ref
from mmlab.data_ingestion.gate_download import fetch
from mmlab.data_ingestion.gate_trades_file import parse_trade_line
from mmlab.mftda import vortex_calib5 as v5
from mmlab.mftda import vortex_census as vc
from mmlab.mftda import vortex_depth as vd
from mmlab.mftda import vortex_shape as vs
from mmlab.orderbook import gate_survey as gs

I64 = NDArray[np.int64]
F = NDArray[np.float64]

NSTATE = vd.NSTATE
SIDE = vd.SHAPE[0]
IU = np.triu_indices(NSTATE, 1)
TAUS = (10, 25, 50)
FLIPS = 9_999
ALPHA = 0.025  # two branches, each needs both markets
MIN_SHOCKS = 30  # an hour with fewer matched shocks is left out of branch B
MIN_CONTROLS = 5  # slots without a trade needed for a pair (before, after)
COUNTS = Path("results/mftda/vortex_counts.json")
EDGES = Path("results/mftda/vortex_depth.json")

# calibration
REPS = 400
CAL_FLIPS = 999
STRENGTHS_A = (0.0, 0.03, 0.05, 0.1, 0.25)
STRENGTHS_B = (0.0, 0.25, 0.5, 1.0)
CORNERS = (4, 20)  # best and deep imbalance at opposite ends
MARK_CORNER, MARK_ELSE = 0.5, 0.05
WAKE = 25  # moves for which a planted shock turns the chain

# the readings fixed before the run (docs/vortex-plan.md, step 6)
RMS_MAX = 0.05  # K2
REPLICATION_MIN = 0.2  # K3
BASELINE_MIN = 0.5  # K6


# ---------------------------------------------------------------- branch A


def sign_flips(hours: int, n: int, rng: np.random.Generator) -> F:
    return rng.choice(np.array([-1.0, 1.0]), size=(n, hours))


def net_flows(counts: Sequence[I64]) -> tuple[F, F]:
    """Net flow of every pair in every hour (hours x pairs) and the pooled count of every pair."""
    c = np.asarray(counts, dtype=np.float64)
    j = c - c.transpose(0, 2, 1)
    return j[:, IU[0], IU[1]], (c + c.transpose(0, 2, 1)).sum(axis=0)[IU]


def flow_test(counts: Sequence[I64], flips: F) -> dict[str, float]:
    j, n = net_flows(counts)
    w = np.divide(1.0, n, out=np.zeros_like(n), where=n > 0)
    q = float((j.sum(axis=0) ** 2 * w).sum())
    null = ((flips @ j) ** 2) @ w
    moves = float(n.sum())
    excess = max(q - float(null.mean()), 0.0)
    return {
        "q": q,
        "null_mean": float(null.mean()),
        "p": float((1 + (null >= q).sum()) / (1 + len(null))),
        "moves": moves,
        # root mean square of (N_uv - N_vu) / (N_uv + N_vu) over moves, above the null
        "rms_asymmetry": float(np.sqrt(excess / moves)),
    }


def flow_z(counts: Sequence[I64]) -> F:
    j, n = net_flows(counts)
    z: F = np.divide(j.sum(axis=0), np.sqrt(n), out=np.zeros_like(n), where=n > 0)
    return z


# ---------------------------------------------------------------- branch B


def cross_area(seq: I64) -> F:
    """Half the cross product of every move about the centre of the grid."""
    c = SIDE // 2
    x, y = seq // SIDE - c, seq % SIDE - c
    a: F = 0.5 * (x[..., :-1] * y[..., 1:] - y[..., :-1] * x[..., 1:]).astype(np.float64)
    return a


def expected_area(p: F, taus: Sequence[int] = TAUS) -> F:
    """Mean area swept by the chain p in tau moves from every state (taus x states)."""
    c = SIDE // 2
    s = np.arange(NSTATE)
    x, y = (s // SIDE - c).astype(float), (s % SIDE - c).astype(float)
    g = 0.5 * (x * (p @ y) - y * (p @ x))
    out, tot, cur = [], np.zeros(NSTATE), g
    for t in range(1, max(taus) + 1):
        tot = tot + cur
        cur = p @ cur
        if t in taus:
            out.append(tot)
    return np.array(out)


def swept(s: I64, taus: Sequence[int] = TAUS) -> tuple[F, NDArray[np.bool_]]:
    """Area swept in the tau moves that follow every step of s (taus x steps), and the steps that have
    max(taus) moves left."""
    keep = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    cum = np.r_[0.0, np.cumsum(cross_area(s[keep]))]
    at = np.cumsum(np.r_[False, s[1:] != s[:-1]])  # index in the jump chain of the state of each step
    ok = at + max(taus) < len(keep)
    last = len(cum) - 1
    return np.array([cum[np.minimum(at + t, last)] - cum[at] for t in taus]), ok


def matched(
    s: I64, shock: NDArray[np.bool_], control: NDArray[np.bool_], base: F, first: int = 1
) -> dict[str, Any] | None:
    """Branch B in one hour. shock and control mark steps of s; base is `expected_area` of the reversible
    chain. Shocks whose pair (state before, state after) has too few controls are left out of all means."""
    area, ok = swept(s)
    ok = ok.copy()
    ok[:first] = False
    key = np.r_[0, s[:-1] * NSTATE + s[1:]]
    ks, kc = np.flatnonzero(shock & ok), np.flatnonzero(control & ok)
    n_ctrl = np.bincount(key[kc], minlength=NSTATE**2)
    used = ks[n_ctrl[key[ks]] >= MIN_CONTROLS]
    if len(used) < MIN_SHOCKS:
        return None
    c, d, b = [], [], []
    for i in range(len(TAUS)):
        mean = np.bincount(key[kc], area[i][kc], NSTATE**2) / np.maximum(n_ctrl, 1)
        c.append(float(area[i][used].mean()))
        d.append(float((area[i][used] - mean[key[used]]).mean()))
        b.append(float(base[i][s[used]].mean()))
    return {
        "c": c,
        "d": d,
        "base": b,
        "all": [float(a[ok].mean()) for a in area],
        "shocks": len(ks),
        "used": len(used),
    }


def mean_test(x: F, flips: F) -> dict[str, Any]:
    """Hours x taus: means over hours, their standard errors, and the p-value of the largest |t| over tau
    with the sign of whole hours flipped at random."""
    n = len(x)

    def tmax(m: F, sq: F) -> F:
        var = np.maximum(sq - m**2, 1e-300) / (n - 1)
        r: F = np.abs(m) / np.sqrt(var)
        return r.max(axis=-1)

    m, sq = x.mean(axis=0), (x**2).mean(axis=0)
    obs = float(tmax(m, sq))
    null = tmax(flips @ x / n, sq)
    return {
        "mean": m.tolist(),
        "se": (x.std(axis=0, ddof=1) / np.sqrt(n)).tolist(),
        "p": float((1 + (null >= obs * (1 - 1e-12)).sum()) / (1 + len(null))),
        "hours": n,
    }


# ---------------------------------------------------------------- calibration


def simulate_marked(
    p: F, q: F, pi: F, n: int, reps: int, rng: np.random.Generator, wake: int = WAKE
) -> tuple[I64, NDArray[np.bool_]]:
    """Paths of n moves and the moves marked as shocks. A move into a corner is marked more often than any
    other; for `wake` moves after a mark the chain is q, otherwise p."""
    cums = np.stack([np.cumsum(p, axis=1), np.cumsum(q, axis=1)])
    out = np.empty((reps, n + 1), dtype=np.int64)
    marks = np.zeros((reps, n + 1), dtype=bool)
    out[:, 0] = v5.draw_starts(pi, reps, rng)
    left = np.zeros(reps, dtype=np.int64)
    prob = np.full(NSTATE, MARK_ELSE)
    prob[list(CORNERS)] = MARK_CORNER
    for t in range(n):
        row = cums[(left > 0).astype(np.int64), out[:, t]]
        nxt = np.minimum((rng.random(reps)[:, None] * row[:, -1:] > row).sum(axis=1), NSTATE - 1)
        out[:, t + 1] = nxt
        m = rng.random(reps) < prob[nxt]
        marks[:, t + 1] = m
        left = np.where(m, wake, np.maximum(left - 1, 0))
    return out, marks


def _cal_hour(task: tuple[Any, str, float, int, int]) -> dict[str, Any]:
    """All repetitions of one synthetic hour: the counts (branch A) or the matched means (branch B)."""
    counts, branch, a, reps, seed = task
    n = np.array(counts, dtype=np.int64)
    rng = np.random.default_rng(seed)
    p, pi = v5.reversible_chain(n)
    try:
        with np.errstate(invalid="ignore"):  # a state the hour never visits has a zero row
            q = np.nan_to_num(v5.plant(p, a))
    except ValueError:  # an hour without a move on an edge of the cycle keeps the null chain
        q = p
    moves = int(n.sum())
    if branch == "A":
        seq = v5.simulate(q, v5.draw_starts(pi, reps, rng), moves, rng)
        return {"counts": v5.window_counts(seq).astype(np.int32)}
    seq, marks = simulate_marked(p, q, pi, moves, reps, rng)
    base = expected_area(p)
    return {"b": [matched(seq[r], marks[r], ~marks[r], base) for r in range(reps)]}


def calibrate(
    counts: dict[str, Any], workers: int = 1, reps: int = REPS, seed: int = 20261231
) -> dict[str, Any]:
    out: dict[str, Any] = {"markets": {}, "reps": reps, "alpha": ALPHA}
    for mi, (m, c) in enumerate(counts.items()):
        hours = [h for h in c["per_hour"] if np.sum(h) >= 200]
        rng = np.random.default_rng([seed, mi])
        info: dict[str, Any] = {"hours": len(hours), "A": {}, "B": {}}
        grid = [("A", a) for a in STRENGTHS_A] + [("B", a) for a in STRENGTHS_B]
        for branch, a in grid:
            seeds = rng.integers(0, 2**62, size=len(hours))
            tasks = [(h, branch, a, reps, int(s)) for h, s in zip(hours, seeds, strict=True)]
            res = vc._map(_cal_hour, tasks, workers)
            if branch == "A":
                t = [
                    flow_test([r["counts"][i] for r in res], sign_flips(len(res), CAL_FLIPS, rng))
                    for i in range(reps)
                ]
                info["A"][str(a)] = {
                    "rejected": float(np.mean([x["p"] <= ALPHA for x in t])),
                    "rms_asymmetry": float(np.mean([x["rms_asymmetry"] for x in t])),
                }
            else:
                row: dict[str, Any] = {}
                for key in ("c", "d"):
                    tests = []
                    for i in range(reps):
                        x = np.array([r["b"][i][key] for r in res if r["b"][i] is not None])
                        tests.append(mean_test(x, sign_flips(len(x), CAL_FLIPS, rng)))
                    row[key] = {
                        "rejected": float(np.mean([x["p"] <= ALPHA for x in tests])),
                        "mean": np.mean([x["mean"] for x in tests], axis=0).tolist(),
                    }
                info["B"][str(a)] = row
        out["markets"][m] = info
    return out


# ---------------------------------------------------------------- the real hours


def slot_volumes(path: Path, starts: Sequence[int]) -> dict[int, tuple[F, F]]:
    """Taker buy and taker sell size per 100 ms slot for the hours that start at `starts` (seconds). The
    whole file is read, because the order of its lines is not fixed (most files before December 2022 run
    from the end of the month to its start); only the lines of the wanted hours are parsed in full."""
    out = {h: (np.zeros(vc.SLOTS), np.zeros(vc.SLOTS)) for h in starts}
    with gzip.open(path, "rt", newline="") as fh:
        for line in fh:
            if not line.strip():
                continue
            sec = int(line.partition(",")[0].partition(".")[0])
            got = out.get(sec - sec % 3600)
            if got is None:
                continue
            t = parse_trade_line(line.rstrip("\r\n").split(","), "futures")
            k = (t.ts_us - (sec - sec % 3600) * 1_000_000) // vc.STEP_US
            got[0 if t.taker == "buy" else 1][k] += float(t.qty)
    return out


def _start(hour_s: str) -> int:
    h = datetime.strptime(hour_s, "%Y-%m-%dT%H").replace(tzinfo=UTC)
    if h < gs.START or h + timedelta(hours=1) > vc.DEV_END:
        raise ValueError(f"hour outside the development months: {hour_s}")
    return int(h.timestamp())


def _month(task: tuple[str, str, list[str], str, str]) -> dict[str, Any]:
    """The slot volumes of the wanted hours of one month; the file is deleted afterwards."""
    market, ym, hours, root_s, base = task
    starts = {h: _start(h) for h in hours}
    root = Path(root_s) / f"trades-{market}-{ym}"
    try:
        path = fetch(archive_ref(gs.BIZ, "trades", market, ym, base=base), root, timeout=600.0)
        if path is None:
            return {"error": "missing trades file", "hours": {}}
        size = path.stat().st_size
        vol = slot_volumes(path, list(starts.values()))
        return {"hours": {h: vol[s] for h, s in starts.items()}, "bytes": size}
    except Exception as e:  # one unreadable month is recorded and skipped
        return {"error": f"{type(e).__name__}: {e}"[:200], "hours": {}}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def shocks_of(buy: F, sell: F) -> tuple[NDArray[np.bool_], NDArray[np.bool_], I64]:
    """Per step (slot 1 onwards): shock, no trade at all, and the sign of the net taker size."""
    tot = buy + sell
    traded = tot > 0
    cut = float(np.median(tot[traded])) if traded.any() else np.inf
    return (tot > cut)[1:], ~traded[1:], np.sign(buy - sell)[1:].astype(np.int64)


def market_result(
    cen: Sequence[dict[str, Any]],
    vols: dict[str, tuple[F, F]],
    e1: F,
    e2: F,
    fit_counts: dict[str, Any],
    rng: np.random.Generator,
    flips: int = FLIPS,
) -> dict[str, Any]:
    states = [vd.depth_ids("plain", r, e1, e2) for r in cen]
    counts = [v5.move_counts(vs.jump_chain(s[vs.HEAD :])[0]) for s in states]
    fit = [np.array(x, dtype=np.int64) for x in fit_counts["per_hour"]]
    a: dict[str, Any] = {
        "census": flow_test(counts, sign_flips(len(counts), flips, rng)),
        "fit": flow_test(fit, sign_flips(len(fit), flips, rng)),
        "replication": float(np.corrcoef(flow_z(counts), flow_z(fit))[0, 1]),
        "net_flow_census": np.sum([c - c.T for c in counts], axis=0).tolist(),
    }
    base = expected_area(v5.reversible_chain(np.array(fit_counts["pooled"], dtype=np.int64))[0])
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r, s in zip(cen, states, strict=True):
        if r["hour"] not in vols:
            continue
        shock, quiet, sign = shocks_of(*vols[r["hour"]])
        for name, mask in (("any", shock), ("buy", shock & (sign > 0)), ("sell", shock & (sign < 0))):
            got = matched(s, mask, quiet, base, first=vs.HEAD)
            if got is not None:
                rows[name].append(got)
    b: dict[str, Any] = {"hours_with_trades": len(vols)}
    for name in ("any", "buy", "sell"):
        hs = rows[name]
        b[name] = {"hours": len(hs)}
        if len(hs) < 10:
            continue
        b[name].update(
            shocks=int(sum(h["shocks"] for h in hs)),
            used=int(sum(h["used"] for h in hs)),
            base=np.mean([h["base"] for h in hs], axis=0).tolist(),
        )
        for key in ("c", "d", "all"):
            x = np.array([h[key] for h in hs])
            b[name][key] = mean_test(x, sign_flips(len(x), flips, rng))
    return {"A": a, "B": b}


def score(res: dict[str, Any]) -> dict[str, bool]:
    ms = list(res["markets"].values())
    if any("c" not in m["B"][k] for m in ms for k in ("any", "buy", "sell")):
        return {}  # branch B has too few hours: nothing is scored, the numbers are kept
    i25, i50 = TAUS.index(25), TAUS.index(50)

    def every(f: Any) -> bool:
        return all(bool(f(m["A"], m["B"])) for m in ms)

    def c(b: dict[str, Any], name: str, i: int) -> float:
        return float(b[name]["c"]["mean"][i])

    return {
        "K1": every(lambda a, b: a["census"]["p"] <= ALPHA),
        "K2": every(lambda a, b: a["census"]["rms_asymmetry"] < RMS_MAX),
        "K3": every(lambda a, b: a["replication"] > REPLICATION_MIN),
        "K4": every(lambda a, b: b["any"]["c"]["p"] <= ALPHA),
        "K5": every(lambda a, b: c(b, "buy", i25) * c(b, "sell", i25) > 0),
        "K6": every(lambda a, b: b["any"]["base"][i25] / c(b, "any", i25) >= BASELINE_MIN),
        "K7": not every(lambda a, b: b["any"]["d"]["p"] <= ALPHA),
        "K8": every(lambda a, b: b["any"]["all"]["p"] > ALPHA),
        "K9": every(lambda a, b: abs(c(b, "any", i50)) < abs(c(b, "any", i25))),
    }


def run(
    root: Path,
    hours_csv: Path = vc.HOURS_CSV,
    base: str = BASE_URL,
    workers: int = 1,
    every: int = vc.EVERY,
    offset: int = vc.CENSUS_OFFSET,
    counts: dict[str, Any] | None = None,
    edges: dict[str, Any] | None = None,
    seed: int = 20270101,
) -> dict[str, Any]:
    counts = json.loads(COUNTS.read_text()) if counts is None else counts
    edges = json.loads(EDGES.read_text())["markets"] if edges is None else edges
    out: dict[str, Any] = {"markets": {}, "taus": list(TAUS), "alpha": ALPHA}
    for mi, m in enumerate(vc.MARKETS):
        hs = vc.pick(vc.good_hours(hours_csv, m), offset, every)
        by_month: dict[str, list[str]] = defaultdict(list)
        for h in hs:
            by_month[h[:7].replace("-", "")].append(h)
        months = vc._map(_month, [(m, ym, x, str(root), base) for ym, x in by_month.items()], workers)
        vols = {h: v for r in months for h, v in r["hours"].items() if v[0].any() or v[1].any()}
        res = vc._map(vd._hour, [(m, h, str(root), base) for h in hs], workers)
        cen = [r for r in res if r["ok"]]
        info = market_result(
            cen,
            vols,
            np.array(edges[m]["edges_best"]),
            np.array(edges[m]["edges_deep"]),
            counts[m],
            np.random.default_rng([seed, mi]),
        )
        info.update(
            census_hours=len(cen),
            skipped=dict(Counter(r.get("error", "?") for r in res if not r["ok"])),
            trade_errors=dict(Counter(r["error"] for r in months if "error" in r)),
            trade_bytes=int(sum(r.get("bytes", 0) for r in months)),
        )
        out["markets"][m] = info
    out["score"] = score(out)
    return out


def report(res: dict[str, Any]) -> str:
    def f(x: Sequence[float]) -> str:
        return " ".join(f"{v:+.3f}" for v in x)

    lines = []
    for m, r in res["markets"].items():
        a, b = r["A"], r["B"]
        lines.append(
            f"{m}: census hours {r['census_hours']}, skipped {r['skipped']}; hours with trades "
            f"{b['hours_with_trades']}, trade errors {r['trade_errors']}, {r['trade_bytes'] / 1e6:.0f} MB"
        )
        for k in ("census", "fit"):
            t = a[k]
            lines.append(
                f"  A {k}: Q {t['q']:.1f}, null mean {t['null_mean']:.1f}, p {t['p']:.4f}, moves "
                f"{t['moves']:.0f}, rms asymmetry {t['rms_asymmetry']:.4f}"
            )
        lines.append(f"  A replication (correlation of net flows, census and fit): {a['replication']:.3f}")
        for name in ("any", "buy", "sell"):
            t = b[name]
            if "c" not in t:
                lines.append(f"  B {name}: too few hours ({t['hours']})")
                continue
            lines.append(f"  B {name}: hours {t['hours']}, shocks {t['shocks']}, matched {t['used']}")
            lines.append(f"    C at {TAUS}: {f(t['c']['mean'])} (se {f(t['c']['se'])}) p {t['c']['p']:.4f}")
            lines.append(f"    reversible chain from the same states: {f(t['base'])}")
            lines.append(f"    D: {f(t['d']['mean'])} (se {f(t['d']['se'])}) p {t['d']['p']:.4f}")
            lines.append(f"    all slots: {f(t['all']['mean'])} p {t['all']['p']:.4f}")
    lines.append(json.dumps(res["score"]))
    return "\n".join(lines)


def report_calibration(res: dict[str, Any]) -> str:
    lines = []
    for m, r in res["markets"].items():
        lines.append(f"{m}: {r['hours']} synthetic hours, {res['reps']} repetitions, level {res['alpha']}")
        for a, x in r["A"].items():
            lines.append(f"  A a={a}: rejected {x['rejected']:.3f}, rms asymmetry {x['rms_asymmetry']:.4f}")
        for a, x in r["B"].items():
            lines.append(
                f"  B a={a}: C rejected {x['c']['rejected']:.3f} (mean at 25: {x['c']['mean'][1]:+.3f}); "
                f"D rejected {x['d']['rejected']:.3f} (mean at 25: {x['d']['mean'][1]:+.3f})"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=("calibrate", "run"))
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    t0 = time.time()
    if args.what == "calibrate":
        res = calibrate(json.loads(COUNTS.read_text()), args.workers)
        text = report_calibration(res)
    else:
        if args.root is None:
            ap.error("run needs --root")
        res = run(args.root, workers=args.workers)
        text = report(res)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(text)
    print(f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
