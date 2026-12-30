"""Step 5 of docs/vortex-plan.md: a calibration of two circulation statistics on the graph of the real book.

Step 4 gave a graph of 25 states (the imbalance at the best price x the imbalance on levels 2 to 5) with
about 80 to 100 distinct pairs and about 500 moves in a window of 300 s. This step does not estimate
circulation in any real window. It reads the fit hours only, to count the moves between the 25 states, and
then works on synthetic chains built from those counts:

- the null chain is the reversible chain of the symmetrised counts, P_uv = Nbar_uv / sum_v Nbar_uv with
  Nbar = (N + N^T) / 2; it keeps the support of the real graph and has no circulation;
- a cycle of strength a is planted on the four states around the centre of the grid by multiplying the four
  moves along it by (1 + a) and the four moves against it by (1 - a), and renormalising the rows;
- two statistics of a window of 500 moves: T_EPR, the plug-in entropy production of the counts, and T_area,
  the absolute enclosed area of the path (shoelace, grid coordinates centred on the middle bin);
- two ways to a threshold: the 95th percentile of the statistic on windows of the pooled null chain
  ("pooled"), and a parametric bootstrap on the chain fitted to the window itself ("self").

The calibration asks for the share of windows rejected where the truth is reversible (the corridor is 3% to
7% for a nominal 5%), where the truth is a different reversible chain for each fit hour, and where a cycle is
planted. Development months only; no census hour is read.

Usage:
    python -m mmlab.mftda.vortex_calib5 --root data/raw/gate_vortex --workers 8 \\
        --counts-out results/mftda/vortex_counts.json --out results/mftda/vortex_calib5.json
    python -m mmlab.mftda.vortex_calib5 --counts-in results/mftda/vortex_counts.json --out ...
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
from mmlab.mftda import vortex_depth as vd
from mmlab.mftda import vortex_shape as vs

I64 = NDArray[np.int64]
F = NDArray[np.float64]

NSTATE = vd.NSTATE
SIDE = vd.SHAPE[0]
STATS = ("epr", "area")
WINDOW_MOVES = 500
STRENGTHS = (0.0, 0.01, 0.03, 0.07, 0.1, 0.25, 0.5, 1.0)
SELF_STRENGTHS = (0.0, 0.25, 1.0)
CYCLE = ((2, 2), (3, 2), (3, 3), (2, 3))  # bins (best, deep) of the four states, counter-clockwise
R_NULL = 20_000
R_POWER = 2_000
R_HET = 3_900  # 60 windows from each of up to 65 hours
R_SELF, R_INNER = 1_000, 200
CHUNK = 10_000
ALPHA = 0.05
CORRIDOR = (0.03, 0.07)
POWER_GOAL = 0.8

# the readings fixed before the run (docs/vortex-plan.md, step 5)
POWER_HIGH_A, POWER_HIGH_MIN = 1.0, 0.5  # H4
POWER_LOW_A, POWER_LOW_MAX = 0.1, 0.2  # H4
WEAK_A, WEAK_MAX = (0.01, 0.03, 0.07), 0.12  # H5
COMPARE_A = 0.5  # H6


# ---------------------------------------------------------------- counts


def move_counts(seq: I64) -> I64:
    """Directed counts of the moves of a jump chain, as a NSTATE x NSTATE matrix."""
    u, v = seq[:-1], seq[1:]
    return np.bincount(u * NSTATE + v, minlength=NSTATE * NSTATE).reshape(NSTATE, NSTATE).astype(np.int64)


def fit_counts(fit: Sequence[dict[str, Any]]) -> tuple[I64, list[I64]]:
    """The pooled counts of the moves of the fit hours, and the counts of each hour (plain bins, edges fitted
    on all fit hours, the first minute of every hour left out)."""
    e1 = vc.edges_of(np.concatenate([r["imb"].astype(np.float64) for r in fit]))
    e2 = vc.edges_of(np.concatenate([r["deep"].astype(np.float64) for r in fit]))
    per_hour = []
    for r in fit:
        s = vd.depth_ids("plain", r, e1, e2)
        per_hour.append(move_counts(vs.jump_chain(s[vs.HEAD :])[0]))
    return np.sum(per_hour, axis=0), per_hour


# ---------------------------------------------------------------- chains


def reversible_chain(counts: I64) -> tuple[F, F]:
    """The reversible chain of the symmetrised counts and its stationary law. A state with no moves keeps a
    zero row and a zero weight."""
    nbar = (counts + counts.T) / 2.0
    np.fill_diagonal(nbar, 0.0)
    r = nbar.sum(axis=1)
    p = np.divide(nbar, r[:, None], out=np.zeros_like(nbar), where=r[:, None] > 0)
    return p, r / r.sum()


def cycle_edges(cycle: Sequence[tuple[int, int]] = CYCLE) -> list[tuple[int, int]]:
    ids = [int(np.ravel_multi_index(c, vd.SHAPE)) for c in cycle]
    return [(ids[i], ids[(i + 1) % len(ids)]) for i in range(len(ids))]


def plant(p: F, a: float, cycle: Sequence[tuple[int, int]] = CYCLE) -> F:
    """Moves along the cycle are multiplied by (1 + a), moves against it by (1 - a); rows are renormalised.
    Raises if an edge of the cycle is not in the support."""
    q = p.copy()
    for u, v in cycle_edges(cycle):
        if p[u, v] <= 0 or p[v, u] <= 0:
            raise ValueError(f"edge {u}-{v} of the cycle is not in the support")
        q[u, v] *= 1.0 + a
        q[v, u] *= 1.0 - a
    return q / q.sum(axis=1, keepdims=True)


def stationary(p: F) -> F:
    """The stationary law of a chain by the left eigenvector of the eigenvalue 1 (zero rows are dropped)."""
    live = p.sum(axis=1) > 0
    q = p[np.ix_(live, live)]
    w, vec = np.linalg.eig(q.T)
    v = np.real(vec[:, np.argmin(np.abs(w - 1.0))])
    v = np.abs(v) / np.abs(v).sum()
    out = np.zeros(len(p))
    out[live] = v
    return out


def true_epr(p: F) -> float:
    """Entropy production per move of a chain, in nats (zero iff detailed balance holds; infinite when a
    move is possible whose reverse is not)."""
    pi = stationary(p)
    flow = pi[:, None] * p
    if ((flow > 0) & (flow.T <= 0)).any():
        return math.inf
    m = (flow > 0) & (flow.T > 0)
    ratio = np.where(m, flow / np.where(flow.T > 0, flow.T, 1.0), 1.0)
    return float((flow * np.log(ratio))[m].sum())


def simulate(p: F, start: I64, n: int, rng: np.random.Generator) -> I64:
    """Paths of n moves from the given start states, one row per path."""
    cum = np.cumsum(p, axis=1)
    cum[cum.sum(axis=1) > 0, -1] = 1.0
    out = np.empty((len(start), n + 1), dtype=np.int64)
    out[:, 0] = start
    for t in range(n):
        u = out[:, t]
        r = rng.random(len(start))
        out[:, t + 1] = np.minimum((r[:, None] > cum[u]).sum(axis=1), NSTATE - 1)
    return out


def draw_starts(pi: F, r: int, rng: np.random.Generator) -> I64:
    return rng.choice(NSTATE, size=r, p=pi).astype(np.int64)


# ---------------------------------------------------------------- statistics


def window_counts(seq: I64) -> NDArray[np.float64]:
    """Counts of the moves of each path, shape (paths, NSTATE, NSTATE)."""
    r = seq.shape[0]
    idx = (np.arange(r)[:, None] * NSTATE + seq[:, :-1]) * NSTATE + seq[:, 1:]
    return np.bincount(idx.ravel(), minlength=r * NSTATE * NSTATE).reshape(r, NSTATE, NSTATE).astype(float)


def t_epr(seq: I64) -> F:
    """The plug-in entropy production of the counts of a window: the sum over observed pairs of
    (n_uv - n_vu) ln((n_uv + 1/2) / (n_vu + 1/2)), in nats per window."""
    out = np.empty(len(seq))
    iu = np.triu_indices(NSTATE, 1)
    for a in range(0, len(seq), CHUNK):
        n = window_counts(seq[a : a + CHUNK])
        f, b = n[:, iu[0], iu[1]], n[:, iu[1], iu[0]]
        seen = (f + b) > 0
        out[a : a + CHUNK] = np.where(seen, (f - b) * np.log((f + 0.5) / (b + 0.5)), 0.0).sum(axis=1)
    return out


def t_area(seq: I64) -> F:
    """The absolute area enclosed by the path closed from its last state to its first (shoelace), in units
    of one bin, on coordinates centred on the middle bin."""
    c = SIDE // 2
    x = (seq // SIDE - c).astype(float)
    y = (seq % SIDE - c).astype(float)
    cross = x[:, :-1] * y[:, 1:] - y[:, :-1] * x[:, 1:]
    closing = x[:, -1] * y[:, 0] - y[:, -1] * x[:, 0]
    area: F = np.abs(0.5 * (cross.sum(axis=1) + closing))
    return area


def statistic(name: str, seq: I64) -> F:
    return t_epr(seq) if name == "epr" else t_area(seq)


# ---------------------------------------------------------------- the calibrations


def threshold(null_values: F) -> float:
    return float(np.quantile(null_values, 1.0 - ALPHA))


def pooled_null(p: F, pi: F, rng: np.random.Generator, r: int = R_NULL) -> dict[str, F]:
    seq = np.vstack(
        [simulate(p, draw_starts(pi, min(CHUNK, r - a), rng), WINDOW_MOVES, rng) for a in range(0, r, CHUNK)]
    )
    return {s: statistic(s, seq) for s in STATS}


def rejection(p: F, pi: F, thr: dict[str, float], rng: np.random.Generator, r: int) -> dict[str, float]:
    seq = simulate(p, draw_starts(pi, r, rng), WINDOW_MOVES, rng)
    return {s: float((statistic(s, seq) > thr[s]).mean()) for s in STATS}


def hour_rejection(
    per_hour: Sequence[I64], thr: dict[str, float], rng: np.random.Generator, r: int = R_HET
) -> dict[str, float]:
    """Share rejected where each window comes from the reversible chain of one fit hour (hours with fewer
    than 200 moves are skipped); the same number of windows from each hour."""
    chains = []
    for n in per_hour:
        if n.sum() >= 200:
            p, pi = reversible_chain(n)
            chains.append((p, pi))
    each = max(r // len(chains), 1)
    parts: dict[str, list[F]] = {s: [] for s in STATS}
    for p, pi in chains:
        seq = simulate(p, draw_starts(pi, each, rng), WINDOW_MOVES, rng)
        for s in STATS:
            parts[s].append(statistic(s, seq))
    return {s: float((np.concatenate(parts[s]) > thr[s]).mean()) for s in STATS} | {"hours": len(chains)}


def self_rejection(
    p: F, pi: F, rng: np.random.Generator, r: int = R_SELF, inner: int = R_INNER
) -> dict[str, float]:
    """Share rejected by a parametric bootstrap on the chain fitted to the window itself: p-value = share of
    `inner` windows of that chain, started where the window started, with a statistic at least as large."""
    seq = simulate(p, draw_starts(pi, r, rng), WINDOW_MOVES, rng)
    obs = {s: statistic(s, seq) for s in STATS}
    rej = dict.fromkeys(STATS, 0)
    for i in range(r):
        pf, _ = reversible_chain(move_counts(seq[i]))
        boot = simulate(pf, np.full(inner, seq[i, 0], dtype=np.int64), WINDOW_MOVES, rng)
        for s in STATS:
            pv = float((statistic(s, boot) >= obs[s][i]).mean())
            rej[s] += pv <= ALPHA
    return {s: rej[s] / r for s in STATS}


def calibrate_market(pooled: I64, per_hour: Sequence[I64], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    p, pi = reversible_chain(pooled)
    nbar = (pooled + pooled.T) / 2.0
    info: dict[str, Any] = {
        "moves_pooled": int(pooled.sum()),
        "pairs_in_support": int((np.triu(nbar, 1) > 0).sum()),
        "states_visited": int((pi > 0).sum()),
        "cycle_edges": [[int(u), int(v)] for u, v in cycle_edges()],
        "cycle_edge_counts": [float(nbar[u, v]) for u, v in cycle_edges()],
    }
    null = pooled_null(p, pi, rng)
    thr = {s: threshold(null[s]) for s in STATS}
    info["threshold"] = thr
    info["null_mean"] = {s: float(null[s].mean()) for s in STATS}
    info["homogeneous_fpr"] = rejection(p, pi, thr, rng, R_POWER)
    info["heterogeneous_fpr"] = hour_rejection(per_hour, thr, rng)
    power: dict[str, Any] = {}
    for a in STRENGTHS:
        q = plant(p, a)
        pw: dict[str, Any] = dict(rejection(q, stationary(q), thr, rng, R_POWER))
        e = true_epr(q)  # null (JSON) where infinite: a one-way edge
        pw["true_epr_per_move"] = e if math.isfinite(e) else None
        pw["true_epr_per_window"] = e * WINDOW_MOVES if math.isfinite(e) else None
        power[str(a)] = pw
    info["power"] = power
    info["smallest_a_power80"] = {
        s: next((a for a in STRENGTHS if power[str(a)][s] >= POWER_GOAL), None) for s in STATS
    }
    info["self"] = {}
    for a in SELF_STRENGTHS:
        q = plant(p, a)
        info["self"][str(a)] = self_rejection(q, stationary(q), rng)
    return info


def score(res: dict[str, Any]) -> dict[str, bool]:
    ms = res["markets"]

    def every(f: Any) -> bool:
        return all(f(m) for m in ms.values())

    def inside(x: float) -> bool:
        return CORRIDOR[0] <= x <= CORRIDOR[1]

    return {
        "H1": every(lambda m: all(inside(m["homogeneous_fpr"][s]) for s in STATS)),
        "H2": any(m["heterogeneous_fpr"][s] > CORRIDOR[1] for m in ms.values() for s in STATS),
        "H3": any(not inside(m["self"]["0.0"]["epr"]) for m in ms.values())
        and every(lambda m: inside(m["self"]["0.0"]["area"])),
        "H4": every(
            lambda m: (
                m["power"][str(POWER_HIGH_A)]["area"] >= POWER_HIGH_MIN
                and all(m["power"][str(POWER_LOW_A)][s] < POWER_LOW_MAX for s in STATS)
            )
        ),
        "H5": every(lambda m: all(m["power"][str(a)][s] <= WEAK_MAX for a in WEAK_A for s in STATS)),
        "H6": every(lambda m: m["power"][str(COMPARE_A)]["area"] > m["power"][str(COMPARE_A)]["epr"]),
    }


# ---------------------------------------------------------------- run


def read_counts(
    root: Path,
    hours_csv: Path = vc.HOURS_CSV,
    base: str = BASE_URL,
    workers: int = 1,
    every: int = vc.EVERY,
    offset: int = vc.FIT_OFFSET,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in vc.MARKETS:
        fit_h = vc.pick(vc.good_hours(hours_csv, m), offset, every)
        res = vc._map(vd._hour, [(m, h, str(root), base) for h in fit_h], workers)
        fit = [r for r in res if r["ok"]]
        pooled, per_hour = fit_counts(fit)
        out[m] = {
            "fit_hours": len(fit),
            "skipped": dict(Counter(r.get("error", "?") for r in res if not r["ok"])),
            "pooled": pooled.tolist(),
            "per_hour": [n.tolist() for n in per_hour],
        }
    return out


def run(counts: dict[str, Any], seed: int = 20261230) -> dict[str, Any]:
    out: dict[str, Any] = {"markets": {}}
    for i, (m, c) in enumerate(counts.items()):
        pooled = np.array(c["pooled"], dtype=np.int64)
        per_hour = [np.array(x, dtype=np.int64) for x in c["per_hour"]]
        info = calibrate_market(pooled, per_hour, seed + i)
        info.update(fit_hours=c["fit_hours"], skipped=c["skipped"])
        out["markets"][m] = info
    out["score"] = score(out)
    return out


def report(res: dict[str, Any]) -> str:
    lines = []
    for m, r in res["markets"].items():
        lines.append(
            f"{m}: fit hours {r['fit_hours']}, skipped {r['skipped']}; moves {r['moves_pooled']}, pairs "
            f"{r['pairs_in_support']}, states {r['states_visited']}; cycle edge counts "
            f"{[round(x) for x in r['cycle_edge_counts']]}; threshold {r['threshold']}"
        )
        lines.append(f"  homogeneous FPR {r['homogeneous_fpr']}; heterogeneous FPR {r['heterogeneous_fpr']}")
        for a, p in r["power"].items():
            e = p["true_epr_per_window"]
            lines.append(
                f"  a={a:>5}: power epr {p['epr']:.3f} area {p['area']:.3f}; true EPR per window "
                f"{'infinite' if e is None else format(e, '.4f')}"
            )
        for a, p in r["self"].items():
            lines.append(f"  self-bootstrap a={a}: rejected epr {p['epr']:.3f} area {p['area']:.3f}")
        lines.append(f"  smallest a with power >= {POWER_GOAL}: {r['smallest_a_power80']}")
    lines.append(json.dumps(res["score"]))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--counts-in", type=Path)
    ap.add_argument("--counts-out", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--hours-csv", type=Path, default=vc.HOURS_CSV)
    args = ap.parse_args(argv)
    if (args.root is None) == (args.counts_in is None):
        ap.error("give exactly one of --root and --counts-in")
    t0 = time.time()
    if args.counts_in is not None:
        counts = json.loads(args.counts_in.read_text())
    else:
        counts = read_counts(args.root, args.hours_csv, workers=args.workers)
        if args.counts_out is not None:
            args.counts_out.parent.mkdir(parents=True, exist_ok=True)
            args.counts_out.write_text(json.dumps(counts) + "\n")
    res = run(counts)
    res.update(window_moves=WINDOW_MOVES, strengths=list(STRENGTHS), cycle=[list(c) for c in CYCLE])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(report(res))
    print(f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
