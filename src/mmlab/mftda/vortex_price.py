"""Step 7 of docs/vortex-plan.md: does the net flow of the book pass through the moves of the price?

Step 6 found a net flow between the 25 states of the book. After that run it looked like a ratchet: long
jumps away from the centre of the grid, short steps back. This step reads development hours that no step of
this plan has read, and splits every move between two states by whether a best price changed in the same
100 ms slot (the mid, or the class of the spread). J = J_price + J_quiet.

- The flow of step 6 is the template; the share of the new flow along it that is carried by price moves is
  free of the noise of the new hours.
- J_quiet is split in the metric 1 / N into a gradient part and a cyclic part (Hodge decomposition on the
  graph). The gradient part is the flow that only closes through price moves. The cyclic part turns without
  any change of price.
- The ratchet: the mean length of the moves away from the centre minus that of the moves towards it.
- The signed area of the flow per 1,000 moves.

All of these change sign when time runs backwards, so all tests flip the sign of whole hours at random.

Usage:
    python -m mmlab.mftda.vortex_price --root data/raw/gate_vortex --workers 8 \\
        --out results/mftda/vortex_price.json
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
from mmlab.mftda import vortex_depth as vd
from mmlab.mftda import vortex_shape as vs
from mmlab.mftda import vortex_shock as sh

I64 = NDArray[np.int64]
F = NDArray[np.float64]

NSTATE = vd.NSTATE
IU = sh.IU
OFFSETS = (0, 30)  # steps 3 to 6 read the offsets 15 and 45
FLIPS = 9_999
ALPHA = 0.025
STEP6 = Path("results/mftda/vortex_shock_rerun.json")
KINDS = ("price", "quiet")

_S = np.arange(NSTATE)
B, D = _S // sh.SIDE - sh.SIDE // 2, _S % sh.SIDE - sh.SIDE // 2
LENGTH = (np.abs(B[:, None] - B[None]) + np.abs(D[:, None] - D[None])).astype(np.float64)
RADIUS = np.abs(B) + np.abs(D)
OUTWARD = RADIUS[None] > RADIUS[:, None]  # [u, v]: the move u to v leaves the centre
CROSS = 0.5 * (B[:, None] * D[None] - D[:, None] * B[None]).astype(np.float64)

# the readings fixed before the run (docs/vortex-plan.md, step 7)
REPLICATION_MIN = 0.7  # L1
GRADIENT_MIN = 0.5  # L4


def split_counts(s: I64, price: NDArray[np.bool_]) -> I64:
    """Moves of one hour by kind (price, quiet) x from x to. price[i] says that a best price changed in the
    slot of step i, the slot in which s[i - 1] became s[i]."""
    u, v, q = s[:-1], s[1:], ~price[1:]
    m = u != v
    key = (q[m].astype(np.int64) * NSTATE + u[m]) * NSTATE + v[m]
    return np.bincount(key, minlength=2 * NSTATE**2).reshape(2, NSTATE, NSTATE).astype(np.int64)


def price_changed(dm: NDArray[Any], sp: NDArray[Any]) -> NDArray[np.bool_]:
    out: NDArray[np.bool_] = (dm != 2) | np.r_[False, sp[1:] != sp[:-1]]
    return out


def cyclic_projector(n: F) -> F:
    """The matrix that takes a flow over the pairs (counts n) to its part without sources, orthogonal to the
    gradient flows n_uv (phi_v - phi_u) in the metric 1 / n."""
    e = len(n)
    div = np.zeros((NSTATE, e))
    div[IU[0], np.arange(e)] = 1.0
    div[IU[1], np.arange(e)] = -1.0
    grad = n[:, None] * div.T
    out: F = np.eye(e) - grad @ np.linalg.pinv(div @ grad, hermitian=True) @ div
    return out


def energy(j: F, w: F, flips: F) -> dict[str, float]:
    """The squared length of the summed flow in the metric w, above the mean of the flipped hours."""
    q = float((j.sum(axis=0) ** 2) @ w)
    null = ((flips @ j) ** 2) @ w
    return {
        "q": q,
        "null_mean": float(null.mean()),
        "excess": q - float(null.mean()),
        "p": float((1 + (null >= q).sum()) / (1 + len(null))),
    }


def upper(c: NDArray[Any]) -> F:
    j = (c - np.swapaxes(c, -1, -2)).astype(np.float64)
    out: F = j[..., IU[0], IU[1]]
    return out


def ratchet(c: NDArray[Any]) -> F:
    """Per hour: mean length of the moves away from the centre minus that of the moves towards it."""
    x = c.astype(np.float64)
    a = (x * LENGTH * OUTWARD).sum(axis=(1, 2)) / np.maximum((x * OUTWARD).sum(axis=(1, 2)), 1.0)
    b = (x * LENGTH * OUTWARD.T).sum(axis=(1, 2)) / np.maximum((x * OUTWARD.T).sum(axis=(1, 2)), 1.0)
    out: F = a - b
    return out


def analyse(split: I64, template: F, flips: F) -> dict[str, Any]:
    """split: hours x kind x from x to. template: the net flow of the hours read before, over the pairs."""
    tot = split.sum(axis=1)
    j = {"price": upper(split[:, 0]), "quiet": upper(split[:, 1])}
    j["all"] = j["price"] + j["quiet"]
    n = (tot + tot.transpose(0, 2, 1)).sum(axis=0)[IU].astype(np.float64)
    nq = (split[:, 1] + split[:, 1].transpose(0, 2, 1)).sum(axis=0)[IU].astype(np.float64)
    w = np.divide(1.0, n, out=np.zeros_like(n), where=n > 0)
    wq = np.divide(1.0, nq, out=np.zeros_like(nq), where=nq > 0)
    root = np.sqrt(w)
    along = {k: float((j[k].sum(axis=0) * w) @ template) for k in j}
    cyc = j["quiet"] @ cyclic_projector(nq).T
    eq, ec = energy(j["quiet"], wq, flips), energy(cyc, wq, flips)
    moves = split.sum(axis=(0, 2, 3)).astype(np.float64)
    all_e = energy(j["all"], w, flips)
    area = 1000.0 * (tot * CROSS).sum(axis=(1, 2)) / tot.sum(axis=(1, 2))
    return {
        "hours": len(split),
        "moves": float(moves.sum()),
        "price_share_moves": float(moves[0] / moves.sum()),
        "price_share_flow": along["price"] / along["all"],
        "all": all_e,
        "rms_asymmetry": float(np.sqrt(max(all_e["excess"], 0.0) / moves.sum())),
        "replication": float(np.corrcoef(j["all"].sum(axis=0) * root, template * root)[0, 1]),
        "price": energy(j["price"], w, flips),
        "quiet": eq,
        "quiet_cyclic": ec,
        "quiet_gradient_share": 1.0 - ec["excess"] / eq["excess"] if eq["excess"] > 0 else None,
        "quiet_cyclic_rms": float(np.sqrt(max(ec["excess"], 0.0) / moves[1])),
        "ratchet": sh.mean_test(ratchet(tot)[:, None], flips),
        "ratchet_by_kind": {k: float(ratchet(split[:, i].sum(axis=0)[None])[0]) for i, k in enumerate(KINDS)},
        "area_per_1000": sh.mean_test(area[:, None], flips),
        "net_flow": {
            k: (split[:, i] - split[:, i].transpose(0, 2, 1)).sum(axis=0).tolist()
            for i, k in enumerate(KINDS)
        },
        "counts": {k: split[:, i].sum(axis=0).tolist() for i, k in enumerate(KINDS)},
    }


def score(res: dict[str, Any]) -> dict[str, bool]:
    ms = res["markets"]

    def every(f: Any) -> bool:
        return all(bool(f(m)) for m in ms.values())

    btc = ms["BTC_USDT"]["area_per_1000"]
    return {
        "L1": every(lambda m: m["all"]["p"] <= ALPHA and m["replication"] > REPLICATION_MIN),
        "L2": every(lambda m: m["ratchet"]["p"] <= ALPHA and m["ratchet"]["mean"][0] > 0),
        "L3": every(lambda m: m["price_share_flow"] > m["price_share_moves"]),
        "L4": every(
            lambda m: m["quiet_gradient_share"] is not None and m["quiet_gradient_share"] >= GRADIENT_MIN
        ),
        "L5": every(lambda m: m["quiet_cyclic"]["p"] <= ALPHA),
        "L6": btc["p"] <= ALPHA and btc["mean"][0] > 0,
    }


def run(
    root: Path,
    hours_csv: Path = vc.HOURS_CSV,
    base: str = BASE_URL,
    workers: int = 1,
    every: int = vc.EVERY,
    offsets: Sequence[int] = OFFSETS,
    read_before: Sequence[int] = (vc.FIT_OFFSET, vc.CENSUS_OFFSET),
    counts: dict[str, Any] | None = None,
    edges: dict[str, Any] | None = None,
    step6: dict[str, Any] | None = None,
    seed: int = 20270102,
) -> dict[str, Any]:
    counts = json.loads(sh.COUNTS.read_text()) if counts is None else counts
    edges = json.loads(sh.EDGES.read_text())["markets"] if edges is None else edges
    step6 = json.loads(STEP6.read_text())["markets"] if step6 is None else step6
    out: dict[str, Any] = {"markets": {}, "offsets": list(offsets), "alpha": ALPHA}
    for mi, m in enumerate(vc.MARKETS):
        good = vc.good_hours(hours_csv, m)
        hs = sorted(h for o in offsets for h in vc.pick(good, o, every))
        if set(hs) & {h for o in read_before for h in vc.pick(good, o, every)}:
            raise ValueError("an hour of this step was read before")
        res = vc._map(vd._hour, [(m, h, str(root), base) for h in hs], workers)
        ok = [r for r in res if r["ok"]]
        e1, e2 = np.array(edges[m]["edges_best"]), np.array(edges[m]["edges_deep"])
        split = np.array(
            [
                split_counts(
                    vd.depth_ids("plain", r, e1, e2)[vs.HEAD :],
                    price_changed(r["dm"], r["sp"])[vs.HEAD :],
                )
                for r in ok
            ]
        )
        old = np.array(counts[m]["pooled"], dtype=np.float64)
        template = upper(old) + np.array(step6[m]["A"]["net_flow_census"], dtype=np.float64)[IU]
        rng = np.random.default_rng([seed, mi])
        info = analyse(split, template, sh.sign_flips(len(split), FLIPS, rng))
        info["skipped"] = dict(Counter(r.get("error", "?") for r in res if not r["ok"]))
        out["markets"][m] = info
    out["score"] = score(out)
    return out


def report(res: dict[str, Any]) -> str:
    lines = []
    for m, r in res["markets"].items():
        g = r["quiet_gradient_share"]
        lines.append(
            f"{m}: hours {r['hours']}, skipped {r['skipped']}; moves {r['moves']:.0f}, with a price change "
            f"{r['price_share_moves']:.3f}"
        )
        for k in ("all", "price", "quiet", "quiet_cyclic"):
            e = r[k]
            lines.append(f"  {k:>12}: Q {e['q']:.1f}, null mean {e['null_mean']:.1f}, p {e['p']:.4f}")
        lines.append(
            f"  rms asymmetry {r['rms_asymmetry']:.4f}; correlation with the flow of step 6 "
            f"{r['replication']:.3f}; share of the flow in moves with a price change "
            f"{r['price_share_flow']:.3f}"
        )
        lines.append(
            f"  quiet flow: gradient share {'none' if g is None else format(g, '.3f')}, rms asymmetry of the "
            f"cyclic part {r['quiet_cyclic_rms']:.4f}"
        )
        t, a = r["ratchet"], r["area_per_1000"]
        lines.append(
            f"  ratchet (out minus in) {t['mean'][0]:+.4f} (se {t['se'][0]:.4f}) p {t['p']:.4f}; price "
            f"{r['ratchet_by_kind']['price']:+.4f}, quiet {r['ratchet_by_kind']['quiet']:+.4f}"
        )
        lines.append(f"  area per 1000 moves {a['mean'][0]:+.2f} (se {a['se'][0]:.2f}) p {a['p']:.4f}")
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
