"""Figures of the full-book paper, drawn from the result files of the gatebook track.

Every number on a figure is read from results/gatebook/*.json. Figure 1 is a schematic drawn from a
synthetic book with a fixed seed, and says so on its face; only its feature counts come from the files.

Usage (from the repository root):
  python -m mmlab.reporting.gatebook_figures                  # PDF files into docs/paper/figures
  python -m mmlab.reporting.gatebook_figures --format png --out /tmp/figures
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import blended_transform_factory
from scipy.spatial import Delaunay

WIDTH = 6.4  # inches: the text width of an A4 page with 2.3 cm margins, so figures print at full size

INK = "#111111"
GREY = "#767676"  # comparators; 4.5:1 on white
SOFT = "#555555"  # small text
PALE = "#CFCFCF"
HAIR = "#E4E4E4"
ACCENT = "#1C3FBF"  # the one hue: what the figure is about
TINT = "#E9EDFA"

SANS = "DejaVu Sans"  # both ship with matplotlib, so every machine draws the same glyphs
MONO = "DejaVu Sans Mono"
BASE, SMALL, TICK = 9.0, 8.0, 7.0  # titles and axis labels; legends and notes; ticks and the data line

HEAD_IN = 0.46  # heavy rule, tag line and gap above the axes
FOOT_IN = 0.30  # thin rule and data line under the axes
MINUS = chr(0x2212)
DOT = chr(0x00B7)
ARROW = chr(0x2192)


def _load(res: Path, name: str) -> Any:
    return json.loads((res / name).read_text())


def _minus(text: str) -> str:
    return text.replace("-", MINUS)


def _day(stamp: str) -> dt.date:
    return dt.date.fromisoformat(stamp[:10])


def _num(day: dt.date) -> float:
    """Days since 1970-01-01, matplotlib's date axis unit at its default epoch."""
    return float((day - dt.date(1970, 1, 1)).days)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [SANS],
            "font.monospace": [MONO],
            "font.size": BASE,
            "axes.labelsize": BASE,
            "axes.titlesize": BASE,
            "xtick.labelsize": TICK,
            "ytick.labelsize": TICK,
            "legend.fontsize": SMALL,
            "text.color": INK,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "xtick.minor.size": 2.0,
            "xtick.minor.width": 0.6,
            "legend.frameon": False,
            "lines.solid_capstyle": "butt",
            "hatch.color": PALE,
            "hatch.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def _mono_ticks(ax: Axes) -> None:
    ax.tick_params(axis="both", labelfontfamily="monospace")


def _sheet(height: float, tag: str, subject: str, data: str) -> Figure:
    """A page-wide figure: heavy rule and tag line on top, thin rule and data line at the foot."""
    fig = plt.figure(figsize=(WIDTH, height))
    top = 1 - 0.02 / height
    fig.add_artist(Line2D([0, 1], [top, top], transform=fig.transFigure, color=INK, lw=2.4))
    y = top - 0.08 / height
    fig.text(0, y, tag, family=MONO, weight="bold", size=BASE, va="top", ha="left")
    fig.text(1, y, subject.upper(), family=MONO, size=SMALL, va="top", ha="right")
    foot = 0.13 / height
    fig.add_artist(Line2D([0, 1], [foot, foot], transform=fig.transFigure, color=INK, lw=0.6))
    fig.text(0, foot - 0.05 / height, "DATA  " + data, family=MONO, size=TICK, color=SOFT, va="top")
    return fig


def _body(
    fig: Figure, below_in: float, left_in: float = 0.75, right_in: float = 0.05, head_in: float = HEAD_IN
) -> tuple[float, float, float, float]:
    """The axes box under the header, `below_in` inches above the foot rule for tick and axis labels."""
    h = fig.get_figheight()
    return (
        left_in / WIDTH,
        (FOOT_IN + below_in) / h,
        1 - (left_in + right_in) / WIDTH,
        1 - (head_in + FOOT_IN + below_in) / h,
    )


def fig_readings(res: Path) -> Figure:
    """Figure 1: the three readings of one book, drawn on a synthetic book."""
    # Methods: fig1_readings
    # 1. Schematic: a synthetic book drawn from a fixed seed, not data.
    # 2. A: size per 0.5-bps bin within 20 bps of the mid; brackets: one wall and one hole, each its
    #    persistence.
    # 3. B: one point per level (distance from the mid, log size); shaded: the alpha complex at one radius.
    # 4. C: one point a second over 300 s (mid change against best-level imbalance); shaded: balls of one
    #    radius around each point, whose union encloses a loop.
    # 5. Feature counts per construction: the groups of results/gatebook/test.json.
    groups = _load(res, "test.json")["config"]["groups"]
    rng = np.random.default_rng(7)
    fig = _sheet(
        2.95,
        "FIG. 1",
        f"Schematic {DOT} a synthetic book, not data",
        "synthetic, seed 7; feature counts: results/gatebook/test.json",
    )
    h = fig.get_figheight()
    gap, left = 0.32, 0.08
    pw = (WIDTH - left - 2 * gap) / 3
    b0, ph = (FOOT_IN + 0.62) / h, 1 - (HEAD_IN + 0.16 + FOOT_IN + 0.62) / h
    axes = [fig.add_axes(((left + i * (pw + gap)) / WIDTH, b0, pw / WIDTH, ph)) for i in range(3)]
    heads = ["A  DEPTH PROFILE", "B  CLOUD OF PRICE LEVELS", "C  TOP OF BOOK, LAST 300 S"]
    feet = [
        f"SUPER/SUBLEVEL PERSISTENCE\n{ARROW} {len(groups['profile'])} FEATURES",
        f"ALPHA COMPLEX, H0 AND H1\n{ARROW} {len(groups['alpha'])} FEATURES",
        f"RIPS FILTRATION, H0 AND H1\n{ARROW} {len(groups['top'])} FEATURES",
    ]
    for ax, head, foot in zip(axes, heads, feet, strict=True):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0, 1.04, head, transform=ax.transAxes, family=MONO, weight="bold", size=SMALL, va="bottom")
        ax.text(0, -0.17, foot, transform=ax.transAxes, family=MONO, size=SMALL, va="top")

    # A: depth profile, bid to the left of the mid and ask to the right.
    ax = axes[0]
    d = np.arange(0.25, 20, 0.5)
    base = 1.0 + 0.06 * d + 0.075 * np.cumsum(rng.standard_normal(d.size))
    bid = np.clip(base + 0.2 * rng.standard_normal(d.size), 0.2, None)
    ask = np.clip(base + 0.2 * rng.standard_normal(d.size), 0.2, None)
    bid[13] += 2.4  # a wall
    ask[22] = 0.25  # a hole
    ax.bar(-d, bid, width=0.42, color=GREY, lw=0)
    ax.bar(d, ask, width=0.42, color=GREY, lw=0)
    ax.bar([-d[13]], [bid[13]], width=0.42, color=ACCENT, lw=0)
    ax.bar([d[22]], [ask[22]], width=0.42, color=ACCENT, lw=0)
    ax.axvline(0, color=INK, lw=0.9)
    bracket = {"arrowstyle": "|-|", "lw": 0.8, "mutation_scale": 2.5, "color": ACCENT}
    sad = max(bid[12], bid[14])
    ax.annotate("", xy=(-d[13] - 2.0, bid[13]), xytext=(-d[13] - 2.0, sad), arrowprops=bracket)
    ax.text(
        -d[13] - 2.6,
        (bid[13] + sad) / 2,
        "WALL",
        family=MONO,
        size=SMALL,
        color=ACCENT,
        ha="right",
        va="center",
    )
    rim = min(ask[21], ask[23])
    ax.annotate("", xy=(d[22] + 1.2, ask[22]), xytext=(d[22] + 1.2, rim), arrowprops=bracket)
    ax.text(d[22] + 1.8, rim + 0.25, "HOLE", family=MONO, size=SMALL, color=ACCENT, ha="left", va="bottom")
    ax.set_xlim(-21, 21)
    ax.set_ylim(0, max(float(np.max(bid)), float(np.max(ask))) * 1.08)
    ax.set_xlabel("Bid ← mid → ask, 20 bps", labelpad=2)

    # B: cloud of levels and its alpha complex at one radius.
    ax = axes[1]
    n = 40
    px = np.concatenate([-rng.uniform(0.2, 20, n // 2), rng.uniform(0.2, 20, n // 2)])
    py = np.log(np.clip(1.0 + 0.06 * np.abs(px) + 0.4 * rng.standard_normal(n), 0.15, None))
    pts = np.column_stack([(px - np.mean(px)) / np.std(px), (py - np.mean(py)) / np.std(py)])
    r = 0.42
    for s in Delaunay(pts).simplices:
        a, b, c = pts[s]
        la, lb, lc = np.linalg.norm(b - c), np.linalg.norm(a - c), np.linalg.norm(a - b)
        area = 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
        if area > 0 and la * lb * lc / (4 * area) <= r:
            ax.fill(pts[s, 0], pts[s, 1], color=TINT, lw=0, zorder=1)
        for i, j in ((0, 1), (1, 2), (0, 2)):
            if np.linalg.norm(pts[s[i]] - pts[s[j]]) / 2 <= r:
                ax.plot(pts[[s[i], s[j]], 0], pts[[s[i], s[j]], 1], color=ACCENT, lw=0.8, zorder=2)
    ax.plot(pts[:, 0], pts[:, 1], ls="", marker="s", ms=2.6, color=INK, zorder=3)
    ax.margins(0.08)
    ax.set_xlabel("Distance from mid", labelpad=2)
    ax.set_ylabel("Log size", labelpad=2)

    # C: path of the top of the book; balls of one radius around each second.
    ax = axes[2]
    t = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    rad = 1.0 + 0.10 * np.cumsum(rng.standard_normal(300)) / np.sqrt(np.arange(1, 301))
    qx = rad * np.cos(t) + 0.05 * rng.standard_normal(300)
    qy = 0.8 * rad * np.sin(t) + 0.05 * rng.standard_normal(300)
    for x0, y0 in zip(qx, qy, strict=True):
        ax.add_patch(Circle((float(x0), float(y0)), 0.16, color=TINT, lw=0, zorder=1))
    ax.plot(qx, qy, color=GREY, lw=0.5, zorder=2)
    ax.plot(qx, qy, ls="", marker="o", ms=1.0, color=INK, zorder=3)
    ax.text(0, 0, "LOOP\n= H1 BAR", family=MONO, size=SMALL, color=ACCENT, ha="center", va="center")
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.06)
    ax.set_xlabel("Mid change", labelpad=2)
    ax.set_ylabel("Best-level imbalance", labelpad=2)
    return fig


def fig_archive(res: Path) -> Figure:
    """Figure 2: the audit of the archive, month by month."""
    # Methods: fig2_archive
    # 1. results/gatebook/survey.json: one hour drawn at random per UTC day and market, Aug 2021 to Oct 2024.
    # 2. Good: the replayed book agrees with the exchange's top-10 snapshots; share of all drawn hours of the
    #    month, missing files counted as not good.
    # 3. Files chain: the hour's files chain to the next hour (BTC_USDT), same denominator.
    # 4. Hatched: the held-out months and black line: the break, both from the periods of heldout.json.
    survey = _load(res, "survey.json")["markets"]
    periods = _load(res, "heldout.json")["config"]["periods"]
    btc, eth = survey["BTC_USDT"]["months"], survey["ETH_USDT"]["months"]
    hours = survey["BTC_USDT"]["hours"]
    months = sorted(btc)
    x = np.array([_num(dt.date(int(m[:4]), int(m[5:]), 15)) for m in months])
    good_b = np.array([100 * btc[m]["good"] / btc[m]["hours"] for m in months])
    good_e = np.array([100 * eth[m]["good"] / eth[m]["hours"] for m in months])
    chain_b = np.array([100 * btc[m]["chained"] / btc[m]["hours"] for m in months])
    held0, brk = _day(periods[0][1]), _day(periods[-1][2])

    fig = _sheet(
        3.0,
        "FIG. 2",
        f"Gate full-book archive, audit of {hours:,} drawn hours per market",
        "results/gatebook/survey.json, heldout.json",
    )
    ax = fig.add_axes(_body(fig, 0.22, right_in=1.05))
    for v in (25, 50, 75, 100):
        ax.axhline(v, color=HAIR, lw=0.6, zorder=0)
    ax.axvspan(_num(held0), _num(brk), facecolor="none", hatch="////", edgecolor=PALE, lw=0, zorder=0)
    ax.axvline(_num(brk), color=INK, lw=1.8, zorder=4)
    ax.plot(x, chain_b, color=ACCENT, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.plot(x, good_e, color=GREY, lw=1.0, marker="s", ms=3.2, mfc="white", mec=GREY, mew=0.9, zorder=3)
    ax.plot(x, good_b, color=ACCENT, lw=1.6, marker="s", ms=3.4, mec=ACCENT, zorder=5)

    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel("Share of drawn hours (%)")
    ax.set_xlim(_num(dt.date(2021, 7, 10)), _num(dt.date(2024, 11, 20)))
    years = range(int(months[0][:4]) + 1, int(months[-1][:4]) + 1)
    ax.set_xticks([_num(dt.date(yr, 1, 1)) for yr in years], [str(yr) for yr in years])
    ax.set_xticks(
        [_num(dt.date(yr, mo, 1)) for yr in [years[0] - 1, *years] for mo in (4, 7, 10)], minor=True
    )
    _mono_ticks(ax)

    kw: dict[str, Any] = {"family": MONO, "size": SMALL, "va": "center", "clip_on": False}
    xr = _num(dt.date(2024, 12, 5))
    ax.text(xr, chain_b[-1], "BTC FILES CHAIN", color=ACCENT, **kw)
    ax.text(xr, good_e[-1] + 3, f"ETH GOOD {good_e[-1]:.0f}%", color=GREY, **kw)
    ax.text(xr, good_b[-1] - 3, f"BTC GOOD {good_b[-1]:.0f}%", color=ACCENT, weight="bold", **kw)
    ax.text(_num(held0) + 9, 106, "HELD-OUT MONTHS", family=MONO, size=SMALL, color=SOFT, va="center")
    ax.text(
        _num(dt.date(2021, 8, 1)), 106, "DEVELOPMENT MONTHS", family=MONO, size=SMALL, color=SOFT, va="center"
    )
    ax.text(
        _num(brk) - 8, 6, f"BREAK\n{brk:%d %b %Y}".upper(), family=MONO, size=SMALL, ha="right", va="bottom"
    )

    note: dict[str, Any] = {
        "family": MONO,
        "size": SMALL,
        "color": SOFT,
        "arrowprops": {"arrowstyle": "-", "lw": 0.6, "color": SOFT},
    }
    for month, where in (
        ("2021-11", (dt.date(2021, 12, 20), 30.0)),
        ("2023-01", (dt.date(2023, 3, 10), 12.0)),
    ):
        i = months.index(month)
        text = f"{btc[month]['missing']} DAYS MISSING"
        ax.annotate(text, xy=(x[i], good_b[i]), xytext=(_num(where[0]), where[1]), **note)
    return fig


def fig_steps(res: Path) -> Figure:
    """Figure 3: the five registered steps and what passed each one."""
    # Methods: fig3_steps
    # 1. The five registered steps of the track and what passed each one.
    # 2. Counts read from results/gatebook/redundancy.json (development decisions), test.json (cells,
    #    candidates, features, baselines), test_twin.json (candidates, twin baselines) and heldout.json
    #    (periods, gain, interval, verdict).
    dev, twin, held = _load(res, "test.json"), _load(res, "test_twin.json"), _load(res, "heldout.json")
    rows = _load(res, "redundancy.json")["rows"]
    periods = held["config"]["periods"]
    end = _day(periods[-1][2]) - dt.timedelta(days=1)
    start = _day(periods[0][1])
    g = held["cell"]["gain"]
    n_topo, n_base = len(dev["config"]["topology"]), len(dev["config"]["baselines"])
    n_twin_base, n_twin = len(twin["config"]["baselines"]), len(twin["config"]["twin_columns"])
    steps = [
        (
            "AUDIT THE ARCHIVE",
            "replay drawn hours, check them against top-10 slices",
            f"USABLE TO {end:%d %b %Y}".upper(),
        ),
        (
            "BUILD THE DEVELOPMENT DATASET",
            "six random hours a day, Aug 2021 to Aug 2023",
            f"{rows:,} DECISIONS",
        ),
        (
            "DEVELOPMENT TEST",
            f"{n_topo} topological features over {n_base} baselines, {len(dev['cells'])} cells",
            f"{len(dev['candidates'])} CANDIDATES",
        ),
        (
            "TWIN CHECK",
            f"over {n_twin_base} baselines that hold {n_twin} plain statistics",
            f"{len(twin['candidates'])} CANDIDATE: {', '.join(twin['candidates'])}",
        ),
        (
            f"HELD-OUT TEST, {held['config']['hypothesis']}",
            f"{held['config']['label']}, {start:%b %Y} to {end:%d %b %Y}, read once",
            "CONFIRMED" if held["cell"]["confirmed"] else "NOT CONFIRMED",
        ),
    ]
    fig = _sheet(
        3.45,
        "FIG. 3",
        "Five registered steps and what passed each",
        "results/gatebook/redundancy.json, test.json, test_twin.json, heldout.json",
    )
    ax = fig.add_axes(_body(fig, 0.1, left_in=0.0, right_in=0.0, head_in=0.36))
    ax.set_axis_off()
    ax.set_xlim(0, WIDTH)
    n = len(steps)
    ax.set_ylim(-0.1, n * 0.6)
    bw, bh, tab = 3.55, 0.44, 0.34
    rx, rw = 4.05, WIDTH - 4.05 - 0.02
    arrow: dict[str, Any] = {"arrowstyle": "-|>", "mutation_scale": 7, "lw": 1.0, "color": INK}
    for i, (head, sub, out) in enumerate(steps):
        y = (n - 1 - i) * 0.6
        last = i == n - 1
        ax.add_patch(Rectangle((0, y), tab, bh, facecolor=INK, edgecolor=INK, lw=1.2))
        ax.text(
            tab / 2,
            y + bh / 2,
            f"{i + 1:02d}",
            family=MONO,
            weight="bold",
            size=BASE,
            color="white",
            ha="center",
            va="center",
        )
        ax.add_patch(Rectangle((tab, y), bw - tab, bh, facecolor="white", edgecolor=INK, lw=1.2))
        ax.text(tab + 0.1, y + bh * 0.68, head, family=MONO, weight="bold", size=SMALL, va="center")
        ax.text(tab + 0.1, y + bh * 0.28, sub, size=TICK, color=SOFT, va="center")
        pad = 0.0 if last else 0.05
        face, edge = (ACCENT, ACCENT) if last else ("white", INK)
        ax.add_patch(Rectangle((rx, y + pad), rw, bh - 2 * pad, facecolor=face, edgecolor=edge, lw=1.2))
        if last:
            ax.text(
                rx + 0.1,
                y + bh * 0.68,
                out,
                family=MONO,
                weight="bold",
                size=SMALL,
                color="white",
                va="center",
            )
            gl = _minus("{gain:+.4f} ({lo:+.4f} TO {hi:+.4f}) NATS".format(**g))
            ax.text(rx + 0.1, y + bh * 0.3, gl, family=MONO, size=TICK, color="white", va="center")
        else:
            ax.text(rx + 0.1, y + bh / 2, out, family=MONO, weight="bold", size=SMALL, va="center")
        ax.add_patch(FancyArrowPatch((bw + 0.05, y + bh / 2), (rx - 0.05, y + bh / 2), **arrow))
        if not last:
            ax.add_patch(FancyArrowPatch((tab + 0.5, y), (tab + 0.5, y - 0.6 + bh), **arrow))
    return fig


def fig_twin(res: Path) -> Figure:
    """Figure 4: the candidate cells of the development test, over the plain baselines and their twins."""
    # Methods: fig4_twin
    # 1. results/gatebook/test.json and test_twin.json: the candidate cells of the development test.
    # 2. Each mark: gain in log loss, nats per decision, from adding the topological features to a ridge
    #    multinomial logit, development quarters pooled; bar: the day-bootstrap interval as stored.
    # 3. Development test over the plain baselines at 1 - 0.05/21; twin check over the baselines and the
    #    twin statistics at 1 - 0.05/13.
    # 4. Dashed line: the registered bar.
    dev, twin = _load(res, "test.json"), _load(res, "test_twin.json")
    cells = list(dev["candidates"])
    bar = float(dev["config"]["min_gain"])
    horizon = [int(c.rsplit("_", 1)[1]) for c in cells]
    pos, y = 0.0, []
    for i, hz in enumerate(horizon):
        if i and hz != horizon[i - 1]:
            pos -= 0.7
        y.append(pos)
        pos -= 1.0
    ys = np.array(y)

    fig = _sheet(
        4.3,
        "FIG. 4",
        f"Twin check: {len(cells)} candidate cells, two sets of baselines",
        "results/gatebook/test.json, test_twin.json",
    )
    ax = fig.add_axes(_body(fig, 0.42, left_in=0.95, right_in=0.1, head_in=0.66))
    for i, c in enumerate(cells):
        if c in twin["candidates"]:
            ax.axhspan(ys[i] - 0.48, ys[i] + 0.48, color=TINT, lw=0, zorder=0)
        if i and horizon[i] != horizon[i - 1]:
            ax.axhline((ys[i] + ys[i - 1]) / 2, color=INK, lw=0.6, zorder=1)
    ax.axvline(0, color=INK, lw=0.9, zorder=1)
    ax.axvline(bar, color=INK, lw=1.0, ls=(0, (4, 2.5)), zorder=1)
    off = 0.17
    for i, c in enumerate(cells):
        d, t = dev["cells"][c]["gain"], twin["cells"][c]["gain"]
        ax.plot([d["lo"], d["hi"]], [ys[i] + off] * 2, color=GREY, lw=1.1, zorder=2)
        ax.plot(
            [d["gain"]], [ys[i] + off], ls="", marker="s", ms=4.0, mfc="white", mec=GREY, mew=1.0, zorder=3
        )
        ax.plot([t["lo"], t["hi"]], [ys[i] - off] * 2, color=ACCENT, lw=2.2, zorder=4)
        ax.plot([t["gain"]], [ys[i] - off], ls="", marker="s", ms=4.4, color=ACCENT, zorder=5)
    ax.set_yticks(ys)
    ax.set_yticklabels(cells)
    for lab in ax.get_yticklabels():
        if lab.get_text() in twin["candidates"]:
            lab.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(ys[-1] - 0.7, ys[0] + 0.9)
    ax.margins(x=0.04)
    _mono_ticks(ax)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _minus(f"{v:.3f}")))
    n_topo = len(dev["config"]["topology"])
    ax.set_xlabel(f"Gain in log loss from adding the {n_topo} topological features (nats per decision)")
    ax.text(bar, ys[0] + 0.62, f" REGISTERED BAR {bar:.3f}", family=MONO, size=SMALL, va="center", ha="left")
    ax.text(
        1.0,
        -0.13,
        f"HIGHER = BETTER {ARROW}",
        transform=ax.transAxes,
        family=MONO,
        size=SMALL,
        color=SOFT,
        ha="right",
        va="top",
    )
    handles = [
        Line2D([], [], color=GREY, lw=1.1, marker="s", ms=4.0, mfc="white", mec=GREY, mew=1.0),
        Line2D([], [], color=ACCENT, lw=2.2, marker="s", ms=4.4),
    ]
    labels = [
        f"DEVELOPMENT TEST {DOT} {len(dev['config']['baselines'])} BASELINES",
        f"TWIN CHECK {DOT} {len(twin['config']['baselines'])} BASELINES",
    ]
    ax.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
        ncol=2,
        prop={"family": MONO, "size": SMALL},
        handlelength=2.0,
        columnspacing=1.2,
        borderaxespad=0.1,
    )
    return fig


def fig_spread60(res: Path) -> Figure:
    """Figure 5: the held-out cell by test period, in development and held out."""
    # Methods: fig5_spread60
    # 1. results/gatebook/test_twin.json (twin check, development) and heldout.json: the held-out cell.
    # 2. Bars: gain in log loss, nats per decision, from adding the topological features to the twin-check
    #    baselines, by test period; each period forecast by a model fitted on all earlier rows.
    # 3. Dashed line and band: each phase's pooled gain and day-bootstrap interval as stored
    #    (1 - 0.05/13 in development, 95% held out). The last held-out period ends on 11 October 2024.
    twin, held = _load(res, "test_twin.json"), _load(res, "heldout.json")
    label = held["config"]["label"]
    tq, hq = twin["cells"][label]["gain_by_quarter"], held["cell"]["gain_by_quarter"]
    tp, hp = twin["cells"][label]["gain"], held["cell"]["gain"]

    def tick(k: str) -> str:
        year, rest = k.split("-")
        return (
            f"{year}\n{rest}"
            if rest.startswith("Q")
            else f"{year}\n{dt.date(int(year), int(rest), 1):%b}".upper()
        )

    fig = _sheet(
        3.0,
        "FIG. 5",
        f"{label}: development quarters against held-out periods",
        "results/gatebook/test_twin.json, heldout.json",
    )
    x0, y0, w0, h0 = _body(fig, 0.34)
    gap = 0.18 / WIDTH
    wl = (w0 - gap) * len(tq) / (len(tq) + len(hq))
    a1 = fig.add_axes((x0, y0, wl, h0))
    a2 = fig.add_axes((x0 + wl + gap, y0, w0 - wl - gap, h0), sharey=a1)
    panels = (
        (a1, tq, tp, GREY, SOFT, f"DEVELOPMENT {DOT} TWIN CHECK"),
        (a2, hq, hp, ACCENT, ACCENT, f"HELD OUT {DOT} {held['config']['hypothesis']} {DOT} READ ONCE"),
    )
    for ax, vals, pooled, col, text_col, head in panels:
        xx = np.arange(len(vals))
        ax.axhspan(pooled["lo"], pooled["hi"], color=col, alpha=0.16, lw=0, zorder=0)
        ax.axhline(pooled["gain"], color=col, lw=1.0, ls=(0, (4, 2)), zorder=1)
        ax.bar(xx, list(vals.values()), width=0.66, color=col, lw=0, zorder=2)
        ax.axhline(0, color=INK, lw=0.9, zorder=3)
        ax.set_xticks(xx)
        ax.set_xticklabels([tick(k) for k in vals])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(vals) - 0.4)
        ax.text(0, 1.03, head, transform=ax.transAxes, family=MONO, weight="bold", size=SMALL, va="bottom")
        _mono_ticks(ax)
        txt = _minus("POOLED {gain:+.4f} ({lo:+.4f} TO {hi:+.4f})".format(**pooled))
        ax.text(
            1.0,
            0.97,
            txt,
            transform=ax.transAxes,
            family=MONO,
            size=SMALL,
            color=text_col,
            ha="right",
            va="top",
        )
    a1.set_ylabel("Gain in log loss (nats per decision)")
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _minus(f"{v:.2f}")))
    a2.tick_params(axis="y", left=False, labelleft=False)
    a2.spines["left"].set_visible(False)
    every = [*tq.values(), *hq.values()]
    a1.set_ylim(min(every) - 0.006, max(every) + 0.006)
    return fig


def fig_activity(res: Path) -> Figure:
    """Figure 6: the share of each feature that plain statistics explain, by two learners."""
    # Methods: fig6_activity
    # 1. results/gatebook/redundancy.json (step 6: linear least squares, design "all") and redundancy7.json
    #    (step 7: gradient-boosted trees, design gb_all, the registered reading).
    # 2. Each mark: out-of-sample R2 of one feature regressed on the baselines and twin statistics over
    #    the development decisions, fitted on odd UTC days and scored on even ones and the reverse, mean of
    #    the two.
    # 3. Dotted lines: the registered thresholds for "mostly activity" and "activity".
    # 4. Depth profile: its features in one row, spread vertically by a fixed jitter.
    r6, r7 = _load(res, "redundancy.json"), _load(res, "redundancy7.json")
    groups = _load(res, "test.json")["config"]["groups"]
    lo_t, hi_t = float(r7["config"]["not_activity"]), float(r7["config"]["activity"])
    order = ["h0_total", "h0_longest", "h0_entropy", "h1_total", "h1_count", "h1_entropy", "h1_longest"]
    names = {"total": "total", "longest": "longest bar", "entropy": "entropy", "count": "count"}

    def lab(f: str) -> str:
        dim, stat = f.split("_")[1:3]
        return f"{dim.upper()} {names[stat]}"

    blocks = [
        ("TOP-OF-BOOK PATH", [f for o in order for f in groups["top"] if f.endswith(o)]),
        ("CLOUD OF LEVELS", [f for o in order for f in groups["alpha"] if f.endswith(o)]),
    ]
    fig = _sheet(
        4.7,
        "FIG. 6",
        "Share of each feature explained by plain statistics",
        "results/gatebook/redundancy.json, redundancy7.json",
    )
    ax = fig.add_axes(_body(fig, 0.42, left_in=1.2, right_in=0.1, head_in=0.66))
    yv = 0.0
    ticks: list[float] = []
    labels: list[str] = []
    heads: list[tuple[str, float]] = []
    for head, feats in blocks:
        heads.append((head, yv))
        yv -= 1.0
        for f in feats:
            lin, tree = r6["features"][f]["all"], r7["features"][f]["gb_all"]
            ax.plot([lin, tree], [yv, yv], color=PALE, lw=0.9, zorder=1)
            ax.plot([lin], [yv], ls="", marker="s", ms=4.0, mfc="white", mec=GREY, mew=1.0, zorder=2)
            ax.plot([tree], [yv], ls="", marker="s", ms=4.4, color=ACCENT, zorder=3)
            if f.endswith("h1_longest"):
                ax.text(
                    tree + 0.03,
                    yv,
                    f"{tree:.2f}",
                    family=MONO,
                    size=SMALL,
                    weight="bold",
                    color=ACCENT,
                    va="center",
                )
            ticks.append(yv)
            labels.append(lab(f))
            yv -= 1.0
        yv -= 0.5
    heads.append(("DEPTH PROFILE", yv))
    yv -= 1.0
    prof = groups["profile"]
    jit = np.random.default_rng(1).uniform(-0.22, 0.22, len(prof))
    lin_p = [r6["features"][f]["all"] for f in prof]
    tree_p = [r7["features"][f]["gb_all"] for f in prof]
    ax.plot(lin_p, yv + jit, ls="", marker="s", ms=3.0, mfc="white", mec=GREY, mew=0.8, zorder=2)
    ax.plot(tree_p, yv + jit, ls="", marker="s", ms=3.2, color=ACCENT, zorder=3)
    ticks.append(yv)
    labels.append(f"{len(prof)} features")
    for v in (lo_t, hi_t):
        ax.axvline(v, color=INK, lw=0.8, ls=(0, (1, 2)), zorder=0)
    ax.axvline(0, color=INK, lw=0.9, zorder=0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    for t in ax.get_yticklabels():
        if t.get_text() == "H1 longest bar":
            t.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    _mono_ticks(ax)
    flush_left = blended_transform_factory(fig.transFigure, ax.transData)
    for head, hy in heads:
        ax.text(
            0, hy, head, transform=flush_left, family=MONO, weight="bold", size=SMALL, ha="left", va="center"
        )
    top = 0.9
    ax.set_ylim(yv - 0.7, top)
    ax.set_xlim(-0.06, 1.02)
    zones = (
        (lo_t / 2, "NOT ACTIVITY"),
        ((lo_t + hi_t) / 2, "MOSTLY ACTIVITY"),
        ((hi_t + 1.02) / 2, "ACTIVITY"),
    )
    for xc, txt in zones:
        ax.text(xc, top - 0.1, txt, family=MONO, size=TICK, color=SOFT, ha="center", va="top")
    ax.set_xlabel("Share of the feature's variance explained out of sample ($R^2$)")
    handles = [
        Line2D([], [], ls="", marker="s", ms=4.4, color=ACCENT),
        Line2D([], [], ls="", marker="s", ms=4.0, mfc="white", mec=GREY, mew=1.0),
    ]
    ax.legend(
        handles,
        [f"TREES {DOT} STEP 7, THE READING", f"LINEAR {DOT} STEP 6"],
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
        ncol=2,
        prop={"family": MONO, "size": SMALL},
        handletextpad=0.3,
        columnspacing=1.6,
        borderaxespad=0.1,
    )
    return fig


FIGURES: dict[str, Callable[[Path], Figure]] = {
    "fig1_readings": fig_readings,
    "fig2_archive": fig_archive,
    "fig3_steps": fig_steps,
    "fig4_twin": fig_twin,
    "fig5_spread60": fig_spread60,
    "fig6_activity": fig_activity,
}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Draw the figures of the full-book paper from the gatebook results."
    )
    p.add_argument(
        "--results", type=Path, default=Path("results/gatebook"), help="folder of the result files"
    )
    p.add_argument("--out", type=Path, default=Path("docs/paper/figures"), help="folder for the figures")
    p.add_argument("--format", choices=["pdf", "png", "svg"], default="pdf")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    for name, draw in FIGURES.items():
        fig = draw(a.results)
        path = a.out / f"{name}.{a.format}"
        if a.format == "pdf":
            fig.savefig(path, metadata={"Creator": None, "Producer": None, "CreationDate": None})
        else:
            fig.savefig(path)
        plt.close(fig)
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
