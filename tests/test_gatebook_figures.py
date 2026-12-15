"""The paper's figures draw from the stored gatebook results and print what those files hold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("matplotlib")

from mmlab.reporting import gatebook_figures as gf

RESULTS = Path(__file__).resolve().parents[1] / "results" / "gatebook"


def _load(name: str) -> Any:
    return json.loads((RESULTS / name).read_text())


def _texts(fig: Any) -> set[str]:
    out = {t.get_text() for t in fig.texts}
    for ax in fig.axes:
        out |= {t.get_text() for t in ax.texts}
        out |= {t.get_text() for t in ax.get_yticklabels()}
    return out


def test_main_writes_every_figure(tmp_path: Path) -> None:
    assert gf.main(["--results", str(RESULTS), "--out", str(tmp_path), "--format", "png"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"{name}.png" for name in gf.FIGURES)


def test_steps_print_the_stored_counts_and_verdict() -> None:
    gf.style()
    texts = _texts(gf.fig_steps(RESULTS))
    held = _load("heldout.json")["cell"]
    assert f"{_load('redundancy.json')['rows']:,} DECISIONS" in texts
    assert f"{len(_load('test.json')['candidates'])} CANDIDATES" in texts
    assert ("CONFIRMED" if held["confirmed"] else "NOT CONFIRMED") in texts
    assert gf._minus("{gain:+.4f} ({lo:+.4f} TO {hi:+.4f}) NATS".format(**held["gain"])) in texts


def test_twin_figure_has_one_row_per_candidate() -> None:
    gf.style()
    texts = _texts(gf.fig_twin(RESULTS))
    assert set(_load("test.json")["candidates"]) <= texts


def test_pdf_carries_no_creator_or_date(tmp_path: Path) -> None:
    assert gf.main(["--results", str(RESULTS), "--out", str(tmp_path)]) == 0
    raw = (tmp_path / "fig4_twin.pdf").read_bytes()
    for key in (b"/Creator", b"/Producer", b"/CreationDate"):
        assert key not in raw
