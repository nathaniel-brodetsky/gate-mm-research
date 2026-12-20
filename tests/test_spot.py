from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mmlab.mftda import sources as so
from mmlab.mftda import spot as sp

W = 64
P0 = sp.PERIOD[0]


def times(n: int, start: int = P0 - so.STEP_MS) -> np.ndarray:
    return start + so.STEP_MS * np.arange(n, dtype=np.int64)


def test_period() -> None:
    assert np.datetime64(sp.PERIOD[0], "ms") == np.datetime64("2018-06-01T00:00")
    assert np.datetime64(sp.PERIOD[1], "ms") == np.datetime64("2020-01-01T00:00")
    full = times((sp.PERIOD[1] - sp.PERIOD[0]) // so.STEP_MS + 1)
    assert sp.whole_windows(full) == list(range(10))


def test_whole_windows_and_breaks() -> None:
    period = (P0, P0 + so.STEP_MS * (1 + 4 * W))
    t = times(4 * W + 2)
    assert sp.whole_windows(t, period, W) == [0, 1, 2, 3]
    gap = np.delete(t, [W + 10, W + 11])  # two bars missing inside the second window
    assert sp.whole_windows(gap, period, W) == [0, 2, 3]
    assert sp.breaks(gap) == [(int(t[W + 9]), 2)]
    assert sp.breaks(t) == []
    late = t[2:]  # the bar before the first window is missing: its first return cannot be made
    assert sp.whole_windows(late, period, W) == [1, 2, 3]
    assert sp.whole_windows(t[: 2 * W], period, W) == [0]
    r = np.ones(len(t))
    ok = np.r_[False, np.ones(len(t) - 1, dtype=bool)]
    assert sorted(so.window_starts(t, ok, r, period, W)) == sp.whole_windows(t, period, W)  # the same grid


def test_report_and_main(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sp, "PERIOD", (P0, P0 + so.STEP_MS * (1 + 3 * W)))
    data = tmp_path / "d"
    data.mkdir()
    t = times(3 * W + 2)
    pl.DataFrame({"open_time": t, "close": np.ones(len(t))}).write_parquet(data / "AUSDT.parquet")
    cut = np.delete(t, [5])
    pl.DataFrame({"open_time": cut, "close": np.ones(len(cut))}).write_parquet(data / "BUSDT.parquet")
    out = tmp_path / "w.csv"
    assert sp.main(["windows", str(data), "--window", str(W), "--out", str(out)]) == 0
    assert out.read_text().splitlines() == [
        "symbol,bars,breaks,missing_bars,whole_windows",
        f"AUSDT,{3 * W + 1},0,0,0 1 2",
        f"BUSDT,{3 * W},1,1,1 2",
    ]
    printed = capsys.readouterr().out
    assert "symbols whole per calendar window: 0: 1, 1: 2, 2: 2" in printed
    assert "at least 6 whole symbols: 0 of 3" in printed
    assert "whole windows in all: 5" in printed
    bad = np.r_[t[:3], t[2], t[3:]]
    pl.DataFrame({"open_time": bad, "close": np.ones(len(bad))}).write_parquet(data / "CUSDT.parquet")
    with pytest.raises(ValueError, match="strictly increasing"):
        sp.report(sorted(data.glob("*.parquet")), sp.PERIOD, W)
    with pytest.raises(SystemExit, match="no parquet"):
        sp.main(["windows", str(tmp_path / "none"), "--out", str(out)])
