from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from _gate_synth import SynthMarket, write_gz
from mmlab.data_ingestion.gate_orderbook_file import iter_orderbook_file, parse_line
from mmlab.orderbook import gate_survey as gs
from mmlab.orderbook.gate_replay import ReplayReport, replay
from mmlab.orderbook.l2 import L2Book

H0 = datetime(2022, 3, 5, 12, tzinfo=UTC)


def slices_from(path: Path, every: int = 7) -> list[str]:
    """Slices in Gate's JSON form, taken from the true book after every `every`-th batch."""
    out: list[str] = []
    k = [0]

    def on_batch(ts: int, book: L2Book, rep: ReplayReport) -> None:
        k[0] += 1
        if k[0] % every == 0:
            side = {s: [{"p": f"{p:f}", "s": str(q)} for p, q in book.levels(s, 10)] for s in ("ask", "bid")}
            out.append(
                json.dumps(
                    {
                        "id": rep.last_covered_id,
                        "current": ts / 1e6,
                        "update": ts / 1e6,
                        "asks": side["ask"],
                        "bids": side["bid"],
                    }
                )
            )

    replay(iter_orderbook_file(path, "futures"), on_batch=on_batch)
    return out


def archive(
    tmp: Path, market: str, rows_h: list[str], rows_next: list[str], slices: list[str], h: datetime
) -> str:
    """Lay the three files out as the archive does; return a file:// base URL."""
    nxt = h + timedelta(hours=1)
    ym, nym = h.strftime("%Y%m"), nxt.strftime("%Y%m")
    for d in (tmp / "futures_usdt" / "orderbooks" / ym, tmp / "futures_usdt" / "orderbooks" / nym):
        d.mkdir(parents=True, exist_ok=True)
    write_gz(tmp / "futures_usdt" / "orderbooks" / ym / f"{market}-{h:%Y%m%d%H}.csv.gz", rows_h)
    write_gz(tmp / "futures_usdt" / "orderbooks" / nym / f"{market}-{nxt:%Y%m%d%H}.csv.gz", rows_next)
    sp = tmp / "futures_usdt" / "orderbooks_slice" / ym / f"{market}-{h:%Y%m%d%H}.gz"
    sp.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(sp, "wt") as fh:
        fh.write("\n".join(slices) + "\n")
    return "file://" + str(tmp)


def test_sample_hours() -> None:
    hs = gs.sample_hours()
    assert hs[0].date() == gs.START.date()
    assert hs[-1] < gs.END
    days = [h.date() for h in hs]
    assert len(days) == len(set(days)) == (gs.END - gs.START).days
    assert hs == gs.sample_hours()
    part = gs.sample_hours(datetime(2022, 3, 1, tzinfo=UTC), datetime(2022, 3, 4, tzinfo=UTC))
    assert part == [h for h in hs if datetime(2022, 3, 1, tzinfo=UTC) <= h < datetime(2022, 3, 4, tzinfo=UTC)]
    assert len({h.hour for h in hs}) == 24
    with pytest.raises(ValueError, match="reads only"):
        gs.sample_hours(gs.START - timedelta(days=1), gs.END)
    with pytest.raises(ValueError, match="reads only"):
        gs.sample_hours(gs.START, gs.END + timedelta(hours=1))


def test_clean_hour_is_good(tmp_path: Path) -> None:
    m = SynthMarket("futures", seed=3)
    t0 = int(H0.timestamp())
    rows = m.hour(t0)
    nxt = m.hour(t0 + 3600)
    src = write_gz(tmp_path / "h.csv.gz", rows)
    base = archive(tmp_path / "srv", "BTC_USDT", rows, nxt, slices_from(src), H0)
    r = gs.survey_hour(("BTC_USDT", f"{H0:%Y-%m-%dT%H}", str(tmp_path / "cache"), base, False))
    assert r["status"] == "clean"
    assert r["chain"] == "ok"
    assert r["compared"] > 100
    assert r["prices_agree"] == r["best_size_agree"] == r["levels_agree"] == 1.0
    assert r["good"]
    assert r["period"] == "development"
    assert not list((tmp_path / "cache").rglob("*.gz"))  # files deleted after use


def test_takes_that_remove_too_little_are_caught(tmp_path: Path) -> None:
    m = SynthMarket("futures", seed=4)
    t0 = int(H0.timestamp())
    rows = m.hour(t0)
    nxt = m.hour(t0 + 3600)
    src = write_gz(tmp_path / "h.csv.gz", rows)
    slices = slices_from(src)
    shrunk = []
    for i, line in enumerate(rows):  # the file loses half of every other take, as fills that go unrecorded
        f = line.split(",")
        if f[1] == "take" and i % 2 == 0:
            f[3] = str(round(float(f[3]) / 2, 1))
        shrunk.append(",".join(f))
    base = archive(tmp_path / "srv", "BTC_USDT", shrunk, nxt, slices, H0)
    r = gs.survey_hour(("BTC_USDT", f"{H0:%Y-%m-%dT%H}", str(tmp_path / "cache"), base, True))
    assert r["id_breaks"] == 0  # ids are intact; stale levels may cross the book
    assert r["chain"] == "broken"
    assert r["best_size_agree"] < 0.95
    assert not r["good"]
    assert list((tmp_path / "cache").rglob("*.gz"))  # --keep keeps them


def test_refuses_hours_outside_the_window(tmp_path: Path) -> None:
    for h in ("2021-07-31T23", "2024-11-01T00", "2025-01-01T00"):
        with pytest.raises(ValueError, match="outside the survey window"):
            gs.survey_hour(("BTC_USDT", h, str(tmp_path), "file:///nonexistent", False))
    assert gs.sample_hours()[-1] + timedelta(hours=1) <= gs.END


def row(market: str, hour: str, good: bool, period: str = "development") -> dict[str, object]:
    return {"market": market, "hour": hour, "period": period, "status": "clean", "chain": "ok", "good": good}


def test_summary_finds_the_break() -> None:
    days = [datetime(2024, 9, 1, tzinfo=UTC) + timedelta(days=i) for i in range(60)]
    rows = [
        row(
            "BTC_USDT",
            f"{d:%Y-%m-%dT%H}",
            d < datetime(2024, 10, 10, tzinfo=UTC) or d.day % 7 == 0,
            "holdout",
        )
        for d in days
    ]
    s = gs.summary(rows)["markets"]["BTC_USDT"]
    assert s["last_good_before_first_bad_run"] == "2024-10-14T00"
    assert s["first_bad_run_start"] == "2024-10-15T00"
    assert s["months"]["2024-09"]["good"] == 30
    assert s["good_by_period"]["holdout"][1] == 60


def slices_at_every_update(rows: list[str], every: int = 5) -> list[str]:
    """Slices of the true book after single updates, most of them inside a 100 ms batch."""
    book = L2Book()
    out: list[str] = []
    for k, r in enumerate(rows):
        ev = parse_line(r.split(","), "futures")
        if ev.action == "set":
            book.set_level(ev.side, ev.price, ev.qty)
            continue
        book.apply_delta(ev.side, ev.price, ev.qty if ev.action == "make" else -ev.qty)
        if k % every == 0:
            side = {x: [{"p": f"{p:f}", "s": str(q)} for p, q in book.levels(x, 10)] for x in ("ask", "bid")}
            out.append(
                json.dumps({"id": ev.update_id + ev.merged - 1, "asks": side["ask"], "bids": side["bid"]})
            )
    return out


def test_slices_inside_a_batch_agree(tmp_path: Path) -> None:
    m = SynthMarket("futures", seed=5)
    t0 = int(H0.timestamp())
    rows = m.hour(t0)
    nxt = m.hour(t0 + 3600)
    slices = slices_at_every_update(rows)
    base = archive(tmp_path / "srv", "BTC_USDT", rows, nxt, slices, H0)
    r = gs.survey_hour(("BTC_USDT", f"{H0:%Y-%m-%dT%H}", str(tmp_path / "cache"), base, False))
    assert r["compared"] == len(slices)
    assert r["levels_agree"] == 1.0
    assert r["good"]


def test_bad_slice_lines_are_skipped(tmp_path: Path) -> None:
    m = SynthMarket("futures", seed=6)
    t0 = int(H0.timestamp())
    rows = m.hour(t0)
    nxt = m.hour(t0 + 3600)
    src = write_gz(tmp_path / "h.csv.gz", rows)
    slices = slices_from(src)
    slices[3:3] = ["", "not json", '{"no": "id"}', "null"]
    base = archive(tmp_path / "srv", "BTC_USDT", rows, nxt, slices, H0)
    r = gs.survey_hour(("BTC_USDT", f"{H0:%Y-%m-%dT%H}", str(tmp_path / "cache"), base, False))
    assert r["slice_bad_lines"] == 3
    assert r["good"]


def test_an_unreadable_hour_is_recorded_not_raised(tmp_path: Path) -> None:
    m = SynthMarket("futures", seed=7)
    t0 = int(H0.timestamp())
    rows = m.hour(t0)
    nxt = m.hour(t0 + 3600)
    src = write_gz(tmp_path / "h.csv.gz", rows)
    slices = slices_from(src)
    broken = [*rows[:100], "1646481700.1,make", *rows[100:]]
    base = archive(tmp_path / "srv", "BTC_USDT", broken, nxt, slices, H0)
    r = gs.survey_hour(("BTC_USDT", f"{H0:%Y-%m-%dT%H}", str(tmp_path / "cache"), base, False))
    assert r["status"] == "error"
    assert "ValueError" in r["error"]
    assert not r["good"]
    assert not list((tmp_path / "cache").rglob("*.gz"))
    assert gs.summary([r])["markets"]["BTC_USDT"]["errors"] == 1


def test_probe_hours() -> None:
    hs = gs.probe_hours()
    assert len(hs) == 39
    assert hs[0] == datetime(2021, 8, 1, tzinfo=UTC)
    assert hs[-1] == datetime(2024, 10, 1, tzinfo=UTC)
    assert all(h.day == 1 and h.hour == 0 for h in hs)
    assert gs.probe_hours(datetime(2022, 3, 2, tzinfo=UTC), datetime(2022, 6, 1, tzinfo=UTC)) == [
        datetime(2022, 4, 1, tzinfo=UTC),
        datetime(2022, 5, 1, tzinfo=UTC),
    ]
    with pytest.raises(ValueError, match="reads only"):
        gs.probe_hours(gs.START, gs.END + timedelta(days=1))


def test_probe_summary_applies_the_entry_rule() -> None:
    def row(market: str, month: str, good: bool, status: str = "clean") -> dict[str, object]:
        return {"market": market, "hour": f"{month}-01T00", "good": good, "status": status, "chain": "ok"}

    months = [f"2022-{m:02d}" for m in range(1, 11)]
    rows = [row("ADA_USDT", m, m not in ("2022-01", "2022-05")) for m in months]  # 8 of 10 good
    rows += [row("EOS_USDT", m, m >= "2022-04", "clean" if m >= "2022-04" else "missing") for m in months]
    res = gs.probe_summary(rows)
    ada, eos = res["markets"]["ADA_USDT"], res["markets"]["EOS_USDT"]
    assert ada["share_good"] == 0.8
    assert ada["enters"]
    assert ada["first_good_month"] == "2022-02"
    assert ada["bad_months"] == ["2022-01", "2022-05"]
    assert eos["missing"] == 3
    assert not eos["enters"]
    assert res["enter"] == ["ADA_USDT"]
    assert set(gs.STEP8).isdisjoint({"BTC_USDT", "ETH_USDT"})
    assert len(gs.STEP8) == 9


def test_probe_command_line(tmp_path: Path) -> None:
    h = datetime(2022, 3, 1, 0, tzinfo=UTC)
    m = SynthMarket("futures", seed=8)
    t0 = int(h.timestamp())
    rows = m.hour(t0)
    nxt = m.hour(t0 + 3600)
    src = write_gz(tmp_path / "h.csv.gz", rows)
    base = archive(tmp_path / "srv", "ADA_USDT", rows, nxt, slices_from(src), h)
    out, summ = tmp_path / "probe.csv", tmp_path / "probe.json"
    argv = ["--probe", "--markets", "ADA_USDT", "--root", str(tmp_path / "cache"), "--out", str(out)]
    argv += ["--summary", str(summ), "--base", base, "--start", "2022-03-01", "--end", "2022-04-01"]
    assert gs.main(argv) == 0
    res = json.loads(summ.read_text())
    assert res["markets"]["ADA_USDT"]["hours"] == 1
    assert res["enter"] == ["ADA_USDT"]
    assert out.read_text().count("\n") == 2  # header and one hour
