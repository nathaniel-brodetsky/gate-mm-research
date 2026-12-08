# The full Gate order book (plan)

Opened 2026-12-08. Each step is registered here before it runs.

## Why

The order-book track ([orderbook-plan.md](orderbook-plan.md)) read Binance's bookDepth series: ten
cumulative bands of 1% to 5%, a snapshot every 30 seconds, no price levels. On such a smooth curve the
book's walls and holes do not show, and those are what topology describes. Its null is about that series,
not about the book.

Gate's own archive holds the full book of its USDT perpetuals: an hourly snapshot of every level and every
change after it in 100 ms steps (`orderbooks`), and a snapshot of the 10 best levels of each side about
once a second (`orderbooks_slice`); the formats were verified in the stage 1 audit
([stage1-data-audit.md](stage1-data-audit.md), section 4). Probes on 2026-12-08 replayed the first hour of
a month and compared it with the slices of that hour:

- BTC_USDT, 2021-08 to 2024-10 (13 months probed): the 10 best prices of each side agree in 99.8–100% of
  slices and the sizes at levels 2–10 in 99.9–100%; the best size agrees in 98.5–99.6%. One hour,
  2023-03-01 00:00, lost 12,103 updates (two id gaps) and its book crossed in 27% of slices after them.
- BTC_USDT from 2024-11 (2024-11, 2025-03, 2025-09) and ETH_USDT in 2024-11: the best prices agree but the
  best sizes only grow, never shrink, against the slices (agreement 1.5–15.8%), and stale levels stay in
  the top 10. ETH_USDT agrees in 2022-03.

The usable archive therefore ends between 2024-10-01 and 2024-11-01.

## Data and periods

`futures_usdt`, BTC_USDT and ETH_USDT. Neither is in the U-001 or U-002 universes, and the window lies
before the periods of D-003.

- **Window**: 2021-08-01 to 2024-10-31 (UTC), cut earlier by the break that step 1 finds.
- **Development**: 2021-08-01 to 2023-08-31.
- **Held-out test**: 2023-09-01 to the end of the window. No feature or target of these months is
  computed, plotted or summarised before a hypothesis is registered. Step 1 reads their books for
  integrity only. Before this plan, the first hour of 2023-11, 2024-03, 2024-07, 2024-08, 2024-09 and
  2024-10 of BTC_USDT was replayed in the probes above, for integrity only.

## Step 1: a quality survey (registered 2026-12-08)

Module `mmlab.orderbook.gate_survey`, seed 20261225. For every day of the window one hour is drawn, the same
for both markets; a day's hour depends on the seed and the day alone. For each market and drawn hour the
hourly `orderbooks` file is replayed with `gate_replay.replay` and checked:

- **clean**: no id break, crossed batch, negative level, step back in time or late snapshot row;
- **complete**: the last row comes at least 50 minutes after the snapshot;
- **slices**: at each `orderbooks_slice` snapshot, after the 100 ms batch that covers its update id, the
  10 best prices of each side and the best size of each side are compared with the replayed book.

**An hour is good** if it is clean and complete and in at least 95% of its slices the 10 best prices of
each side and the best size of each side agree. Reported besides, not in the rule: whether the next hour
chains to this one (its snapshot has the last covered id and equals the replayed book level by level),
the share of slices whose 10 levels agree in price and size, and the counts behind each check.

Outputs: `results/gatebook/survey.csv` (one row per market and hour) and `results/gatebook/survey.json`
(good, missing and chained hours by market, period and month, and the first run of 5 consecutive bad
drawn days with the last good day before it). Files are deleted as the survey goes; it reads no trade,
label or feature.

**Reading, fixed now.** The window of later steps ends at the last good drawn day before the first run of
5 consecutive bad drawn days, if that comes before 2024-10-31. A market stays in if at least 80% of its
drawn development hours are good. Later steps use good hours only, and the survey's monthly shares say how
many hours a later step should expect to lose.

    python -m mmlab.orderbook.gate_survey --markets BTC_USDT,ETH_USDT --root data/raw/gate \
        --out results/gatebook/survey.csv --summary results/gatebook/survey.json --workers 6

**Amendment, 2026-12-08, before any result.** The trial run of the registered code (2 days, both markets)
found two faults in the code, not in the data. It compared each slice after the whole 100 ms batch that
holds its update id, so a slice taken inside a batch could not agree: all 4 trial hours chained to the next
hour yet came out bad. And one slice file held a line that is not JSON, which stopped the full run. Now each
slice is compared at its own update id, after every update up to it and before the next; lines that are not
a slice are skipped and counted (`slice_bad_lines`); an hour that cannot be read is recorded with
`status = error` and the reason, and the survey goes on. The rule, the window and the periods are unchanged;
no survey result was kept.

### Step 1 result (run 2026-12-08, 08cf7e4)

1,188 drawn hours for each market.

| Drawn hours | BTC_USDT | ETH_USDT |
|---|---|---|
| Good in development (2021-08 to 2023-08) | 660 of 761 (86.7%) | 656 of 761 (86.2%) |
| Good in the held-out months up to 2024-10-11 | 401 of 407 (98.5%) | 401 of 407 (98.5%) |
| Good from 2024-10-12 | 0 of 20 | 2 of 20 |
| Files missing | 43 | 43 |
| Lost updates (id breaks) | 55 | 57 |

A drawn hour is bad for one of three reasons.

- **Missing files**: 43 drawn days for each market, the same days for both: 2 in 2021-09, 12 in 2021-11,
  1 in 2021-12, 2 in 2022-05, 3 in 2022-11, 22 in 2023-01 and 1 in 2023-02.
- **Lost updates**: id breaks in 55 BTC and 57 ETH hours, nearly all from 2022-08 to 2023-05; after them
  the replayed book disagrees with the slices or crosses. They are found hour by hour and left out.
- **From 2024-10-12**: the files are clean, have no id break and chain to the next hour (19 of 20 drawn
  hours for each market), yet the replayed book disagrees with the exchange's top-10 slices, first in the
  prices and then in the best sizes, which only grow. The stream agrees with itself and not with the
  slices; which of the two shows the true book we do not know. No drawn BTC hour from 2024-10-12 is good,
  and 2 of 20 ETH hours are.

One hour, BTC_USDT 2022-11-02 00:00, failed for a fault of the code: it was also the next hour of the
2022-11-01 draw, and the worker done with that draw deleted the shared file while this one read it. It is
recorded as an error and left out; the dataset step keeps each worker's files apart.

**Amendment of the window rule, made after the result.** The registered reading ends the window at the
last good drawn day before the first run of 5 consecutive bad drawn days. That run starts on 2021-11-24 for
both markets, in the 12 missing days of late November 2021: applied as written, it would end the window on
2021-11-23, four months in. The rule was meant to find where the archive stops being usable and mistook
missing files, which later steps skip hour by hour, for that; counting only hours whose files exist, its
first run still falls among BTC's lost updates of 2022-11. The archive stops being usable where the third
kind of bad hour begins, so **the window ends on 2024-10-11**, the last of 11 days in October 2024 on which
every drawn hour of both markets is good. No rule about features, targets or tests changes, and none has
been computed.

- **Both markets stay**: 86.7% and 86.2% of their drawn development hours are good, above the 80% of the
  rule.
- **Held-out test**: 2023-09-01 to 2024-10-11.
- **Losses to expect**: about 13% of development hours and 1.5% of held-out hours, by the drawn sample.

## Later steps (outline; each registered on its own before it runs)

- **Step 2, the dataset**: every good hour of the window, replayed and reduced to the book once a second
  (the levels within a fixed distance of the mid, in ticks) with the trades of that second; raw files
  deleted as it goes.
- **Step 3, the test**: a target that matters to a maker over seconds to a minute (the move of the mid,
  the fill of a resting order at the best level), strong baselines of the book and the order flow
  (spread, imbalance at the first levels, order-flow imbalance over several horizons, recent volatility),
  and topology of the book's shape against them, walk-forward in development; the held-out test only for a
  registered hypothesis.
