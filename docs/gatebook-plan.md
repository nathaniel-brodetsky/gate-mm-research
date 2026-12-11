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

## Step 2: the development dataset (registered 2026-12-08)

Targets and horizons were chosen on 2026-12-08: the move of the mid, the fill of a resting order at the
best price and a jump in volatility or spread, at 10 s, 60 s, 5 min, 1 h, 4 h and 1 day; six drawn hours a
day.

Module `mmlab.orderbook.gate_dataset`, seed 20261226. It reads development months only, 2021-08-01 to
2023-08-31: no book of the held-out months and no label whose horizon reaches 2023-09-01.

- **Hours**: six distinct hours a UTC day for each day of development, the same for both markets; a day's
  hours depend on the seed and the day alone. Each hour of each market is replayed once and checked against
  its slices by the rule of step 1; only good hours give rows. Each hour's files sit in a folder of their
  own and are deleted after it.
- **Decisions**: every whole minute from hh:06 to hh:54 (49 an hour), so that 300 s of history and a 300 s
  horizon lie inside the hour. The book of a decision is the book just before the first update at or after
  its time.
- **Baselines (21)**: the spread in bps of the mid; the imbalance (bid − ask)/(bid + ask) of the sizes at
  the 1, 5 and 10 best levels; the log size within 20 bps of the mid on each side; the order-flow imbalance
  at the best level (Cont, Kukanov and Stoikov) over 10, 60 and 300 s, over the mean best size of the
  window; the log change of the mid over 10, 60 and 300 s; its realised volatility from 1-second changes
  over 60 and 300 s; the hour of day as sine and cosine; and from Binance's 5-minute bars of the same coin
  (`data/processed/B001_5m`), the log return over 1, 4 and 24 hours and the realised volatility over 1 and
  24 hours.
- **Topology (29)**: (i) the profile of each side, the share of its size within 20 bps of the mid in bins of
  0.5 bps, read by the 0-dimensional persistence of its superlevel sets (walls) and sublevel sets (holes),
  each as total, longest bar, bars over 0.02 and entropy (16); (ii) the cloud of levels within 20 bps, a
  point per level (signed distance from the mid in bps, log10 size), both coordinates standardised: H0 and
  H1 of its alpha complex as H0 total and longest and H1 total, longest, count and entropy (6); (iii) the
  cloud of the top of the book over the last 300 s, a point a second (1-second change of the mid, spread,
  imbalance at the best level), each coordinate standardised: H0 and H1 as in the order-book track (7).
- **Labels (21)**, none where the horizon is not covered:
  - `dir_H`: the mid at t + H against the mid at t, 0 lower, 1 equal, 2 higher; from the replayed book for
    H = 10, 60, 300 s and from Binance's 5-minute closes for H = 1, 4, 24 h;
  - `fill_bid_H`, `fill_ask_H`, H = 10, 60, 300 s: an order resting at the best price at t would have
    filled, that is, the other side reached its price within H, which the book allows only once that level
    is gone; at an hour or more nearly every such order fills, so these horizons are left out;
  - `vol_H`: the range of the mid over (t, t + H] is more than twice its range over (t − H, t]; from the
    book up to 300 s and from Binance's 5-minute highs and lows for 1, 4 and 24 h;
  - `spread_H`, H = 10, 60, 300 s: the widest spread over (t, t + H] is more than twice the mean spread of
    the 300 s before t.
- **Outputs**: `data/interim/gatebook/dev.parquet` (rows, not committed), `results/gatebook/dataset.json`
  (hours drawn, good, missing and failed, rows, and the rows and mean of each label by market) and
  `results/gatebook/dataset_hours.csv` (the checks of every drawn hour).

The long horizons rest on Binance's prices, not Gate's; at an hour or more the two venues move together far
more closely than the moves being forecast. With one day ahead the development months hold about 760
independent days a market, so those cells will have little power, and step 3 reports what each could
detect.

Unit tests check the parts on known cases: the walls and holes of a short profile, the profile's bins, the
labels of a replayed synthetic hour against a plain replay, no rows from a bad hour, the long-horizon
columns against a direct count with a missing bar and the held-out boundary, and a build end to end.

    python -m mmlab.orderbook.gate_dataset --markets BTC_USDT,ETH_USDT --root data/raw/gate_dataset \
        --binance data/processed/B001_5m --out data/interim/gatebook/dev.parquet \
        --summary results/gatebook/dataset.json --quality results/gatebook/dataset_hours.csv --workers 16

### Step 2 result (run 2026-12-08, 56070d7)

| | BTC_USDT | ETH_USDT |
|---|---|---|
| Drawn hours | 4,566 | 4,566 |
| Good | 3,883 (85.0%) | 3,981 (87.2%) |
| Files missing | 248 | 248 |
| Failed to read | 0 | 0 |
| Rows | 190,267 | 195,069 |

The labels at 1 hour, 4 hours and 1 day lose 49 to 294 rows a market, where a 5-minute bar is missing or
the horizon reaches 2023-09-01. Means of the labels over both markets: an order at the best price fills
within 10 s in 32–40% of rows, within 60 s in 60–67% and within 5 minutes in 81–85%; a jump in volatility
comes in 12–33% of rows; a jump in the spread in 20–25% within 10 s, 49–60% within 60 s and 81–89% within
5 minutes. At 5 minutes the spread nearly always doubles at some moment, so that cell carries little
information; it stays as defined. The move of the mid is balanced: the mean class is close to 1 at every
horizon.

## Step 3: the development test (registered 2026-12-09)

Module `mmlab.orderbook.gate_test`, seed 20261227, on the rows of step 2 (both markets pooled, with a column
for the market). It reads no held-out month.

- **Cells**: the 21 labels of step 2: the move of the mid at 10 s, 60 s, 5 min, 1 h, 4 h and 1 day; the
  fill at the best bid and at the best ask at 10 s, 60 s and 5 min; the jump in volatility at the six
  horizons; the jump in the spread at 10 s, 60 s and 5 min.
- **Columns**: 22 baselines (the 21 of step 2 and the market) and the 29 topological features. A row that
  lacks any of them, or the cell's label, is left out of the cell.
- **Walk-forward** by calendar quarter, 2022-Q1 to 2023-Q3 (ending 2023-08-31). Each quarter is forecast by
  a model fitted on the rows whose label horizon ends before the quarter starts: multinomial ridge logistic
  regression on standardised columns (3 classes for the move of the mid, 2 otherwise), its penalty (0.001
  to 10) chosen on the last fifth of the training rows, fitted on the rows whose labels end before them.
- **Gain**: mean log-loss gain of baselines plus topology over baselines; interval from 2,000 resamples of
  whole UTC days at 1 − 0.05/21.
- **Candidate**: a gain of at least 0.005 nats with the interval above zero, and a model with topology
  whose log loss is below a constant forecast of the training class shares.
- **Reported, not deciding**: topology alone against the baselines; the gain of each group added alone to
  the baselines (profile 16, alpha 6, top of the book 7); the gain by quarter and by market; the AUC of the
  binary cells; the smallest gain each cell could detect with 80% power.
- **Reading, fixed now**: with no candidate, the topology of the book's shape adds nothing to plain
  statistics of the book, the flow and the price for any of these targets, and the track closes with the
  held-out months unread. A candidate becomes a hypothesis with its model fixed, tested once on the
  held-out months (2023-09-01 to 2024-10-11) after their dataset is registered and built.

Unit tests check the quarters and horizons, that a signal planted in one group of topological features is
found and credited to it for a binary and a three-class label, that none is found where none was planted,
and that labels a day long are kept out of training until they end.

    python -m mmlab.orderbook.gate_test --data data/interim/gatebook/dev.parquet \
        --out results/gatebook/test.json --workers 6

### Step 3 result (run 2026-12-09, 70fbe62)

The test quarters hold 304,976 rows at the short horizons and 304,388 to 304,878 at an hour or more. For the
1-day move only quarters whose training rows hold all three classes are forecast, as a close equal to the
close a day earlier is rare: 156,947 rows.

| Cell | Gain, nats (interval at 1 − 0.05/21) | Detectable | Top of the book alone | Profile alone | Alpha alone |
|---|---|---|---|---|---|
| dir_10 | +0.0094 (+0.0080, +0.0111) | 0.0020 | +0.0082 | +0.0024 | −0.0013 |
| fill_bid_10 | +0.0085 (+0.0070, +0.0101) | 0.0020 | +0.0092 | −0.0000 | −0.0006 |
| fill_ask_10 | +0.0081 (+0.0064, +0.0100) | 0.0023 | +0.0090 | −0.0002 | −0.0008 |
| vol_10 | +0.0063 (+0.0045, +0.0084) | 0.0025 | +0.0079 | −0.0015 | −0.0001 |
| spread_10 | +0.0072 (+0.0046, +0.0097) | 0.0033 | +0.0075 | −0.0009 | −0.0037 |
| dir_60 | +0.0077 (+0.0060, +0.0098) | 0.0025 | +0.0074 | +0.0007 | −0.0004 |
| fill_bid_60 | +0.0100 (+0.0080, +0.0122) | 0.0027 | +0.0098 | +0.0002 | −0.0007 |
| fill_ask_60 | +0.0098 (+0.0079, +0.0120) | 0.0027 | +0.0100 | −0.0002 | −0.0010 |
| vol_60 | +0.0005 (−0.0003, +0.0013) | 0.0010 | +0.0005 | +0.0000 | −0.0004 |
| spread_60 | +0.0053 (+0.0011, +0.0094) | 0.0052 | +0.0087 | −0.0092 | −0.0036 |
| dir_300 | +0.0018 (−0.0001, +0.0043) | 0.0028 | +0.0066 | +0.0001 | −0.0038 |
| fill_bid_300 | +0.0051 (+0.0033, +0.0072) | 0.0025 | +0.0056 | +0.0002 | −0.0007 |
| fill_ask_300 | +0.0057 (+0.0035, +0.0084) | 0.0031 | +0.0064 | −0.0003 | −0.0006 |
| vol_300 | +0.0086 (+0.0069, +0.0109) | 0.0026 | +0.0083 | +0.0002 | −0.0004 |
| spread_300 | +0.0066 (+0.0024, +0.0111) | 0.0056 | +0.0152 | −0.0004 | +0.0042 |
| dir_3600 | −0.0011 (−0.0025, +0.0003) | 0.0018 | −0.0000 | −0.0006 | −0.0006 |
| vol_3600 | −0.0009 (−0.0022, +0.0005) | 0.0018 | −0.0005 | −0.0002 | −0.0003 |
| dir_14400 | −0.0002 (−0.0010, +0.0005) | 0.0010 | −0.0001 | +0.0001 | −0.0002 |
| vol_14400 | −0.0013 (−0.0043, +0.0012) | 0.0035 | −0.0007 | +0.0009 | −0.0005 |
| dir_86400 | −0.0016 (−0.0039, +0.0007) | 0.0029 | −0.0004 | −0.0001 | −0.0007 |
| vol_86400 | −0.0090 (−0.0153, −0.0023) | 0.0083 | −0.0004 | −0.0066 | −0.0047 |

- **13 candidates**, all at 5 minutes or less: the move of the mid at 10 and 60 s, the fill at both sides at
  10 s, 60 s and 5 min, the jump in volatility at 10 s and 5 min and the jump in the spread at all three.
  Each gains in both markets.
- **Nothing at an hour or more**, and the 1-day jump in volatility is forecast worse (interval below zero).
- **Where the gain is**: almost all of it comes from the cloud of the last five minutes of the top of the
  book. The shape of the book itself, its profile's walls and holes and the alpha complex of its levels,
  adds nothing. Topology alone is worse than the baselines in every candidate cell but `vol_10`.

**Amendment before the held-out test.** The registered reading sends a candidate to the held-out months.
But the baselines hold no plain statistic of the three series the top-of-book cloud is made of (how often
the mid moved, how the spread and the imbalance varied over the five minutes), and in every earlier track
topology turned out to stand for such a statistic. The held-out months can be read once. Before they are,
step 4 tests the 13 candidates against baselines that include those statistics, on development rows only.

The test took 2 h 41 min with six workers on a machine with 15 GB of memory; step 4 uses three.

## Step 4: the twin check (registered 2026-12-09)

The top-of-book cloud of step 2 is the last 300 seconds of three series: the one-second change of the log
mid, the spread in basis points of the mid and the imbalance at the best level. Its seven features are
persistence summaries of that cloud. Step 4 asks whether they add anything once the baselines also hold
plain statistics of the same three series over the same 300 seconds. It reads no held-out month.

**Data.** The drawn hours of step 2 are built again with 14 more columns (`--twin`), into
data/interim/gatebook/dev_twin.parquet. Over the seconds s − 300 to s − 1 before the decision second s:

- `tw_moves`: the share of one-second steps in which the mid changed; `tw_r_absmax`: the largest absolute
  one-second change of the log mid, in basis points; `tw_r_ac1`: the lag-1 autocorrelation of those
  changes (0 when they are all equal).
- `tw_sp_mean`, `tw_sp_std`, `tw_sp_max`: the mean, standard deviation and maximum of the spread;
  `tw_sp_wide`: the share of seconds with the spread above its minimum over the window; `tw_sp_last`: the
  last second's spread minus the mean.
- `tw_im_mean`, `tw_im_std`, `tw_im_ac1`: the mean, standard deviation and lag-1 autocorrelation of the
  imbalance; `tw_im_flips`: the share of steps in which its sign changes.
- `tw_quotes`: the share of steps in which the best bid, the best ask or a size at either changed;
  `tw_ofi_abs`: the mean absolute order-flow imbalance a second at the best level over the mean size at
  the best level.

The other columns must come out as in step 2 (`--same-as data/interim/gatebook/dev.parquet`): on every row
both builds hold, no value may differ by more than 1e-9 and no value may be finite in one and missing in
the other, and at most 1% of either build's rows may be missing from the other (an hour lost to the
network). If the rebuild fails this, the test is not run and the difference is recorded first.

**Test.** `python -m mmlab.orderbook.gate_test --twin`, seed 20261228, otherwise as in step 3:

- **Cells**: the 13 candidates of step 3 only: dir_10, fill_bid_10, fill_ask_10, vol_10, spread_10,
  dir_60, fill_bid_60, fill_ask_60, spread_60, fill_bid_300, fill_ask_300, vol_300, spread_300.
- **Columns**: 36 baselines (the 22 of step 3 and the 14 statistics) and the same 29 topological features.
- **Gain**: mean log-loss gain of baselines plus topology over the 36 baselines; interval from 2,000
  resamples of whole UTC days at 1 − 0.05/13.
- **Candidate**: as in step 3, a gain of at least 0.005 nats with the interval above zero, and a log loss
  below the constant forecast.
- **Reported, not deciding**: what the 14 statistics add to the 22 baselines of step 3; topology alone; the
  gain of each group added alone; the gain by quarter and by market; the AUC of the binary cells; the
  smallest detectable gain.
- **Reading, fixed now**: a cell that is still a candidate becomes a hypothesis with its model fixed (36
  baselines plus topology), tested once on the held-out months (2023-09-01 to 2024-10-11) after their
  dataset is registered and built. With no candidate left, the gain of step 3 came from plain statistics
  of the top of the book that topology stood for: the topology of the book adds nothing for these targets
  on development rows, and the track closes with the held-out months unread. What the 14 statistics add on
  their own is reported but tests nothing: it was not registered before step 3 was seen.

Unit tests check the statistics on a hand-made window, that a rebuild with them keeps every other column of
the row, that the comparison of two builds finds a changed value, and that a topological column that only
repeats a plain statistic looks useful against the step-3 baselines and adds nothing against the new ones.

    python -m mmlab.orderbook.gate_dataset --markets BTC_USDT,ETH_USDT --root data/raw/gate_dataset \
        --binance data/processed/B001_5m --out data/interim/gatebook/dev_twin.parquet \
        --summary results/gatebook/dataset_twin.json --quality results/gatebook/dataset_twin_hours.csv \
        --workers 16 --twin --same-as data/interim/gatebook/dev.parquet
    python -m mmlab.orderbook.gate_test --twin --data data/interim/gatebook/dev_twin.parquet \
        --out results/gatebook/test_twin.json --workers 3

### Step 4 result (run 2026-12-09, 5c5e138)

**The rebuild is the same.** On all 385,336 rows, the 71 columns of step 2 come out with no difference
and no missing value moved (`results/gatebook/dataset_twin.json`). The rebuild took 5 h 02 min with 16
workers, the test 3 h 08 min with three.

Gain of the 29 topological features over the 36 baselines, with the interval at 1 − 0.05/13. The fourth
column is what the 14 plain statistics add to the 22 baselines of step 3 (reported, tests nothing); the
last three are each group of topological features added alone to the 36 baselines.

| Cell | Gain, nats (interval) | Detectable | Statistics over step 3's baselines | Top of the book alone | Profile alone | Alpha alone |
|---|---|---|---|---|---|---|
| dir_10 | +0.0022 (+0.0015, +0.0030) | 0.0010 | +0.0218 | +0.0015 | +0.0015 | −0.0009 |
| fill_bid_10 | +0.0019 (+0.0011, +0.0027) | 0.0010 | +0.0198 | +0.0022 | +0.0001 | −0.0008 |
| fill_ask_10 | +0.0017 (+0.0011, +0.0023) | 0.0008 | +0.0225 | +0.0018 | +0.0006 | −0.0009 |
| vol_10 | −0.0001 (−0.0010, +0.0009) | 0.0013 | +0.0098 | +0.0022 | −0.0014 | −0.0002 |
| spread_10 | +0.0037 (+0.0020, +0.0055) | 0.0023 | +0.0136 | +0.0031 | +0.0014 | +0.0003 |
| dir_60 | +0.0013 (+0.0006, +0.0019) | 0.0009 | +0.0102 | +0.0021 | +0.0004 | −0.0015 |
| fill_bid_60 | +0.0017 (+0.0009, +0.0024) | 0.0010 | +0.0155 | +0.0024 | +0.0003 | −0.0015 |
| fill_ask_60 | +0.0015 (+0.0009, +0.0022) | 0.0008 | +0.0179 | +0.0023 | +0.0002 | −0.0015 |
| **spread_60** | **+0.0054 (+0.0023, +0.0086)** | 0.0040 | +0.0141 | +0.0043 | +0.0029 | +0.0007 |
| fill_bid_300 | +0.0011 (+0.0006, +0.0016) | 0.0007 | +0.0077 | +0.0013 | +0.0001 | −0.0015 |
| fill_ask_300 | +0.0007 (+0.0003, +0.0012) | 0.0006 | +0.0092 | +0.0014 | −0.0003 | −0.0010 |
| vol_300 | +0.0034 (+0.0023, +0.0046) | 0.0015 | +0.0140 | +0.0023 | +0.0007 | +0.0006 |
| spread_300 | −0.0074 (−0.0115, −0.0028) | 0.0057 | +0.0169 | +0.0028 | −0.0003 | −0.0148 |

- **Most of step 3's gain was plain statistics.** The 14 statistics alone add 0.008 to 0.022 nats to the
  baselines of step 3, two to three times what topology added there. Against baselines that hold them,
  topology still lowers the loss with the interval above zero in 10 cells besides `spread_60`, but by
  0.0007 to 0.0037 nats, under the registered 0.005. In `vol_10` it adds nothing; in `spread_300` it makes the forecast worse,
  mostly through the alpha complex.
- **One candidate: `spread_60`**, the jump in the spread within 60 seconds, at +0.0054 against a bar of
  0.005. Known before the held-out test and recorded here: all of it comes from ETH_USDT (+0.0107; BTC_USDT
  −0.0001); the AUC does not rise (0.8126 without topology, 0.8122 with it), so the gain is in calibration,
  not ranking; by quarter it runs from +0.031 (2022-Q1) to −0.027 (2023-Q1).
- **Reading**, as registered: `spread_60` goes to the held-out months as a hypothesis with its model fixed.
  The owner allowed reading those months for this one test on 2026-12-10.

## Step 5: the held-out test, H-007 (registered 2026-12-10)

The owner allowed reading the held-out months for this one test on 2026-12-10. Until now their Gate books
were read only by the survey of step 1 (one drawn hour a day, checked against the slices; no feature or
label). Binance prices of these months were used by earlier tracks (the MF-TDA development years
2021–2025), never with these features or labels.

**Data.** The held-out months, 2023-09-01 to 2024-10-11, built as in steps 2 and 4: six hours a UTC day
drawn with the same seed, both markets, the same checks of every hour, the 14 plain statistics
(`--twin --held-out`), into data/interim/gatebook/hold_twin.parquet. The long-horizon columns use the
Binance bars up to 2024-10-12 instead of 2023-09-01. The development build of step 4 is not changed.

**H-007.** On the held-out months, adding the 29 topological features to the 36 baselines of step 4 lowers
the log loss of the forecast of `spread_60`, the jump in the spread within 60 seconds (the largest spread
in the next minute more than twice the mean spread of the last five).

- **Model**, fixed by step 4: multinomial ridge logistic regression on standardised columns, its penalty
  (0.001 to 10) chosen on the last fifth of the training rows, both markets pooled with a column for the
  market.
- **Walk-forward** over six periods: 2023-09, 2023-Q4, 2024-Q1, 2024-Q2, 2024-Q3 and 2024-10-01 to
  2024-10-11. Each period is forecast by a model fitted on every earlier row, development and held-out,
  whose label ends before the period starts.
- **Decision**: H-007 is confirmed if the mean gain over the held-out rows is at least 0.005 nats and the
  95% interval from 2,000 resamples of whole UTC days (seed 20261229) is above zero. One test, no
  correction.
- **Reported, not deciding**: the gain by period and by market; the AUC; topology alone; each group of
  topological features added alone; what the 14 statistics add to the baselines of step 3; the constant
  forecast; the smallest gain the test could detect.
- **Known before the test** (step 4): the development gain came from ETH_USDT alone, did not raise the AUC
  and changed sign between quarters.
- **Reading, fixed now.** Confirmed: the topology of the top of the book carries a little information about
  the next minute's spread beyond plain statistics of the same series, about half a hundredth of a nat.
  That is a forecasting result, not a trading rule; any use of it would be a new stage with its own
  registration and permission, on paper only. Not confirmed: on Gate's full books, the topology of the
  book adds nothing to plain statistics for these targets, and the track closes. Either way the held-out
  months are spent for this track.

Unit tests check that the held-out hours are drawn only from their months and only with the flag, that the
long columns reach the new end without changing the development rows, that the held-out test reads and
forecasts only held-out rows, finds a signal planted in a topological feature and confirms nothing where
none was planted.

    python -m mmlab.orderbook.gate_dataset --markets BTC_USDT,ETH_USDT --root data/raw/gate_dataset \
        --binance data/processed/B001_5m --out data/interim/gatebook/hold_twin.parquet \
        --summary results/gatebook/dataset_hold.json --quality results/gatebook/dataset_hold_hours.csv \
        --workers 16 --twin --held-out
    python -m mmlab.orderbook.gate_test --held-out --data data/interim/gatebook/dev_twin.parquet \
        --hold data/interim/gatebook/hold_twin.parquet --out results/gatebook/heldout.json

### Step 5 result (run 2026-12-10, f96c976)

**Data.** The held-out build has 2,403 of 2,442 drawn hours good for BTC_USDT and 2,408 for ETH_USDT, none
missing and no error: 235,739 rows, all of them forecast. The test took 36 minutes.

**H-007 is not confirmed.** Adding the topological features makes the forecast of `spread_60` worse:

| | Held-out months |
|---|---|
| Gain, nats (95% interval) | −0.0040 (−0.0049, −0.0033) |
| Smallest detectable gain | 0.0012 |
| Log loss: constant, 36 baselines, with topology | 0.6869, 0.4675, 0.4715 |
| AUC: 36 baselines, with topology, topology alone | 0.852, 0.849, 0.719 |
| Gain by period | 2023-09 −0.0022, 2023-Q4 −0.0065, 2024-Q1 −0.0013, 2024-Q2 −0.0059, 2024-Q3 −0.0036, 2024-10 +0.0002 |
| Gain by market | BTC_USDT −0.0031, ETH_USDT −0.0049 |
| Each group added alone | profile −0.0012, alpha +0.0001, top of the book −0.0019 |

- The whole interval lies below zero, in five of the six periods (the sixth is eleven days) and in both
  markets, including ETH_USDT, where the development gain came from. The test could have detected a gain
  of 0.0012 nats, a quarter of the registered 0.005.
- Reported, not a test: the 14 plain statistics add +0.045 (+0.039, +0.051) nats to the baselines of step
  3 on these months. This was not registered and says nothing about topology.
- **Reading**, as registered: on Gate's full books, the topology of the book adds nothing to plain
  statistics for these targets. The track closes; the held-out months are spent for it.

## What the track found

1. **The archive.** Gate's full books of BTC_USDT and ETH_USDT reconcile with its own top-10 slices from
   2021-08 to 2024-10-11: 86% of drawn hours good in the development months, 98.5% in the held-out ones
   (step 1). After 2024-10-11 the files still chain but no longer agree with the slices.
2. **Development.** Twenty-nine topological features of the book (walls and holes of the depth profile,
   the alpha complex of the levels, persistence of the five-minute top-of-book cloud) lowered the log loss
   of 13 of 21 targets, all at five minutes or less, by 0.005 to 0.010 nats; none at an hour or more
   (step 3).
3. **The twin check.** Nearly all of that gain belonged to plain statistics of the same top-of-book series:
   how often the mid moved, how the spread and the imbalance varied, how often the quotes changed. Against
   baselines holding them, one weak candidate was left (step 4).
4. **Held out.** That candidate lost on new months (step 5).

Topology of the book, here, measured activity that plain statistics measure as well or better. It matches
the earlier tracks on price series and on Binance's depth bands, where topology added nothing usable either.

## Step 6: what the topology measured (registered 2026-12-11, after the track closed)

Added at the owner's request after the track closed, to measure rather than infer the reading of step 4
that the topology of the book measured activity. It is descriptive: it fits no forecast, tests no hypothesis
and reads no held-out row. It uses the development rows of step 4 as built
(data/interim/gatebook/dev_twin.parquet) and nothing at or after 2023-09-01.

**What is measured.** For each of the 29 topological features, the share of its variance that plain columns
explain out of sample (R^2):

- `twin`: the 14 plain statistics of the top-of-book cloud (step 4), linear;
- `twin2`: the same with their squares and pairwise products, 119 terms;
- `all`: the 22 baselines and the 14 statistics, linear;
- `all2`: the 22 baselines, linear, and the 14 statistics with their squares and products, 141 terms.

Each is an ordinary least-squares fit with an intercept on columns standardised on the fitting rows, fitted
on the rows of odd UTC days and scored on the rows of even ones, and the reverse; the share is the mean of
the two. A row lacking any of these columns is left out. The features are grouped into six families, each
summarised by its median: profile totals (walls and holes totals, 4), the other profile features (12), alpha
H0 (2), alpha H1 (4), top-of-book H0 (3) and top-of-book H1 (4).

**Known before the run.**

- By a known identity for functions on an interval (Biswas et al. 2023, doi:10.1007/s41468-023-00126-9),
  the walls total plus the holes total of a profile equals its total variation less its range: a plain
  statistic of the profile that is not among these columns. A low share for a profile feature therefore does
  not mean shape; its own twin is missing here.
- The H0 bars of the top-of-book cloud are the edge lengths of a minimum spanning tree. They were computed
  with SciPy's `minimum_spanning_tree` on the dense distance matrix, which reads a zero distance as no edge:
  a repeated state is joined to a nearest different state, not at zero. `top_h0_total` and
  `top_h0_entropy` are measured as computed; the longest edge is the same either way.
- The 14 statistics describe the top-of-book series only. For the profile and the alpha complex the shares
  measure what those features share with the activity of the top of the book and with the baselines, not a
  twin of their own.

**Reading, fixed now**, on `all2`:

- a share of at least 0.9: the feature is activity in these data; plain columns carry it almost whole;
- a share below 0.5: at least half of its variance is not activity as these columns describe it, and a
  quadratic map of them does not recover it. If such a feature is an H1 feature of the top-of-book cloud or
  of the levels, it is a candidate for a new registered forecasting test on data not yet read; these rows
  can suggest it, not confirm it;
- between the two: mostly activity.

Expected, written before the run: the top-of-book H0 features at 0.9 or more, the H1 features lower. A study
of spin models found the same split between density and topology (Loftus 2026, arXiv:2603.29072). Whatever
comes out, nothing is tested and nothing in steps 3 to 5 changes.

Unit tests check that a feature built linearly from the statistics is found whole, that a quadratic one is
found only with the squares and products, that noise is found at about zero, that rows with a missing column
are left out and that no row at or after the first held-out instant is read.

    python -m mmlab.orderbook.gate_redundancy --data data/interim/gatebook/dev_twin.parquet \
        --out results/gatebook/redundancy.json

### Step 6 result (run 2026-12-11, 9dc23fe)

**Data.** All 385,336 development rows have every column (BTC_USDT 190,267, ETH_USDT 195,069); 192,521 of
them fall on odd UTC days.

**The registered measure failed.** The quadratic designs scored worse out of sample than the linear ones for
23 of the 29 features, and far below zero for the top-of-book cloud: `all2` from −53.5 to −16.9, `twin2` from
−48.6 to −14.4. A share below zero means the fitted map predicts the scoring half worse than that half's own
mean: on some of its rows the squares and products of the statistics reach values the fitting half did not
hold, and the fit extrapolates. Which rows and columns cause it is not established. The reading registered
on `all2` is given below as written, but where a feature's quadratic share is below its linear one it
measures the failure of the design, not the feature.

**As registered** (`all2`): no feature is activity; 4 are mostly activity (`alpha_h0_total`,
`alpha_h1_total`, `alpha_h1_count`, `alpha_h1_entropy`); 25 are not activity.

**Shares by family** (median of each; `results/gatebook/redundancy.json` gives every feature). The linear
designs did not fail:

| Family | `twin` | `all` | `twin2` | `all2` |
|---|---|---|---|---|
| Profile totals (4) | 0.082 | 0.216 | 0.074 | 0.212 |
| Other profile features (12) | 0.094 | 0.150 | −0.446 | 0.040 |
| Alpha H0 (2) | 0.496 | 0.625 | −0.703 | 0.470 |
| Alpha H1 (4) | 0.518 | 0.754 | −1.305 | 0.724 |
| Top-of-book H0 (3) | 0.125 | 0.122 | −44.775 | −50.355 |
| Top-of-book H1 (4) | 0.260 | 0.264 | −37.311 | −38.287 |

- The cloud of levels is mostly the baselines and the activity of the top of the book: 0.75 to 0.79 of the
  variance of its H0 total and of its H1 total, count and entropy, linearly. Its longest bars are not
  (H0 0.47, H1 0.04).
- The walls totals share 0.13 of their variance with these columns and the holes totals 0.30; the other
  profile features 0.07 to 0.19. Their own twin, the total variation and range of the profile, is not among them.
- The top-of-book features share 0.12 to 0.42 of their variance with their own 14 statistics and the
  baselines (`top_h0_total` 0.42, `top_h0_entropy` 0.12, the H1 features 0.10 to 0.30); `top_h0_longest` none
  (−0.02).

**Reading.** The expectation written before the run, the top-of-book H0 features at 0.9 or more, is not borne
out by the linear shares, and the split between H0 and H1 seen in spin models does not appear: the H0 and H1
features of the top-of-book cloud share alike little of their variance with plain statistics. Yet in step 4
those statistics took nearly all of the forecasting gain of the same features. Most of the variance of the
top-of-book features is therefore not a linear function of plain statistics, and that part carried no
forecasting value here; variance explained and forecasting value are different measures, and this step
measured the first. Nothing was tested, and steps 3 to 5 stand. Settling the quadratic failure (the rows
and columns that cause it, then rank-normalised columns and a model that does not extrapolate) would be a
new step, registered after this result.

## Step 7: why step 6 failed, and a measure that cannot extrapolate (registered 2026-12-11, after the result of step 6)

Registered after the result of step 6, at the owner's request. Like step 6 it is descriptive: no forecast, no
test, no held-out row, the same development rows.

**Diagnosis.** For each direction of the split of step 6 (fitted on odd days and scored on even ones, and the
reverse), with the standardisation of step 6:

- the largest absolute standardised value of each of the 14 plain statistics on the scoring half, its day,
  and the largest on the fitting half;
- the base-10 logarithm of the condition number of the Gram matrix of `all2`;
- for each topological feature, its `all2` share in that direction, the part of its squared error that falls
  on the worst 0.1% of the scoring rows, the plain statistic most often the most extreme in those rows, and
  how often.

**Measures that cannot extrapolate.**

- `gb_twin`, `gb_all`: gradient-boosted regression trees (XGBoost, squared error, 300 rounds, learning rate
  0.1, depth 6, at least 20 rows a leaf, L2 penalty 1, seeds 20261230 and 20261231 for the two directions) on
  the raw plain statistics, or on them and the baselines, with the raw feature as target. A tree predicts
  within the range of the targets it was fitted on, whatever its inputs.
- `gb_all_ns`: the same as `gb_all` with the normal scores of the feature as target, so that a few extreme
  values of a feature do not decide its share.
- `ns_twin`, `ns_twin2`, `ns_all`, `ns_all2`: the four designs of step 6 on the normal scores of every column
  (the normal quantile of each value's mid-rank over all development rows), whose squares are bounded.

The split and the share are those of step 6. Its code was reorganised to share the least-squares fit with
step 7; on the test data it gives the same numbers to the last digit.

**Reading, fixed now**, on `gb_all`, with the thresholds of step 6: a share of 0.9 or more, activity; below
0.5, not activity; between, mostly activity. The diagnosis reads: where `all2` failed in a direction, if most
of the error falls on the worst 0.1% of the scoring rows and those rows are extreme in one plain statistic,
step 6 failed by extrapolating on it.

**Known before the run.** Step 6 gave linear shares of 0.12 to 0.42 for the top-of-book features and 0.75 to
0.79 for the totals, counts and entropies of the alpha complex. If the trees give about the same, most of the
variance of the top-of-book features is not a function of plain statistics at all; if they reach 0.9, it is
activity, though not linear. On normal scores a feature that is a step function of a statistic plus a little
noise shows a share well below one, because ranks spread the noise within each step; `gb_all_ns` and `ns_*`
are read with that in mind, and the reading is on the raw features.

Unit tests check that the diagnosis finds a planted extreme value and the statistic that carries it, that
trees and normal scores recover a feature the quadratic fit loses to it, and that trees find a step
function whole.

    python -m mmlab.orderbook.gate_redundancy --step7 --data data/interim/gatebook/dev_twin.parquet \
        --out results/gatebook/redundancy7.json

### Step 7 result (run 2026-12-11, 12acf64)

**Why step 6 failed.** The quadratic design was numerically near singular (base-10 logarithm of the condition
number of its Gram matrix 17.2 and 16.9 in the two directions), and the scoring half held values of the
spread statistics far beyond the fitting half: in the direction fitted on even days, the largest spread of a
window (`tw_sp_max`) reached 216.6 standard deviations on 2021-11-04 against 65.2 at most on the fitting days,
and `tw_sp_std` 134.7 on the same day. In that direction the `all2` shares of the top-of-book features were
−107.2 to −33.9, with 97.8% to 99.5% of their squared error in the worst 0.1% of the scoring rows; in the
other direction they were −0.08 to 0.45, with 10% to 53% of the error in those rows. The statistic most often
extreme in the worst rows was a spread statistic, above all `tw_sp_max` (25% to 82% of those rows for six of
the seven top-of-book features). Read as registered: step 6 failed by extrapolating, on a few rows with
extreme spreads, through a near-singular design; one statistic dominates but does not act alone.

**Trees** (`results/gatebook/redundancy7.json` gives every feature and design). Median of each family:

| Family | `gb_twin` | `gb_all` | `gb_all_ns` | `ns_all2` |
|---|---|---|---|---|
| Profile totals (4) | 0.178 | 0.407 | 0.405 | 0.251 |
| Other profile features (12) | 0.227 | 0.347 | 0.341 | 0.170 |
| Alpha H0 (2) | 0.708 | 0.733 | 0.752 | 0.670 |
| Alpha H1 (4) | 0.864 | 0.898 | 0.849 | 0.781 |
| Top-of-book H0 (3) | 0.931 | 0.945 | 0.907 | 0.795 |
| Top-of-book H1 (4) | 0.871 | 0.872 | 0.877 | 0.800 |

**As registered** (`gb_all`): 6 features are activity (`top_h0_total` 0.912, `top_h0_longest` 0.945,
`top_h0_entropy` 0.972, `alpha_h0_total` 0.934, `alpha_h1_total` 0.916, `alpha_h1_count` 0.932); 5 are mostly
activity (`top_h1_total` 0.886, `top_h1_count` 0.889, `top_h1_entropy` 0.858, `alpha_h1_entropy` 0.879,
`alpha_h0_longest` 0.531); 18 are not activity: the 16 profile features (0.21 to 0.49) and the two longest
H1 bars, `top_h1_longest` 0.423 and `alpha_h1_longest` 0.067.

**Reading.**

- Once the measure cannot extrapolate, the expectation written before step 6 holds: the H0 features of the
  top-of-book cloud are activity (0.91 to 0.97). Their linear shares in step 6 (0.12 to 0.42) understated a
  dependence that is not linear. The reading recorded with step 6, that most of the variance of these
  features is not a function of plain statistics, is withdrawn.
- The totals, counts and entropies of H1 are mostly activity too (0.86 to 0.93), in both clouds.
- The longest H1 bar is the exception in both clouds: 0.42 for the top-of-book cloud and 0.07 for the cloud
  of levels. This is the split reported for spin models, where H0 statistics are driven by density and the
  longest H1 bar is not (Loftus 2026, arXiv:2603.29072).
- The profile features share 0.21 to 0.49 of their variance with these columns. Their own twin, the total
  variation and range of the profile, is not among them, so this is not evidence of shape.
- What this does not show: that the part of the longest H1 bars that is not activity carries information
  about the future. In step 3 they entered only within their groups. Testing them alone would be a new
  registered step on data not yet read. Nothing was tested here, and steps 3 to 5 stand.

## Step 8: the longest loop on nine contracts not read before (registered 2026-12-11)

Step 7 found one kind of topological feature that plain columns do not explain: the longest H1 bar, 0.42 of
it explained in the top-of-book cloud and 0.07 in the cloud of levels. Whether the rest forecasts anything
can be asked only of data not yet read, and the held-out months of BTC_USDT and ETH_USDT are spent. Step 8
asks it of other contracts of the same archive and window. It has three parts, each registered here and run
and recorded in commits of its own: a probe of the archive (8a), a dataset (8b) and one test, H-008 (8c).
All their rules are fixed now, before any book of these contracts is read; only the windows depend on the
probe, by the rule below.

**Contracts.** The B-001 contracts other than BTCUSDT and ETHUSDT, as Gate USDT perpetuals: ADA_USDT,
BCH_USDT, EOS_USDT, ETC_USDT, LINK_USDT, LTC_USDT, TRX_USDT, XLM_USDT and XRP_USDT. They are the contracts
for which the 5-minute Binance bars that the baselines and the labels need are already built
(`data/processed/B001_5m`, 2020-01 to 2025-12). None is in U-001 or U-002. No Gate order book of any of them
has been read in this repository; their Gate trades of June 2025 were counted for the activity table of
D-003, and their Binance bars and bookDepth bands were read by earlier tracks.

**8a, the probe.** The first hour (00:00 UTC) of every month from 2021-08 to 2024-10, 39 a contract and
351 in all, is replayed and checked against its slices as in step 1 (`gate_survey --probe`). A contract
enters if at least 80% of its probe hours are good. Its window starts on the first day of its first good
probe month and ends on 2024-10-11, where step 1 found the archive to break; nothing after that day is
read. The probe reads no trade, label or feature.

**8b, the dataset.** For each contract that enters, one hour a UTC day is drawn within its window (seed
20261232; a day's hour depends on the seed and the day alone, so it is the same for every contract) and
built as in steps 2 and 4 (`gate_dataset --twin`), with the contract's Binance bars. Each drawn hour is
checked as in step 2 and gives rows only if it is good. The market column `eth` becomes one indicator per
contract, all but the first in alphabetical order.

**8c, H-008.** The longest H1 bars of the top-of-book cloud and of the cloud of levels add to plain
statistics in forecasting the short-horizon targets of these contracts.

- Cells: the 13 candidates of step 3 (`dir_10`, `fill_bid_10`, `fill_ask_10`, `vol_10`, `spread_10`,
  `dir_60`, `fill_bid_60`, `fill_ask_60`, `spread_60`, `fill_bid_300`, `fill_ask_300`, `vol_300`,
  `spread_300`).
- Models: the baselines are the 36 columns of step 4 with the contract indicators in place of `eth`; the
  topology model adds `top_h1_longest` and `alpha_h1_longest`. A row lacking any column of the larger model,
  or its label, is left out of the cell for both. The model and the choice of its penalty are those of
  step 3.
- Walk-forward by calendar quarter from 2022-Q3 to 2024-Q4 (which ends on 2024-10-11), contracts pooled:
  each quarter is forecast by models fitted on every earlier row whose label horizon ends before the quarter
  starts.
- Gain: the mean log-loss gain of the topology model over the baselines, with an interval from 2,000
  resamples of whole UTC days (seed 20261233) at 1 − 0.05/13.
- **Decision.** H-008 is confirmed in a cell if its gain is at least 0.005 nats and its interval lies above
  zero, and confirmed if it is confirmed in at least one cell.
- Reported, not deciding: each of the two features added alone; the gain by contract and by quarter; the
  gain in thirds of the contracts ranked by their median relative spread (`spread_bps`) over the drawn hours
  of the first month of their window, the widest third standing for the thinnest books (sizes are in
  contracts, whose value differs between contracts, so depth is not compared); the gain on stress days and on
  the others, a stress day being one of the 10% of UTC days from 2022-07-01 to 2024-10-11 with the largest
  realised variance of BTCUSDT (the sum of squared 5-minute log returns of its Binance bars); the AUC of the
  binary cells; the smallest gain each cell could detect with 80% power.

**Reading, fixed now.** Confirmed: in these books the longest loop carries information about the next
seconds to minutes beyond plain statistics of the same series, in the cells confirmed, and it is reported as
the first evidence here of a shape beyond activity. Not confirmed: the longest loop is not activity (step 7)
but does not forecast these targets either, and the map of steps 6 and 7 stands for this archive. A gain in
one third or on stress days that the pooled test does not confirm is a direction for later work, not a
result. Steps 1 to 7 do not change.

Unit tests check that the probe takes the first hour of every month of the window, applies the entry rule
and runs from the command line.

    python -m mmlab.orderbook.gate_survey --probe --root data/raw/gate --out results/gatebook/probe8.csv \
        --summary results/gatebook/probe8.json --workers 6

**Outcome (recorded 2026-12-11): stopped at the probe; H-008 not tested.** The probe ran on 2026-12-11
(`results/gatebook/probe8.csv`, `results/gatebook/probe8.json`). All 351 probe hours of the nine contracts
are missing: for each, the archive answered 404 for the hour's book file or for its slices file, and the
probe does not record which. There were no network errors. By the rule above no contract enters, so 8b and
8c are not run.

The likely cause was known before the step was registered and was not checked: the stage 1 audit found slices
for BTC_USDT and none for the illiquid pairs it probed, and step 1 found them for ETH_USDT. The check of step 1
needs slices. A check without them (replay integrity, chaining, trades against the book, or another source of
books) would be a new rule chosen after this result; it is not made here, and step 8 is closed. No book of
the nine contracts was replayed, and no trade, label or feature of them was read, so they remain unread for
a later test. The longest H1 bars of step 7 stay untested as forecasters.
