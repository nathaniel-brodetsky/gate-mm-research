# Topology of the order book (plan; closed at step 4)

Opened 2026-12-06. Each step is registered here before it runs.

## Question

Does the shape of the order book, read with persistent homology, add to volatility and to plain depth
statistics in forecasting falls of B-001 contracts or of their market?

## Data: what the archive has

Binance's public archive holds one order-book series for USD-M futures, bookDepth: a zip a day per
contract with rows of (timestamp, percentage, depth, notional), the cumulative depth (base asset) and
notional (USDT) within signed percentage bands around the price, negative on the bid side, sampled about
every 30 seconds. It has no price levels and no updates, so the book is seen as a depth profile in bands,
not order by order. The format is not in the archive's own documentation; third-party notes give its
start as 2023-01-01 for BTCUSDT and report days on which notional / depth strays far from the price. So
the plan reads the files before it builds anything on them. The full book (tick level) exists only
through a keyed API and is not used.

## Step 1: which days exist (registered 2026-12-06)

`mmlab.data_ingestion.binance_bookdepth availability` lists, without downloading anything, the daily
bookDepth files of each B-001 contract: first and last day up to 2025-12-31, days present, days missing
between them, and how many days exist after 2025 (counted only). The development period of the order-book
track is set from this map: the span on which the contracts have their files.

    python -m mmlab.data_ingestion.binance_bookdepth availability configs/universe_B001.json \
        --out results/binance/B001_bookdepth_days.csv

Result (2026-12-06, `results/binance/B001_bookdepth_days.csv`): every B-001 contract has daily files from
2023-01-01 to 2025-12-31 (EOSUSDT to 2025-05-21), missing two to four days each: 2023-02-08 and 2023-02-09
for all, 2024-04-18 for six, and one other day for LINK, LTC, TRX and XRP. About 336 days exist after 2025.
The development period of the track is 2023-01-01 to 2025-12-31 on the 10 contracts of the network study
(B-001 without EOSUSDT).

## Step 2: download and check the files (registered 2026-12-06)

`download` fetches the 10 contracts' daily zips for 2023-01-01 to 2025-12-31 with their SHA-256 checksums
verified; days from 2026 are refused. `build` keeps the last snapshot of every minute and writes one
parquet per contract (`data/processed/B001_bookdepth_1m/`) with a depth and a notional column per band.
`check` reads every day against the 5-minute closes (`data/processed/B001_5m/`) and counts:

- minutes with a snapshot (cover);
- snapshots with every band present;
- snapshots whose cumulative depth shrinks outward on either side;
- snapshots whose innermost band on either side implies a price (notional / depth) more than 2% from the
  last 5-minute close.

A day is bad, and is left out of every later step, if its cover is below 90%, or more than 5% of its
snapshots lack a band, shrink outward or miss the price. The results are the monthly table
`results/binance/B001_bookdepth_quality.csv` and the list `results/binance/B001_bookdepth_bad_days.csv`.
If more than a fifth of the development days of any contract are bad, the track stops here: the series
cannot carry the question.

    python -m mmlab.data_ingestion.binance_bookdepth download configs/universe_B001.json \
        data/raw/binance_bookdepth --start 2023-01-01 --end 2025-12-31 --exclude EOSUSDT
    python -m mmlab.data_ingestion.binance_bookdepth build configs/universe_B001.json \
        data/raw/binance_bookdepth data/processed/B001_bookdepth_1m --exclude EOSUSDT
    python -m mmlab.data_ingestion.binance_bookdepth check data/processed/B001_bookdepth_1m \
        data/processed/B001_5m --out results/binance/B001_bookdepth_quality.csv \
        --bad-days results/binance/B001_bookdepth_bad_days.csv

Result (2026-12-06, run in 69c3623): the files hold ten bands, ±1% to ±5% in steps of 1%; no ±0.2% band in
these years. About 1.55 million minutes per contract, 98.7% of the minutes of the period; every snapshot
has every band, and none shrinks outward. Bad days: 47 to 129 per contract (4.3% to 11.8%), below the
stop at a fifth, so the track goes on. They are not scattered:

- **Outages, 2023-2024.** Twelve dates on which every contract has a thin day (median cover from 0.07% to
  88%).
- **A broken month, 2025-04-21 to 2025-05-19.** On these 29 days, for all ten contracts, nearly every
  snapshot's innermost bands imply a price more than 2% from the 5-minute close: the depth series does
  not follow the price. A day of this stretch was reported on GitHub.
- **Late 2025.** From 2025-08-25, whole days of the same fault, mostly ETC (84 days, all but two of them
  from 2025-10-08) and ETH (42); a few days for the others, many around 2025-10-10 to 2025-10-15.

All are left out by the rule. The late-2025 faults make 2025 the thinner test year for ETC and ETH.

## Step 3: the book's shape against market falls (registered 2026-12-06)

Module `mmlab.mftda.orderbook`, seed 20261221; the good days of step 2 only.

- **Cloud.** For each contract and day, the book of every fifth minute is a point in band space: the
  share of the side's depth out to 5% that sits in each 1% band, bid and ask, ten coordinates, each
  standardised over the day. A day needs 240 of its 288 books.
- **Topology (7).** H0 of the cloud's Rips filtration (its minimum spanning tree): total, longest,
  entropy; H1 after edge collapse: total, longest, count, entropy.
- **Baselines (7).** Log notional within 1% and its change from the mean of the 7 days before; imbalance
  (bid - ask) / (bid + ask) within 1% and within 5%; slope, log of notional within 5% over within 1%;
  volatility of 5-minute returns over the day and over 7 days.
- **Market (deciding).** Each decision at 00:00 UTC uses the day before; each feature is averaged over
  the contracts with a good day, at least 8 of 10. Target: the equal-weight index of the 10 contracts
  (5-minute closes) falls 5% within a day, 10% within 7 days, or 20% within 7 days. Walk-forward over
  2024 and 2025 (2023 only trains), ridge logistic regression with its penalty chosen on the last fifth
  of the training decisions.
- **Rule.** Gain = mean log-loss gain of baselines plus topology over baselines, interval from resampling
  whole months at 1 - 0.05/3. A cell is a candidate if the gain is at least 0.005 nats with its interval
  above zero; a candidate is registered as a hypothesis and tested once on data after 2026-11. No
  candidate closes the track.
- **Contracts (reported, not deciding).** The same three cells for each contract's own fall from its own
  features, pooled over the ten.

    python -m mmlab.mftda.orderbook data/processed/B001_bookdepth_1m data/processed/B001_5m \
        --bad-days results/binance/B001_bookdepth_bad_days.csv --out results/orderbook/dev.json \
        --features data/interim/orderbook_B001.parquet --workers 10

### Step 3 result (2026-12-06): no candidate, the track closes

Registered in 51d3884, run in 2030c9f; `results/orderbook/dev.json`. 10,286 good contract-days, 1,036
market days; test decisions 2024-2025 [backtest].

| Part | Cell | Decisions | Base rate | AUC base / both / topo | Gain, nats | Topo minus base |
|---|---|---|---|---|---|---|
| market | 1 day, 5% | 681 | 0.119 | 0.569 / 0.585 / 0.628 | -0.0027 (-0.0164, +0.0086) | -0.0009 |
| market | 7 days, 10% | 676 | 0.225 | 0.513 / 0.522 / 0.540 | -0.1265 (-0.2461, -0.0207) | +0.3387 |
| market | 7 days, 20% | 676 | 0.055 | 0.511 / 0.533 / 0.493 | -0.4887 (-0.8873, -0.1706) | +0.0111 |
| contracts | 1 day, 5% | 6,759 | 0.155 | 0.697 / 0.696 / 0.626 | +0.0002 (-0.0012, +0.0018) | -0.0251 |
| contracts | 7 days, 10% | 6,704 | 0.277 | 0.616 / 0.606 / 0.593 | -0.0045 (-0.0110, +0.0016) | -0.0260 |
| contracts | 7 days, 20% | 6,704 | 0.069 | 0.483 / 0.482 / 0.520 | -0.0047 (-0.0152, +0.0031) | +0.0407 |

- **No candidate.** Topology adds nothing to the baselines in any market cell; in the two 7-day cells the
  forecast with it is worse, with intervals below zero, almost all of it in 2025.
- **The market models are not forecasts at all** (post hoc): no model, with or without topology, beats a
  constant forecast of the test period's own base rate in any market cell (log loss 0.365 against
  0.374-0.377 for 1-day falls, 0.533 against 0.71-1.18 and 0.212 against 0.51-1.01 for the 7-day cells).
  Two years of about 340 decisions each, with features whose levels drift (depth near the price grew),
  push the ridge models out of their range in 2025. The large "topo minus base" values only say that the
  baselines failed worse.
- **Per contract** (reported) the baselines beat the constant for 1-day falls (0.407 against 0.432) and
  topology adds nothing to them; on 7-day falls no model beats the constant.

By the registered rule the track closes: the shape of the bookDepth profile, read as a daily cloud with
H0 and H1, adds nothing to depth and volatility statistics for falls of the market or of a contract.

## Step 4: a corrected second test (registered 2026-12-06)

Step 3 closed the track by its rule. Read afterwards, its design had three faults, and this step reruns
the test without them. It is a second look at the same data chosen after the first result, so a
candidate from it is not evidence by itself: it only earns a test on data not yet read.

1. **The quality check dropped the crash it should have kept.** Its price rule (more than 2% from the
   last 5-minute close) marks real moves of a few percent within minutes as faults: on 2025-10-10 nine of
   the ten contracts were bad, on 2025-10-11 and 2025-10-12 eight, so the market lost its sharpest days.
   The new rule `range` marks a snapshot only if its innermost bands imply a price more than 1.5% outside
   the low-high range of its own 5-minute bar: a fast fall passes, a depth series stuck at an old price
   (2025-04-21 to 2025-05-19) does not. Cover, missing bands and outward shrinking are checked as before,
   with the same 90% and 5% limits and the same stop at a fifth of a contract's days.
2. **A baseline drifted.** The log notional within 1% grew over 2023-2025, and the models left their
   range in 2025. Version 2 of `mmlab.mftda.orderbook` drops that level and the slope's level: the
   baselines are the log notional within 1% against its mean over the 7 and over the 30 good days before,
   the imbalances within 1% and 5%, the slope against its 30-day mean, and the volatilities of the day and
   of 7 days. Topology is unchanged.
3. **No model was compared with a constant.** A candidate must now also have a lower log loss than a
   constant forecast of the training base rate, and every test reports the smallest gain it could detect
   with 80% power (its standard error from the month bootstrap, times 1.96 + 0.84 at its level).

The market and the contracts both decide, six cells at 1 - 0.05/6; a cell is a candidate if its gain is
at least 0.005 nats with its interval above zero and the model with topology beats the constant. Test
years 2024 and 2025 as before.

A candidate becomes an indicator with a fixed definition (features, model fitted on 2023-2025, the cell),
registered as a hypothesis and tracked on bookDepth files from 2026-12-01 on, on paper only. The 2026
files of January to November have not been read, but the prices of 2026 were used by H-004 to H-006, so
they are not a clean test. No candidate closes the track for good.

    python -m mmlab.data_ingestion.binance_bookdepth check data/processed/B001_bookdepth_1m \
        data/processed/B001_5m --price-rule range --out results/binance/B001_bookdepth_quality_range.csv \
        --bad-days results/binance/B001_bookdepth_bad_days_range.csv
    python -m mmlab.mftda.orderbook data/processed/B001_bookdepth_1m data/processed/B001_5m \
        --bad-days results/binance/B001_bookdepth_bad_days_range.csv --out results/orderbook/dev_v2.json \
        --features data/interim/orderbook_B001_v2.parquet --version 2 --workers 10

### Step 4 result (2026-12-06): no candidate, the track closes for good

Registered in 24c7369, run in e562788; `results/orderbook/dev_v2.json`, with the bar-range check in
`results/binance/B001_bookdepth_quality_range.csv` and `B001_bookdepth_bad_days_range.csv` [backtest].

**The first fault was misread.** The bar-range rule leaves the bad days almost as they were: 643 instead of
645, nine days fewer and seven more, the worst contract still ETC at 11.8%. On 2025-10-10 nine contracts
are still bad, and on 2025-10-11 to 2025-10-13 eight, with nearly every snapshot off its own bar: the
archive's depth series is broken around the October crash, and the check of step 2 did not cause the
loss. Market days rose from 1,036 to 1,037.

| Part | Cell | Decisions | AUC base / both / topo | Gain, nats | Smallest detectable | Log loss: constant / both |
|---|---|---|---|---|---|---|
| market | 1 day, 5% | 681 | 0.644 / 0.643 / 0.619 | -0.0076 (-0.0235, +0.0051) | 0.0189 | 0.3846 / 0.3672 |
| market | 7 days, 10% | 676 | 0.555 / 0.502 / 0.548 | -0.2142 (-0.6002, -0.0096) | 0.3895 | 0.5866 / 0.7989 |
| market | 7 days, 20% | 676 | 0.416 / 0.464 / 0.493 | +0.0209 (-0.4413, +0.5777) | 0.6720 | 0.2290 / 0.6100 |
| contracts | 1 day, 5% | 6,759 | 0.700 / 0.701 / 0.627 | +0.0005 (-0.0014, +0.0025) | 0.0025 | 0.4497 / 0.4066 |
| contracts | 7 days, 10% | 6,704 | 0.633 / 0.630 / 0.591 | +0.0009 (-0.0071, +0.0103) | 0.0115 | 0.6376 / 0.5899 |
| contracts | 7 days, 20% | 6,704 | 0.506 / 0.496 / 0.519 | -0.0050 (-0.0177, +0.0026) | 0.0134 | 0.2729 / 0.2794 |

- **No candidate** in six cells.
- **Stationary baselines work where the old ones did not.** For 1-day falls of the market the baselines
  now beat the constant forecast (0.3672 against 0.3846), and topology adds nothing to them.
- **One precise null.** For a contract's own 1-day fall of 5%, the test could have found a gain of 0.0025
  nats, half the bar; topology adds +0.0005, with its interval ending at +0.0025.
- **The 7-day market cells say nothing.** They could detect only gains of 0.39 and 0.67 nats, and no
  model beats the constant there: two years hold too few 7-day market falls.

By the rule of step 4 the track closes for good: the shape of the bookDepth profile adds no gain the
data could detect, and for 1-day falls of a contract none above 0.0025 nats.

## Later steps (not run)

The sublevel persistence of a single book, planned in step 1, is not used: with five bands a side, a
profile has at most a few local minima, too few for a filtration to say more than the shares themselves.
