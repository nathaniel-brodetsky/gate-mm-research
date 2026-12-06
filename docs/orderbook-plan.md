# Topology of the order book (plan)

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

## Later steps (each registered before it runs)

The sublevel persistence of a single book, planned in step 1, is not used: with five bands a side, a
profile has at most a few local minima, too few for a filtration to say more than the shares themselves.
