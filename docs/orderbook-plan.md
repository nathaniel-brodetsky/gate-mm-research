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

## Later steps (each registered before it runs)

3. Topology. Two constructions, chosen before any forecast is scored: the depth profile of one moment as a
   function on the bands (sublevel persistence of the depth added in each band, its walls and gaps), and
   the cloud of a day's profiles in band space (Rips, H0 and H1), whose loops would be a book that cycles.
4. Forecasts against a volatility twin and depth statistics (imbalance, depth near the price, its change),
   walk-forward on the development period; a candidate is tested once on data after 2026-11.
