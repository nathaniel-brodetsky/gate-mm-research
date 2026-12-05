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

## Later steps (each registered before it runs)

2. Download the development period with checksums, and check the files: the bands present in each
   snapshot, gaps in time, cumulative depth that does not grow outward, and notional / depth against the
   5-minute close of the same moment.
3. Topology. Two constructions, chosen before any forecast is scored: the depth profile of one moment as a
   function on the bands (sublevel persistence of the depth added in each band, its walls and gaps), and
   the cloud of a day's profiles in band space (Rips, H0 and H1), whose loops would be a book that cycles.
4. Forecasts against a volatility twin and depth statistics (imbalance, depth near the price, its change),
   walk-forward on the development period; a candidate is tested once on data after 2026-11.
