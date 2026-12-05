# The framework on 5-minute bars: intraday falls (plan)

Opened 2026-12-05. Each step is registered here before it runs.

## Question

On 5- and 10-minute bars of Binance USD-M perpetuals, does the scale-free part of the framework (H1 entropy,
h(q), Δα, α0, and H1 lengths divided by the window's standard deviation) add to strong statistics, among
them 5-minute realized volatility, in forecasting large falls over the next 1 to 4 hours?

## Why, and the prior

On 4-hour and daily bars the framework added nothing to simple statistics ([mftda-plan.md](mftda-plan.md)),
and its total and longest H1 bars track volatility because they are measured in units of returns. The
shape lab ([shape-plan.md](shape-plan.md)) found one niche where the framework helps: sharp features
(jumps, narrow pulses) with noise no larger than the signal. Intraday crypto has sharp events of its own
(liquidation cascades, the US market open, funding times every 8 hours), and a 5-minute window holds more points
for both topology and MF-DFA. The prior is low: the bar is 5-minute realized volatility, the best
volatility estimate there is.

## Step 1: data (registered 2026-12-05)

The archive client reads the 5-minute klines of the same public archive, with the same checksum and
holdout rules: universe B-001 (11 contracts), 2020-01 to 2025-12, one parquet per contract in
`data/processed/B001_5m/`, a summary in `results/binance/B001_5m_summary.csv`. No month from 2026 is
read. Ten-minute bars are built later from pairs of 5-minute bars, aligned to the hour.

    python -m mmlab.data_ingestion.binance_archive download configs/universe_B001.json \
        data/raw/binance_um_5m --interval 5m --start 2020-01 --end 2025-12
    python -m mmlab.data_ingestion.binance_archive build configs/universe_B001.json \
        data/raw/binance_um_5m data/processed/B001_5m --interval 5m --summary results/binance/B001_5m_summary.csv

## Step 2: does a noise filter create structure? (to be registered before it runs)

Only causal filters (each output uses past bars alone) are candidates; a centred moving average or a
wavelet fit to the whole series would put the future into the features. Each candidate is run on
surrogates of real 5-minute windows (shuffled, and IAAFT) and on the windows themselves, and the change it
causes in H1 and in the multifractal features is measured. A filter that creates on surrogates a large
share of the structure it shows on real windows is dropped. No filter is always a candidate, and the shape
lab's mechanism test is the warning: smoothing removed 54-71% of the framework's gain on sharp signals.

## Later steps

Targets, features and the decision rule are registered before any forecast is scored, against a volatility
twin as in the explorer ([explorer.md](explorer.md)). A candidate is tested once on data after 2026-11.
