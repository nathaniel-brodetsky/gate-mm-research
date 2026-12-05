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

Result (2026-12-05): 785 monthly files downloaded and verified, 7 missing: EOSUSDT has no file from
2025-06 (its last bar is 2025-05-21). Ten contracts run to 2025-12-31; the later listings start in January
2020. No contract has a gap except LTC, TRX, XLM and XRP, each with two breaks and 1,440 missing bars (five
days); step 2 prints where. 273 MB of zips, 192 MB of parquet.

## Step 2: noise filters and structure (registered 2026-12-05)

Module `mmlab.mftda.intraday`, seed 20261219, 5- and 10-minute bars (a 10-minute bar is two 5-minute bars
from a 10-minute mark).

**Windows.** Per contract and bar size, 100 non-overlapping stretches of 64 + 256 returns, drawn at random
from a grid among stretches with every bar present, at most 10% zero returns, and the last bar ending
before 2026. The first 64 returns feed the filters; features use the last 256, standardised, so no
feature sees the scale: the shape lab's 21 strong statistics, its 16 topology features (H0 and H1 at
delays 1, 2, 4, 8) and the framework's 16.

**Filters**, each causal: none; `ema` (returns of an exponential moving average of the log price, weight
0.5); `median3` (median of the last three returns); `clip` (returns clipped at five robust standard
deviations, 1.4826 MAD, of the 64 returns before).

**Surrogates** of each raw stretch, filtered like the stretch itself: a shuffle (no temporal structure)
and an IAAFT surrogate (the same values and spectrum, nonlinear structure lost).

**Rule 1, artifacts.** For each filter, the median shift of each framework feature between filtered and
unfiltered shuffles, in interquartile ranges of that feature over the unfiltered shuffles. A filter with
any shift of 0.5 or more is dropped. No filter is always kept.

**Rule 2, structure.** Half the windows (at random) fit, half test. Ridge logistic regression (penalty by
5-fold cross-validation on the fitting windows) tells real windows from their IAAFT surrogates on the
statistics alone and on the statistics plus the framework; the framework gain is the mean test log-loss
gain, with an interval from resampling real-surrogate pairs at a level of 1 - 0.05/8. The filter carried
forward is the kept filter with the largest gain if it beats no filter by 0.02 nats, else no filter.

**Gate.** Step 3 runs for a bar size only if, under the filter carried forward, the framework gain is at
least 0.02 nats with its interval above zero. If neither bar size passes, the framework sees nothing in
5- and 10-minute windows that the statistics miss, and the track closes before any forecast.

Reported, not deciding: AUCs of every model, the topology features' gain (statistics plus topology), the
artifact of every filter on the topology features, and the gaps of the 5-minute data.

    python -m mmlab.mftda.intraday filters data/processed/B001_5m --out results/intraday/filters.json \
        --workers 16

## Later steps

Targets, features and the decision rule are registered before any forecast is scored, against a volatility
twin as in the explorer ([explorer.md](explorer.md)). A candidate is tested once on data after 2026-11.
