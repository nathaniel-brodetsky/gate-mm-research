# The framework explorer: rare, precise rules for falls

A tool for looking, not a test. Added 2026-12-05.

## Question

Is there a corner of the framework's feature space where a rule fires rarely but is right most of the time
about a large fall? The framework is blind to the sign of a move ([mftda-plan.md](mftda-plan.md)), so the
explorer looks only at falls: the deepest low over the next 1 or 7 days, against a chosen threshold.

## Data

The cache of target 2, `data/interim/mftda_B001_features.parquet`: one decision a day per contract and bar
(4h and 1d bars, windows of 256 bars), 2020-2025, with the 13 statistics, the 16 framework features and the
deepest fall of the next 1 and 7 days. Rows with a non-finite feature are dropped. No 2026 data is read.

## Use

    python -m mmlab.mftda.explorer data/interim/mftda_B001_features.parquet \
        --out data/interim/explorer/framework_explorer.html

then open the file in a browser. The page holds the data, so it stays in `data/` and is not committed.
Plots load Plotly 2.35.2 from cdn.plot.ly (jsDelivr as a fallback); the rule table works without it.

The page offers up to three conditions (a feature, ≥ or ≤, a percentile threshold), the bar, the horizon and
the size of the fall, and five views: a 2D map of two features, the event rate in 2D cells, a 3D cloud of
three features, the precision curve of the first threshold, and a timeline of signals by contract.

## Built against fooling ourselves

A rare, precise rule is easy to find by chance among hundreds of thresholds, and falls cluster in time and
across contracts. So:

- **Two periods.** Thresholds are percentiles of the exploration years 2020-2023. Every number and plot shows
  those years only, until "check" is pressed for a rule; then that rule's numbers for 2024-2025 appear. The
  page counts the checks and warns after three: by then 2024-2025 are part of the search.
- **Episodes.** Signals at most the horizon apart, on any contract, form one episode. The number of episodes,
  not of signal days, is the sample size. The lower bound of precision is the 5th percentile over 1,000
  resamples of whole episodes (fixed seed 20261205).
- **Volatility twin.** Each rule is set against the same number of exploration signals taken from EWMA
  volatility alone. A rule that does no better than its twin is a volatility regime, not the framework.

## What would count as a finding

Nothing found here is a result. A candidate rule is registered as a hypothesis (feature, side, threshold
value, bar, horizon, fall, and the precision bar it must clear against its volatility twin) and tested once
on data after 2026-11, read only after registration.
