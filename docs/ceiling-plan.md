# The ceiling of window geometry (plan)

Opened 2026-12-08. Registered here before it runs.

## Question

Does any function of the 256-hour window of a contract's six hourly series, found by a flexible learner,
add to plain statistics of the same window in forecasting the contract's falls?

## Why

Every geometric description tested so far is a fixed function of the window: the multifractal-topological
framework, the Takens embeddings with their persistent homology, correlation dimension and
nearest-neighbour error ([takens-plan.md](takens-plan.md)), and the topology of the intraday, network and
order-book tracks before them. None added to plain statistics. Testing one more such function at a time
can go on without end. A learner that may use any function of the window bounds them all: if it finds
nothing beyond the baselines, the window holds no information about falls that the baselines miss, at
least none these learners can find in six years, and no geometric description of it is worth further tests
on these data. If it does find something, the information exists and the next question is which geometry
carries it.

## Data and rows

The decisions of step 2 of the Takens track: every 00:00 UTC of 2020–2025 at which a contract of B-001
(without EOSUSDT) has its 256 previous hours, with the six hourly series of `takens.SERIES`; no hour of 2026
is read. Each row carries:

- **the 37 baselines** of `takens.baselines` on the raw window, which hold each series' level and scale;
- **the window**, each series standardised within it (6 × 256 values), which holds everything else.

Baselines and window together hold all of the raw window.

## Two families

Each family compares a learner on the baselines with the same learner on the baselines plus the window.

- **Ridge with ROCKET** (Dempster, Petitjean and Webb, 2020). 2,000 random kernels: length 7, 9 or 11;
  over 1 to 6 of the series; normal weights centred on their mean; bias uniform on (−1, 1); dilation
  2^U(0, log2(255 / (length − 1))) rounded down; zero padding on half of them. Each kernel gives the share
  of positive values and the maximum of its output: 4,000 features. The learner is the ridge logistic
  regression of the Takens track, its penalty (0.001 to 10) chosen on the last fifth of the training
  decisions.
- **Boosted trees** on the 1,536 standardised values of the window, with the fit of target 8
  (`binance_boost.fit`: depth 2, 3 or 4 and the number of rounds chosen on the last fifth of the training
  decisions; learning rate 0.03, at most 2,000 rounds, early stop after 50).

Seed 20261224 for the kernels, the trees and the resampling.

## Test and rule

- **Target**: as in the Takens track, the contract's own fall of 5% within a day, 10% within 7 days and 20%
  within 7 days, from hourly closes.
- **Walk-forward** by year 2021–2025, pooled over the 10 contracts; each year is forecast by models fitted
  on the decisions whose labels end before it.
- **Gain** of a family in a cell: mean log-loss gain of its window model over its baseline model, interval
  from 2,000 resamples of whole months at 1 − 0.05/6 (two families, three cells).
- **Candidate**: a gain of at least 0.005 nats with the interval above zero, and a window model with a lower
  log loss than a constant forecast of the training base rate.
- **Reported, not deciding**: log loss and AUC of each model; the gain by year; the smallest gain each test
  could detect with 80% power.

## Reading, fixed now

- **No candidate in either family**: the window holds no information about these falls beyond the
  baselines that these learners can find; geometric descriptions of the window (topology, fractal
  measures, embeddings, learned features of persistence diagrams) are not tested further on the hourly
  archive. The detectable gains say how small an effect this rules out.
- **A candidate**: information exists beyond the baselines. Before any geometry is looked for, the
  candidate is registered as a hypothesis with its model fixed and tracked on paper only on hourly data from
  2026-12-01 on; the prices of January to November 2026 were read by H-004 to H-006.

Unit tests check the parts: the kernels' ranges, a kernel's output against a plain loop, the same features
in one process or several, rows that match the Takens track's baselines and labels with no hour of 2026,
and an evaluation that finds a planted gain and none where none was planted.

    python -m mmlab.mftda.ceiling run data/processed/B001_1h --out results/ceiling/forecast.json \
        --work data/interim/ceiling --workers 24 --fit-workers 4
