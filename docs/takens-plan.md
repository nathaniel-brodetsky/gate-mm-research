# Takens embeddings of six hourly series (plan)

Opened 2026-12-07. Each step is registered here before it runs.

## Question

Does a Takens embedding of the hourly series of a contract (its returns, their size, its range, volume,
trade count and taker-buy share), read with persistent homology, a correlation dimension and a
nearest-neighbour forecast, add to plain statistics of the same series in forecasting the contract's falls?

## Why

Every earlier embedding was fixed by hand and held returns only: the framework embeds 256 returns in three
dimensions at delay 1 ([mftda-plan.md](mftda-plan.md)), and the shape lab and the intraday track at delays
1, 2, 4 and 8 ([shape-plan.md](shape-plan.md), [intraday-plan.md](intraday-plan.md)). This track embeds five
more series and lets the data choose each delay and dimension. The prior is low: Takens' theorem
reconstructs deterministic dynamics, returns are close to noise with a changing scale, and every earlier
topology on them came down to volatility. A null here closes the question of the embedding's settings and
inputs on the hourly archive.

## Data

`data/processed/B001_1h`, hourly klines 2020–2025, the 10 contracts of the network and order-book tracks
(B-001 without EOSUSDT). No data from 2026.

- **Series**, one value an hour: the log return of the close; its absolute value; the range log(high / low);
  the log quote volume; the log trade count; the taker-buy share of the volume (taker-buy base volume over
  base volume).
- **Window.** The 256 hours before a decision at 00:00 UTC, with every hour present and every value finite.
  Each series is standardised within the window, so its embedding sees the shape, not the level or the
  scale; levels and scales are left to the baselines of step 2.

## Step 1: delay and dimension of each series (registered 2026-12-07)

Module `mmlab.mftda.takens`, command `select`, seed 20261222. It reads the windows of decisions before
2024-01-01 and no label: one delay and one dimension per series, fixed for every contract and every later
step.

- **Delay.** For each window, the mutual information of x[t] and x[t + lag], lags 1 to 24 hours, over 8
  equal-count bins, minus the same with the lagged copy shuffled (the estimator's bias); averaged over all
  windows of all contracts. If the excess at lag 1 is below 0.01 nats the series has no dependence to tune
  for and the delay is 1. Otherwise the delay is the first local minimum of the excess (Fraser and Swinney,
  1986), else the first lag at which it falls below 1/e of its value at lag 1, else 24.
- **Dimension.** With that delay, the share of false nearest neighbours (Kennel, Brown and Abarbanel, 1992:
  R_tol 10, A_tol 2, a neighbour at least 24 hours away) for m = 2 to 7, averaged over the windows. The
  dimension is the smallest m with at most 5% false, else the m with the fewest false neighbours: with 256
  points a noisy series never gets to 5%, and beyond a few coordinates its cloud is so sparse that the share
  rises again.
- **Output.** `results/takens/embedding.json`: per series the windows used, the mean excess curve, the mean
  share of false neighbours at each m, the delay and the dimension with the rule that gave each.

Unit tests check the rules on known cases: white noise has no excess and no low dimension; an AR(1) with
coefficient 0.9 has a large, decaying excess; the Hénon map has under 5% false neighbours in two dimensions
and many in one.

    python -m mmlab.mftda.takens select data/processed/B001_1h --out results/takens/embedding.json \
        --workers 10

## Step 2: the forecast test (outline; registered on its own before it runs)

- **Takens features**, from each series' embedding at its step-1 delay and dimension: H0 total; H1 total,
  longest, count and entropy; the correlation dimension (Grassberger and Procaccia: the slope of the log
  share of pairs closer than r over log r, on a fixed range of r); and the error of a nearest-neighbour
  forecast (Sugihara and May), the classic test of determinism in an embedding. The same five topology
  features and the correlation dimension for the joint cloud of the six standardised series, hour by hour.
- **Baselines**, from the same window, unstandardised: for each series its mean, standard deviation, last
  24 hours against the window mean, and autocorrelations at lags 1 and 24; for returns also EWMA volatility,
  realised volatility over 24 hours and 7 days, the return over 24 hours and 7 days, skewness and kurtosis.
- **Target**: the contract's own fall of 5% within a day, 10% within 7 days and 20% within 7 days, from
  hourly closes, pooled over the 10 contracts. Walk-forward by year 2021–2025, ridge logistic regression
  with its penalty chosen on the last fifth of the training decisions.
- **Rule**: gain = mean log-loss gain of baselines plus Takens features over baselines, interval from
  resampling whole months at 1 − 0.05/3. A cell is a candidate if its gain is at least 0.005 nats with its
  interval above zero and the model with Takens features beats a constant forecast of the training base
  rate. Every cell reports the smallest gain it could detect with 80% power.
- **After**: a candidate becomes an indicator with a fixed definition, registered as a hypothesis and
  tracked on paper only on hourly data from 2026-12-01 on; the prices of January to November 2026 were read
  by H-004 to H-006, so they are not a clean test. No candidate closes the track.
