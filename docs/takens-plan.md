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

### Step 1 result (run 2026-12-07, 8f05e04)

14,286 windows of decisions in 2020–2023, 1,405 to 1,450 per contract.

| Series | Excess information at lag 1, nats | Delay, hours | False neighbours at m = 2, 3, 4, 5, 6, 7 | Dimension |
|---|---|---|---|---|
| return | 0.0131 | 7 (first minimum) | 0.404, 0.180, 0.178, 0.215, 0.271, 0.344 | 4 (lowest share) |
| absolute return | 0.0117 | 7 (first minimum) | 0.439, 0.186, 0.155, 0.174, 0.209, 0.257 | 4 (lowest share) |
| range | 0.1136 | 7 (first minimum) | 0.408, 0.175, 0.151, 0.169, 0.205, 0.253 | 4 (lowest share) |
| log volume | 0.2371 | 7 (first minimum) | 0.394, 0.184, 0.195, 0.242, 0.321, 0.429 | 3 (lowest share) |
| log trade count | 0.2557 | 11 (first minimum) | 0.390, 0.188, 0.201, 0.255, 0.338, 0.456 | 3 (lowest share) |
| taker-buy share | 0.0050 | 1 (no dependence) | 0.415, 0.193, 0.196, 0.240, 0.309, 0.406 | 3 (lowest share) |

- **No series has a low dimension.** The share of false neighbours never comes near 5%: its lowest, 15–19% at
  three or four coordinates, rises again beyond them. A deterministic attractor of a few dimensions brings it
  near zero (the Hénon map of the unit tests: under 5% at two). What these embeddings hold is noise whose
  scale has structure, not a low-dimensional dynamics.
- **Dependence from hour to hour** is largest for volume and trade count (0.24–0.26 nats at lag 1), smaller
  for the range (0.11), small for returns and their size (0.012–0.013) and absent for the taker-buy share.
- **The minima that set the delays are shallow.** The excess falls slowly over the day, and the delay marks
  its first pause: for returns 0.0025 nats at 7 hours against 0.0027 at 8. The rule was fixed before the run
  and the delays stand.

Step 2 is registered before it runs.

## Step 2: the forecast test (registered 2026-12-07)

Module `mmlab.mftda.takens`, command `forecast`, seed 20261223. It reads `data/processed/B001_1h` up to
2025-12-31, no hour of 2026, and the delays and dimensions of step 1 from `results/takens/embedding.json`:
returns, their size and the range at delay 7 in 4 dimensions; log volume at 7 and log trade count at 11 in
3; the taker-buy share at 1 in 3.

- **Decisions**: every 00:00 UTC from 2020 to 2025 with a full window, for each contract.
- **Takens features (62).** For each series, from its standardised window embedded at its delay and
  dimension: H0 total, longest and entropy (the minimum spanning tree); H1 total, longest, count and entropy
  (Rips, after edge collapse); the correlation dimension, the slope of log C(r) over log r at the radii that
  hold 1%, 2%, 5%, 10% and 20% of the pairs of points at least 24 hours apart (Grassberger and Procaccia);
  and the nearest-neighbour error, the log of the mean squared error of a forecast of the hour after each
  point of the second half from its 5 nearest neighbours in the first half, over the variance (Sugihara and
  May). For the joint cloud of the six standardised series, hour by hour (256 points in 6 dimensions): the
  7 topology features and the correlation dimension.
- **Baselines (37)**, from the raw window: for each series its mean, standard deviation, mean of the last
  24 hours minus the window mean, and autocorrelations at lags 1 and 24; for returns also EWMA volatility
  (λ 0.94), realised volatility over 24 and 168 hours, the return over 24 and 168 hours, skewness and
  excess kurtosis.
- **Target**: the contract's own fall. Its cumulative hourly log return from the decision falls to
  log(1 − X) within H days, (H, X) = (1 day, 5%), (7 days, 10%), (7 days, 20%); no label if an hour is
  missing or the horizon runs past 2025.
- **Test**: pooled over the 10 contracts, walk-forward by year 2021–2025. Each year is forecast by a model
  fitted on the decisions whose labels end before it: ridge logistic regression on standardised columns,
  its penalty (0.001 to 10) chosen on the last fifth of the training decisions. Gain = mean log-loss gain
  of baselines plus Takens features over baselines; interval from 2,000 resamples of whole months at
  1 − 0.05/3.
- **Rule**: a cell is a candidate if its gain is at least 0.005 nats, its interval lies above zero and the
  model with Takens features has a lower log loss than a constant forecast of the training base rate.
- **Reported, not deciding**: Takens features alone against the baselines; for each series and for the
  joint cloud, the gain of its features alone added to the baselines; the gain by year; the smallest gain
  each cell could detect with 80% power; the decisions dropped for a feature that could not be computed.
- **After**: a candidate becomes an indicator with a fixed definition, registered as a hypothesis and
  tracked on paper only on hourly data from 2026-12-01 on; the prices of January to November 2026 were read
  by H-004 to H-006, so they are not a clean test. No candidate closes the track.

Unit tests check the parts on known cases: the correlation dimension of points on a line is near 1 and on a
plane near 2; the nearest-neighbour error of the Hénon map is far below zero and of noise near it; labels
match the network study's; no row or label reads 2026; a signal planted in one series' features is found
and credited to that series, and none is found where none was planted.

    python -m mmlab.mftda.takens forecast data/processed/B001_1h \
        --embedding results/takens/embedding.json --out results/takens/forecast.json \
        --features data/interim/takens_B001.parquet --workers 24

### Step 2 result (run 2026-12-08, 7237c8f)

21,486 decisions, 2,125 to 2,170 per contract; none dropped for a feature that could not be computed. In the
test years 2021–2025, 18,042 decisions carry a 1-day label and 17,934 a 7-day one.

| Cell | Events | Gain, nats (interval at 1 − 0.05/3) | Detectable | Log loss: constant, baselines, both | AUC: baselines, both, Takens alone |
|---|---|---|---|---|---|
| 5% in 1 day | 2,661 (14.7%) | −0.0011 (−0.0027, +0.0003) | 0.0020 | 0.4247, 0.3835, 0.3846 | 0.710, 0.705, 0.538 |
| 10% in 7 days | 4,771 (26.6%) | −0.0054 (−0.0119, +0.0012) | 0.0089 | 0.5904, 0.5528, 0.5582 | 0.643, 0.633, 0.509 |
| 20% in 7 days | 1,297 (7.2%) | +0.0013 (−0.0046, +0.0058) | 0.0070 | 0.2656, 0.2500, 0.2487 | 0.644, 0.663, 0.456 |

No candidate.

- **The null is precise for 1-day falls.** The test could have found a gain of 0.0020 nats, under half the
  bar, and the Takens features cost 0.0011. For 7-day falls it could have found only 0.007 to 0.009.
- **Alone, the Takens features are close to a constant forecast**: AUC 0.46 to 0.54, a log loss of 0.4243
  against 0.4247 for 1-day falls, and above the constant for 20% falls (0.2681 against 0.2656). The shape of
  the standardised windows, with level and scale removed, holds next to nothing about a coming fall.
- **No series stands out.** Each series' features added alone to the baselines change the log loss by
  −0.0019 to +0.0026 nats in every cell (the largest, the taker-buy share for 20% falls, is reported only),
  and the joint cloud by −0.0008 to −0.0002.
- **The models work**: the baselines beat the constant forecast in every cell, so the null is not a failure
  to fit.

The track is closed. With inputs beyond returns and with delays and dimensions chosen from the data, a
Takens embedding of the hourly series adds nothing measurable to plain statistics of the same series. With
step 1, where no series showed a low dimension, this fits the earlier tracks: what an embedding of market
series carries is their scale, and the baselines already hold it.
