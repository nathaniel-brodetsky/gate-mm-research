# The MF-TDA framework: where does it add information? (pre-registration)

Status: registered 2026-12-02, before any framework feature was computed on the test processes.
Target 1 closed 2026-12-02 by its rule: no gain over simple statistics (findings below). Target 1b
(long windows, amendment 1) closed 2026-12-02 by its rule: no gain either. The synthetic case for
the framework is closed. Real data: universe B-001 fixed (amendment 2) before any price is read.
Targets 2–6 are fixed here in outline and each gets its full rule (an `hypotheses/H-NNN` file)
before its data are loaded.

## Origin

The owner's 2025 description "Мультифрактально-топологический фреймворк для детекции рыночных режимов"
(v0.1, 2025-12-19): a feature vector of persistent homology and MF-DFA (its eq. 2.1) feeds XGBoost for
the direction of the next move; a "chaos filter" (spectrum width Delta alpha above a threshold of
0.85–0.90) forces cash; a state machine with hysteresis trades; walk-forward validation. The code is
lost; the features are rebuilt from the description in `mmlab.mftda`.

The results reported there are not reused as evidence: the adaptive walk-forward step chose the
thresholds on each fold's test window (look-ahead), part of the folds ran on a mock forecast after
XGBoost failed, the chaos filter had no simple filter to beat, and everything rests on one asset.

## Question

For which targets do the framework's features add information beyond simple statistics? Not "find a
target where it wins": a fixed list of targets, each with a baseline, a metric and a rule written
before its run, and all of them reported, the failures included.

Prior evidence: L^p norms of persistence landscapes rose before the 2000 and 2008 crashes (Gidea and
Katz, Physica A 2018, https://arxiv.org/abs/1703.04385) and before the 2018 crypto crash (Gidea et
al., https://arxiv.org/abs/1809.00695), but such norms track volatility and uncertainty
(https://arxiv.org/abs/2110.00098, https://arxiv.org/abs/2602.00383). The MF-DFA width is biased on
short series: a monofractal series still shows a non-zero width at 10^6 points
(https://arxiv.org/abs/2211.00728), and in crypto returns heavy tails and temporal correlations both
widen it (https://arxiv.org/abs/2510.13785). In this lab, topological features gave nothing over
simple statistics for a maker's regimes at the scale of seconds ([topology-plan](topology-plan.md)).

## Reconstruction choices (fixed now)

What the description leaves open, chosen before any run:

- Input: a window of n log returns, not standardised (as eq. 1.2–1.3). n = 256 (deciding), 128
  (sensitivity).
- Topology: delay embedding of dimension 3 and delay 1 (eq. 1.3); Vietoris–Rips filtration with
  Euclidean distances (GUDHI 3.13, edge collapse, which leaves H1 unchanged; tested); from the finite
  H1 bars, the total length (Sigma P1), the longest (max P1) and the persistence entropy (eq. 1.7).
- MF-DFA (eq. 1.8–1.12): q = −5..5 in steps of 1 (q = 0 by the logarithmic average); 8 log-spaced
  scales from 10 to n/4; linear detrending; segments from both ends; h(q) by least squares on
  log F_q(s); tau(q) = q h(q) − 1, alpha by second-order differences on the q grid; Delta alpha =
  max alpha − min alpha; alpha0 = alpha at q = 0.
- The vector: 3 topological + 11 h(q) + Delta alpha + alpha0 = 16 features.
- Baseline, simple statistics of the same window (11): standard deviation, skewness, excess kurtosis,
  largest |z|, share of |z| > 2, autocorrelation of returns at lags 1 and 2, variance ratio at 8,
  autocorrelation of |returns| at lags 1, 5 and 20.

## Targets

| # | Target | Data | Metric | Baseline |
|---|---|---|---|---|
| 1 | Identify the mechanism behind a window (7 processes, equal variance) | synthetic | test log loss | the 11 statistics |
| 2 | Drawdown risk: a fall of X% or more within the next N bars | Binance USDT-M klines, 4h and 1d, liquid coins | AUC and Brier score | realised volatility, GARCH(1,1), distance to a moving average |
| 3 | Next-period volatility | same | QLIKE | HAR-RV |
| 4 | A change of mechanism at equal variance: how fast is it seen | synthetic switches | delay at a fixed false-alarm rate | CUSUM on the 11 statistics |
| 5 | The chaos filter in a trend strategy | same as 2 | max drawdown and Sharpe ratio at equal time in the market | a volatility filter, a moving-average filter |
| 6 | Pausing a maker on Gate spot pairs | U-001 research pairs | pause gain (as [risk-plan](risk-plan.md)) | yesterday's realised volatility |

Common rules:

- Family-wise level 0.05 over the six targets: every deciding interval is a 1 − 0.05/6 (99.17%)
  interval (Bonferroni).
- Real data (targets 2, 3, 5): development 2020-01-01 to 2025-12-31; untouched holdout 2026-01-01 to
  2026-11-30, opened once per target after its rule is committed. Target 6 keeps the periods of
  D-002 (exploration up to 2026-10-31, test November 2026).
- A target's result counts only from its deciding run; variants are listed, not chosen among.

## Target 1: mechanisms at equal variance (`python -m mmlab.mftda.lab`)

Seven processes, all with unit unconditional variance (`mmlab.mftda.processes`): iid Gaussian
(reference), Student t (heavy tails), GARCH(1,1) (volatility clustering), Gaussian diffusion plus
Poisson jumps, the multifractal random walk (log-correlated volatility, genuinely multifractal), a
two-state volatility regime switch, and fractional Gaussian noise (linear long memory).

Strengths were set on the baselines alone (`--calibrate`, seed 999, 300 + 300 windows per class,
`results/mftda/calibration_256.json`) before any framework feature was computed on these processes:
each process against iid Gaussian reaches a baseline AUC near 0.80 at 256 steps, so the baselines are
neither blind nor perfect.

| process | strength | baseline AUC against Gaussian |
|---|---|---|
| Student t | 15 degrees of freedom | 0.80 |
| GARCH(1,1) | alpha 0.06, persistence 0.97 | 0.82 |
| jumps | 10% of the variance, intensity 0.02 | 0.83 |
| multifractal random walk | lambda^2 0.01, scale 512 | 0.84 |
| regime switch | volatility ratio 1.4, spells of 64 steps | 0.74 |
| fractional Gaussian noise | H = 0.55 | 0.79 |

(At strengths typical of markets the baselines already separate most of these perfectly: lambda^2 =
0.03 gives 0.99, 4 degrees of freedom 1.00.)

Design: 500 windows per process to fit (seed 20261202) and 500 to test (seed 20261203); multinomial
ridge logistic regression (L2 = 0.001, standardised columns) on the baselines, the framework, both,
and a null control (the baselines plus 16 columns of noise). Stratified bootstrap over test windows,
2,000 draws.

**Rule.** The framework adds information beyond simple statistics if, at 256 steps, adding its 16
features to the baselines lowers the test log loss by at least 0.02 nats and the lower end of the
99.17% interval of that gain is above 0. The null control must not pass (if it does, the test is
broken and decides nothing). The 128-step run and everything below are descriptive.

Reported with it: accuracy; the framework alone against the baselines; per process, the one-vs-rest
AUC with and without the framework (where it helps, if anywhere); Delta alpha by process (its level
for iid Gaussian windows is the finite-size bias the chaos filter's threshold sits on), its rank
correlation with the window's standard deviation (is the chaos filter a volatility filter?) and its
AUC against iid Gaussian.

What the outcomes mean:

- Passes: the vector carries information about the mechanism that simple statistics miss; the
  processes where the gain sits say which real-data targets to expect most from.
- Fails: on processes whose mechanism is known, the vector adds nothing to simple statistics; targets
  2–6 still run as registered, with low expectations.

## Target 1: findings (2026-12-02)

Runs, all reported (`results/mftda/`): the deciding run at 256 steps (`synthetic_256.json`; a serial
rerun gives the same file), the 128-step check (`synthetic_128.json`) and the finite-size table of
Delta alpha (`finite_size.json`, `--finite-size`: 300 windows per process and length, seed 20261212).

**Rule: fails.** At 256 steps, adding the 16 framework features to the 11 statistics changes the test
log loss by +0.0006 nats, 99.17% interval [−0.0059, +0.0074] (needed: at least 0.02 and above 0)
[синтетика]. Accuracy goes from 0.383 to 0.381 (chance: 0.143).

| model (256 steps) | test log loss | accuracy |
|---|---|---|
| the 11 statistics | 1.6046 | 0.383 |
| the 16 framework features | 1.8958 | 0.219 |
| both | 1.6040 | 0.381 |
| null control: statistics + 16 noise columns | 1.6207 | 0.375 |

- The null control works: 16 noise columns cost 0.016 nats [0.009, 0.024]. The framework's columns
  are not pure noise (they win back that cost) but add nothing the statistics do not already carry.
  Alone they lose 0.291 nats [0.258, 0.325] to the statistics.
- By process, the one-vs-rest AUC moves by −0.004 to +0.001. There is no process where the framework
  helps, including the two it is built for: the multifractal random walk (0.733 → 0.734) and
  fractional Gaussian noise (0.857 → 0.856).
- At 128 steps: −0.0020 nats [−0.0068, +0.0027].

**Delta alpha.** At 256 steps it averages 0.27 (sd 0.15) on iid Gaussian windows and 0.29–0.36 on the
others; alone it tells a process from Gaussian noise with an AUC of 0.53–0.64 (best: the
multifractal random walk). Within a process its rank correlation with the window's standard deviation
is −0.02 to +0.16: it is not a disguised volatility measure here, it is mostly estimation noise.

| window | iid Gaussian: mean | 99% quantile | share above 0.85 | MRW: mean | share above 0.85 |
|---|---|---|---|---|---|
| 128 | 0.38 | 0.98 | 3.0% | 0.47 | 9.7% |
| 256 | 0.28 | 0.66 | 0% | 0.37 | 0.7% |
| 512 | 0.22 | 0.47 | 0% | 0.29 | 0% |
| 1,024 | 0.17 | 0.35 | 0% | 0.26 | 0% |
| 4,096 | 0.13 | 0.23 | 0% | 0.21 | 0% |

Most of the width at the lengths a filter uses is finite-size bias: it shrinks with the window even
for iid noise, and the processes separate only at long windows (at 4,096 steps GARCH and the MRW
average 0.22 and 0.21 against 0.13). A chaos threshold of 0.85 either fires on noise (3% of pure-noise
windows at 128 steps) or is never reached by these processes (256 steps and more). If it fired in the
2025 runs, what triggered it is something these processes lack (heavier tails, non-stationarity) or
short windows; targets 2–5 can tell which.

**What this means.** At the window lengths a regime filter uses, the framework's vector re-measures,
with more noise, what simple statistics measure. Target 1 is closed. Targets 2–6 stay registered, with
low expectations. Open, not run (it needs its own registration first): windows of 2,048 steps and
more, where Delta alpha starts to separate mechanisms (minute returns over days, for instance).

## Amendment 1 (2026-12-02): target 1b, long windows (`python -m mmlab.mftda.long_lab`)

Written after target 1 and before any multifractal feature was computed on the processes below.
Target 1 found Delta alpha mostly finite-size noise at 256 steps, with the processes separating only
from about 2,048 steps. Target 1b asks whether the multifractal part of the vector adds information
on long windows (2,048 steps: minute returns over 1.4 days, hourly returns over 85 days).

Changes from target 1, all fixed now:

- Windows of 2,048 steps (deciding) and 4,096 (sensitivity, decides nothing).
- The framework side is its multifractal part: h(q) for q = −5..5, Delta alpha and alpha0 (13
  features). The topological part is left out: Rips H1 of 2,046 points takes about 36 s a window
  (~70 hours for the test), and it added nothing at 256 steps.
- The baseline gets simple statistics at the lags the MF-DFA scales reach (up to n/4 = 512):
  autocorrelation of |returns| at lags 50 and 200 and the variance ratio at 64, 14 statistics in all.
  The gain over the 11 statistics of target 1 is reported as well (it decides nothing).
- The strengths were set again on the 14 statistics alone (`--calibrate`, seed 999, 300 + 300
  windows, `results/mftda/calibration_2048.json`): Student t 40 degrees of freedom (AUC 0.84 against
  Gaussian), GARCH alpha 0.015 (0.80), jumps 3% of the variance (0.76), MRW lambda^2 0.002 (0.87),
  regime ratio 1.2 (0.80), fGn H = 0.52 (0.83).
- Seeds 20261204 (fit) and 20261205 (test), 500 windows per process each.
- The family now has seven tests: target 1b and every target not yet run use 1 − 0.05/7 (99.29%)
  intervals.

**Rule.** The multifractal features add information on long windows if, at 2,048 steps, adding them
to the 14 statistics lowers the test log loss by at least 0.02 nats and the lower end of the 99.29%
interval of that gain is above 0. The null control (the 14 statistics plus 13 noise columns) must
not pass.

- Passes: a long-window target on real data goes first among targets 2–5 (minute or hourly returns).
- Fails: the multifractal part adds nothing even where Delta alpha separates the processes; the
  synthetic case for the framework is closed.

## Target 1b: findings (2026-12-02)

Runs (`results/mftda/`): the deciding run at 2,048 steps (`long_2048.json`; a serial rerun gives the
same file) and the 4,096-step check (`long_4096.json`).

**Rule: fails.** At 2,048 steps, adding the 13 multifractal features to the 14 statistics changes the
test log loss by −0.0001 nats, 99.29% interval [−0.0053, +0.0050] [синтетика].

| model | 2,048 steps: log loss | accuracy | 4,096 steps: log loss | accuracy |
|---|---|---|---|---|
| the 14 statistics | 1.5856 | 0.380 | 1.3146 | 0.488 |
| the 13 multifractal features | 1.9162 | 0.198 | 1.9008 | 0.204 |
| both | 1.5857 | 0.379 | 1.3122 | 0.490 |
| null control: 14 statistics + 13 noise columns | 1.5919 | 0.373 | 1.3245 | 0.486 |
| the 11 statistics of target 1 | 1.5936 | 0.372 | 1.3285 | 0.480 |
| the 11 statistics + the multifractal features | 1.5882 | 0.381 | 1.3194 | 0.487 |

- By process, the one-vs-rest AUC moves by −0.002 to +0.002 at 2,048 steps (−0.003 to +0.002 at
  4,096).
- At 4,096 steps the gain is +0.0024 [−0.0025, +0.0074].
- Over the 11 short-lag statistics of target 1 the multifractal features do add a little: +0.0053
  [−0.0004, +0.0110] at 2,048 steps and +0.0091 [+0.0031, +0.0147] at 4,096, below 0.02 in both. Three
  more simple statistics (|returns| autocorrelation at lags 50 and 200, variance ratio at 64) take all
  of it: what MF-DFA sees on long windows is long-lag dependence that plain autocorrelations see too.
- At strengths where the 14 statistics reach an AUC of about 0.80, Delta alpha alone tells a process
  from Gaussian noise with an AUC of 0.50–0.58 (0.52–0.61 at 4,096 steps).

**What this means.** On processes whose mechanism is known, neither the full vector on windows of
128–256 steps nor its multifractal part on windows of 2,048–4,096 steps adds information to simple
statistics. The synthetic case for the framework is closed. Real data can still differ (heavier
tails, non-stationarity, events these processes lack): targets 2–6 remain registered, at 1 − 0.05/7.

## Amendment 2 (2026-12-02): the real-data universe B-001

Written before any Binance price was read; it replaces "liquid coins" in the targets table.

- Source: Binance USD-M futures hourly klines from the public archive (data.binance.vision), monthly
  files checked against their SHA-256 files (`mmlab.data_ingestion.binance_archive`; no keys). Paths,
  format and the S3 listing were checked on 2026-12-02 by reading two BTCUSDT files: 2020-01 has no
  header row, 2025-12 has one; times are in milliseconds.
- Universe B-001: every USDT-quoted symbol in the archive's monthly-klines listing (delisted contracts
  included) whose 1h file for 2020-01 exists, i.e. the USD-M perpetuals trading in the archive's first
  month. Contracts delisted later stay in for the months they traded. 4h and 1d bars are built from
  the 1h bars.
- Development data, 2020-01 to 2025-12, is downloaded now. The holdout, 2026-01 to 2026-11, is not:
  the client refuses months from 2026-01 unless a registered hypothesis is named, and it is opened
  only with the owner's explicit approval, once per target.

## Target 2: exploration on the development months (`python -m mmlab.mftda.binance_explore`)

Exploration first, as in the main lab: the rule of H-005 (bar size, horizon, fall, threshold) is fixed
from it and committed before the holdout is downloaded. Nothing in it reads 2026.

- Decisions: every day at 00:00 UTC, for every symbol of B-001, from windows of 256 log returns of 4h
  bars (43 days) and of 1d bars (256 days) built from the hourly klines; only windows of 257
  consecutive complete bars; windows with more than a tenth of zero returns (stale prices) dropped.
- Features: the 11 statistics of target 1 plus EWMA volatility (lambda 0.94) and the gap of the log
  close to the window's mean log close (13 in all; EWMA stands in for GARCH(1,1) here), and the 16
  framework features.
- Events: the hourly lows fall below the decision close by at least 5% within 1 day, 10% within 7
  days, or 20% within 7 days (each hour of the horizon present).
- Models: logistic, pooled over symbols, walk-forward by calendar year (fit on every earlier decision
  whose label window ends before the year; test years 2021–2025). AUC, Brier score, log loss; the gain
  in log loss of both over the statistics with a bootstrap over calendar months (all symbols of a month
  together: falls come market-wide), 99.29% intervals; a null control with noise columns.

## Target 2: exploration findings (2026-12-03)

Universe B-001 holds 11 of the 935 USDT symbols listed: ADA, BCH, BTC, EOS (until its delisting in
2025-05), ETC, ETH, LINK, LTC, TRX, XLM, XRP. The hourly data are complete but for one 120-hour gap
shared by LTC, TRX, XLM and XRP (`results/binance/B001_summary.csv`). From
`results/mftda/binance_explore.json`, about 19,000 decisions per cell, test years 2021–2025
[бэктест]:

| bars, horizon, fall | events | AUC: statistics / framework / both | gain of both over statistics, nats (99.29%) |
|---|---|---|---|
| 4h, 1 day, 5% | 21.4% | 0.707 / 0.677 / 0.706 | −0.0003 [−0.0020, +0.0013] |
| 4h, 7 days, 10% | 32.4% | 0.642 / 0.652 / 0.640 | −0.0044 [−0.0149, +0.0042] |
| 4h, 7 days, 20% | 10.0% | 0.672 / 0.669 / 0.666 | −0.0061 [−0.0126, −0.0004] |
| 1d, 1 day, 5% | 21.5% | 0.667 / 0.564 / 0.653 | −0.0079 [−0.0165, −0.0014] |
| 1d, 7 days, 10% | 32.6% | 0.618 / 0.572 / 0.607 | +0.0014 [−0.0183, +0.0239] |
| 1d, 7 days, 20% | 10.1% | 0.633 / 0.543 / 0.604 | −0.0096 [−0.0435, +0.0186] |

- Adding the framework to the statistics helps in no cell; the null control costs 0.0005–0.0088.
- Alone, the framework has a lower log loss than the statistics in the four weekly cells (4h: 0.600
  against 0.612 at 10%, 0.309 against 0.313 at 20%; 1d: 0.628 against 0.654, 0.340 against 0.353),
  yet the two together do worse than either. With 1d bars every model of weekly falls does worse
  than a constant forecast at the test years' own event share (0.631 at 10%, 0.327 at 20%): there
  the models are miscalibrated across market regimes rather than informative.
- Before anything is registered, `detail` asks whether the framework's edge alone is more than noise
  (an interval for framework against statistics), measures every model against a constant forecast
  fitted on the training years, and repeats the comparison over ridge penalties of 0.001 (as
  registered), 0.1, 1 and 10. All of it on the development years; nothing opens 2026.

### Target 2: detail (2026-12-03)

From `results/mftda/binance_detail.json`: with each model at its own best ridge penalty (of 0.001,
0.1, 1, 10), adding the framework to the statistics changes the log loss by −0.0036 to +0.0029 nats
(five cells of six negative). The framework's lead alone came from the registered ridge of 0.001,
too weak on real data: at 0.1 the statistics improve (for example 0.654 to 0.613, weekly 10% falls
from 1d bars) and beat the framework alone in five cells; in the sixth the framework leads by 0.002.
The positive "both − statistics" gains printed for ridges of 1 and 10 compare against over-penalised
statistics. **Target 2 is closed at exploration**: no cell is worth the holdout, and no H-005 is
registered for it. Lesson for any later registered test on real data: the ridge is chosen on the
development years.

## Targets 3 and 5: exploration on the development years (`python -m mmlab.mftda.binance_targets`)

Same features and decisions as target 2; nothing reads 2026.

- Target 3, volatility: the realized variance of the next 7 days (squared hourly log returns),
  forecast in logs by HAR-RV (last day, week and month of daily realized variance), HAR plus the 13
  statistics, HAR plus the 16 framework features, and HAR plus both; ridge regression over penalties
  0, 0.01, 0.1, 1 (each model at its best); walk-forward by year; QLIKE, gains with the month
  bootstrap at 99.29%. Framework windows from 4h and from 1d bars, separately.
- Target 5, the chaos filter: cash while Delta alpha is above 0.85 (the description's threshold) or
  above each contract's 80% or 90% quantile of the earlier years, inside buy-and-hold and inside a
  trend rule (long while the close is above its 200-day mean); an equal-weight portfolio of B-001,
  2021–2025, 0.05% per unit of turnover, funding ignored. Compared with a volatility filter (EWMA
  volatility above its own earlier-years threshold, set to the same cash share in the earlier years)
  and with 200 random filters at the chaos filter's realised cash share per contract: Sharpe ratio
  and maximum drawdown, the chaos-minus-volatility differences with a bootstrap over calendar months.
  Delta alpha itself is reported too: its quantiles on real windows, how often it exceeds 0.85, and
  its rank correlation with EWMA volatility.

### Targets 3 and 5: findings (2026-12-03)

From `results/mftda/binance_vol.json` and `binance_filter.json` [бэктест]:

- Target 3, volatility: no gain. With 4h windows HAR-RV scores a QLIKE of 0.2853 and HAR plus the
  framework 0.2815 (+0.0038, 99.29% interval [−0.0144, +0.0255]); with 1d windows every addition does
  worse than HAR alone (framework −0.0121 [−0.0387, +0.0054]). Added to HAR plus the statistics, the
  framework makes things worse with both window kinds (−0.0042 and −0.0116).
- Delta alpha on real windows is far wider than on the synthetic processes: median 0.62 (4h windows)
  and 0.58 (1d), 90% quantile 0.94 and 0.89; 17.8% and 13.0% of windows are above 0.85. Its rank
  correlation with EWMA volatility is −0.05 and −0.19: it is not a disguised volatility measure.
- Target 5, the chaos filter, 12 variants (two bases, three thresholds, two window kinds): its
  Sharpe ratio exceeds the volatility filter's at the same cash share in all 12 (by +0.08 to +0.29),
  no interval excluding 0. It does not cut drawdowns: the portfolio still falls 67–82% (82% unfiltered),
  while inside the trend rule the volatility filter falls 50–62%. Against random filters its Sharpe
  ranks high (56–97% of draws), but those random filters switched daily and paid turnover the chaos
  filter does not: they are replaced by the chaos filter's own spells shifted in time (`rotate`).

## Target 7: three-class direction (`binance_targets direction`)

The 2025 description's own task, asked for on 2026-12-03: down / middle / up for the next 1 and 7 days,
cut at each contract's terciles of its earlier years (so about a third each, chance 33.3%), predicted
by multinomial logistic regression on the 13 statistics, the 16 framework features, or both, each at
its best ridge of 0.001, 0.1, 1, 10; walk-forward by year 2021–2025; accuracy over chance and the
differences between models with the month bootstrap at 99.29%. Exploration on the development years
only.

### Target 7 and target 5 again: findings (2026-12-03)

From `results/mftda/binance_direction.json` and `binance_filter.json` [бэктест]:

- Three classes: every model beats 33.3% (statistics 35.5–41.8%, framework 37.0–40.0%, both
  36.9–41.8% over the four cells), but the framework trails the statistics in three cells (4h windows,
  next day: −1.77% [−2.89%, −0.63%]) and leads only for 1d windows and 7 days (+1.48% [−2.95%,
  +5.68%]). The middle class holds 37–38% of the test decisions against a third in training: later
  years were calmer. Most of the accuracy is likely the size of the move (a calm day stays calm), not
  its sign; the ratio run below splits the two.
- Target 5 against the chaos filter's own cash spells shifted in time (same lengths, same share, same
  turnover): its Sharpe ratio beats 37–90% of the shifted copies, its drawdown 0–69%; none of the 12
  variants beats 95% of them. Its timing carries no information. Target 5 is closed.

## E(D) / Delta alpha (`python -m mmlab.mftda.binance_ratio`)

Asked for on 2026-12-03, after the results above: the H1 persistence entropy over the spectrum width,
from the cached features, as log(E / Delta alpha). Alone, added to the statistics, and added to the
framework (whose linear models cannot form the ratio of two of its columns); on the six drawdown cells
of target 2 and the four direction cells of target 7, with the direction split into sign (up against
down among the extreme classes, against 50%) and size (AUC of the extreme classes against the middle).
Exploration only; anything it finds is registered and tested on 2026 before it counts.

### E(D) / Delta alpha: findings (2026-12-03)

From `results/mftda/binance_ratio.json` [бэктест]:

- The ratio is Delta alpha turned upside down: its rank correlation with Delta alpha is −0.998 for
  both window kinds, with the entropy +0.22 (4h windows) and +0.07 (1d). The H1 entropy barely moves
  from window to window; the denominator decides.
- Drawdown risk: alone it scores no better than a constant forecast (AUC 0.49–0.57); added to the
  statistics or to the framework it moves the log loss by −0.0008 to 0.0000 nats.
- Three classes split into sign and size: among the decisions whose return fell in the up or down
  class, every model calls the sign at 49.2–52.5%, every interval holding 50% (the framework below
  50% in all four cells). The accuracy above a third is the size of the move: the AUC of extreme
  against middle is 0.56–0.63 for the statistics, 0.53–0.61 for the framework, 0.52–0.56 for the
  ratio. No model here knows the direction; the framework knows the size less well than the
  statistics.

Next, asked for on 2026-12-03 ("give entropy more weight"): `--variant entropy`, log E alone and log E
with log Delta alpha as two columns (the model picks E^a / Delta alpha^b), alone and with the
statistics. This is the third feature built after seeing results; whatever it finds is a candidate for
2026, not a finding.

### Entropy weighting: findings, and a correction (2026-12-04)

From `results/mftda/binance_entropy.json` [бэктест]: log E alone scores as a constant forecast on
drawdown risk (AUC 0.47–0.52); log E with log Delta alpha (the model's own E^a / Delta alpha^b) gains
at most +0.003 nats over a constant, every interval holding 0, and −0.0009 to +0.0001 added to the
statistics.

Correction to the sign part of the last two runs: it was measured against 50%, but in the test years
large falls outnumbered large rises (52.1–54.8% of the large moves were falls), so a call of "down"
every time scores 52.1–54.8%. No model, in either run, reaches that in any cell (the best: 52.2%
against 52.3%, 4h windows, next day). The one interval above 50% (log E with log Delta alpha, 4h
windows, next day: 52.2% [50.4%, 54.2%]) is that imbalance, not knowledge of direction. Later runs use
balanced accuracy (the mean of the hit rates on rises and on falls), which is 50% for any call blind to
the future.

Why the framework cannot see direction: every feature of its vector is unchanged when a window's
returns change sign (MF-DFA removes each segment's trend and squares the rest; the delay embedding of
−r is the point reflection of that of r, with the same distances). Checked on a skewed, trending
window: h(q), Delta alpha and alpha0 equal to the last digit, Rips distances equal, skewness
+0.42 → −0.42.

## h(2) structure and direction (`python -m mmlab.mftda.binance_hurst`), registered before its run

The owner's hypothesis (2026-12-04): h(2) is structure, and the more structure, the better the chance
of reading direction. h(2) says whether a move tends to go on or to turn, so the call needs the sign of
the move: "up" when sign(trend) × (h(2) − 0.5) > 0, the trend being the window's gap of the last log
close to its mean (b_ma_gap), h(2) from the same window.

- Decisions split into least / middle / most structure by the earlier years' terciles of
  |h(2) − 0.5| (walk-forward by year 2021–2025); all decisions, and the large moves only (outer
  terciles of each symbol's earlier returns); 4h and 1d windows; the next 1 and 7 days.
- Measured per group: balanced accuracy of the rule, of plain momentum and of plain reversal; the AUC
  of the score sign(trend) × (h(2) − 0.5); bootstrap over calendar months, 99.29% intervals.
- Candidate, in a cell: the most-structure group's balanced accuracy above 50%, above the
  least-structure group's, and above both plain momentum and plain reversal, each interval clear of
  the line. A candidate is registered and tested once on 2026; otherwise the direction question is
  closed.

### h(2) structure: findings (2026-12-04)

From `results/mftda/binance_hurst.json` [бэктест]: no cell of eight is a candidate. The most-structure
group's balanced accuracy is 47.2–52.4%, every interval holding 50%; its edge over the least-structure
group runs from −1.04% to +3.51%, every interval holding 0. Even the most-structure tercile sits close
to a random walk: its median |h(2) − 0.5| is 0.10–0.11.

| window, horizon | moves | decisions | most structure: balanced accuracy | most − least |
|---|---|---|---|---|
| 4h, 1 day | all | 19,396 | 49.2% [46.6%, 51.7%] | −0.97% [−3.75%, +1.84%] |
| 4h, 1 day | large | 12,237 | 49.9% [46.5%, 53.1%] | +0.12% [−3.51%, +3.61%] |
| 4h, 7 days | all | 19,341 | 47.7% [43.7%, 51.9%] | −0.95% [−5.03%, +3.25%] |
| 4h, 7 days | large | 12,039 | 47.2% [41.4%, 53.4%] | −1.04% [−6.37%, +5.09%] |
| 1d, 1 day | all | 18,649 | 50.4% [48.8%, 52.2%] | −0.22% [−2.32%, +2.12%] |
| 1d, 1 day | large | 11,571 | 51.1% [49.1%, 53.1%] | +0.45% [−2.61%, +3.67%] |
| 1d, 7 days | all | 18,599 | 50.7% [47.6%, 53.6%] | +1.40% [−2.10%, +4.75%] |
| 1d, 7 days | large | 11,536 | 52.4% [48.7%, 56.2%] | +3.51% [−1.47%, +8.29%] |

h(2) of a 256-bar window, paired with the sign of the trend, does not say which way the next move
goes. The direction question is closed.

## Conclusion of the study (2026-12-04)

- No target was found where the framework adds information beyond simple statistics of the same
  window: synthetic targets 1 and 1b (+0.0006 and −0.0001 nats against a bar of 0.02), Binance
  targets 2, 3, 5 and 7, and the three probes asked for after them (E(D) / Delta alpha, entropy
  weighting, h(2) structure).
- Direction is out of the vector's reach by construction: every feature is unchanged when the
  window's returns change sign (`tests/test_mftda_features.py` checks it).
- Targets 4 (change detection) and 6 (pausing a Gate maker) were not run: they rest on the same
  features, and every result above says these re-measure what the statistics measure.
- No candidate was registered, so the holdout 2026-01 to 2026-11 stays untouched; using it needs a new
  hypothesis, registered here before any of it is downloaded.

## Target 8: boosted trees (`python -m mmlab.mftda.binance_boost`), registered before its run

Asked for on 2026-12-04, after the conclusion above: every model so far was linear, while the 2025
framework fed its vector to XGBoost. Trees can use interactions a linear model cannot (a wide spectrum
together with high volatility, say). They cannot undo the sign symmetry: alone, the framework still
cannot see direction; with the statistics it can add only through interactions with them.

- Data and cells: the cached windows of B-001; the six drawdown cells of target 2 and the four
  three-class direction cells of target 7; walk-forward by calendar year 2021–2025; in each cell every
  model is scored on the same decisions.
- Models: XGBoost 3.4.1 (CPU, histogram method) on the 13 statistics, on the 16 framework features and
  on both; learning rate 0.03, minimum child weight 20, leaf L2 1, no row or column sampling, 4
  threads, seed 20261211. Tuning inside each training set only: its last 20% of decisions validate
  (earlier ones train where their label ends before the first of them); the depth (2, 3 or 4) and the
  number of rounds (early stopping, patience 50, at most 2,000) with the lowest validation log loss are
  refitted on the whole training set. Beside them, ridge logistic regression on the statistics at its
  best ridge, as before.
- Measure: test log loss (binary for drawdowns, three classes for direction); the gain is the
  statistics' loss minus that of both, both boosted; month-block bootstrap, 2,000 draws, 1 − 0.05/10 =
  99.5% intervals (10 cells).
- Candidate, in a cell: a gain of at least 0.005 nats with its interval above 0. Reported, not
  deciding: AUC, accuracy, sign balanced accuracy among the outer classes, size AUC, the framework alone
  against the statistics, boosting against the linear model.
- A candidate is registered and tested once on 2026; the holdout is downloaded only with the owner's
  written permission. With none, the framework is closed for nonlinear models too, and the conclusion
  above stands.

### Target 8: findings (2026-12-04)

From `results/mftda/binance_boost.json` [бэктест], log loss with boosted trees on the statistics (S),
on S plus the framework (S + F) and on the framework alone (F), and ridge on S at its best ridge:

| cell | S | S + F | F | ridge S | gain of S + F over S (99.5%) |
|---|---|---|---|---|---|
| 4h, 1 day, 5% | 0.4702 | 0.4701 | 0.4881 | 0.4727 | +0.0001 [−0.0015, +0.0016] |
| 4h, 7 days, 10% | 0.6041 | 0.6030 | 0.6000 | 0.6017 | +0.0011 [−0.0026, +0.0062] |
| 4h, 7 days, 20% | 0.3203 | 0.3148 | 0.3109 | 0.3011 | **+0.0055 [+0.0001, +0.0123]** |
| 1d, 1 day, 5% | 0.4770 | 0.4811 | 0.5253 | 0.4871 | −0.0041 [−0.0073, −0.0013] |
| 1d, 7 days, 10% | 0.6082 | 0.6077 | 0.6274 | 0.6132 | +0.0005 [−0.0056, +0.0054] |
| 1d, 7 days, 20% | 0.3259 | 0.3264 | 0.3360 | 0.3138 | −0.0005 [−0.0048, +0.0037] |
| direction 4h, 1 day | 1.0732 | 1.0734 | 1.0831 | 1.0740 | −0.0002 [−0.0023, +0.0018] |
| direction 4h, 7 days | 1.0910 | 1.0902 | 1.0870 | 1.0893 | +0.0007 [−0.0022, +0.0035] |
| direction 1d, 1 day | 1.0882 | 1.0863 | 1.0970 | 1.0904 | +0.0019 [−0.0005, +0.0051] |
| direction 1d, 7 days | 1.1011 | 1.0937 | 1.0974 | 1.0939 | +0.0074 [−0.0004, +0.0161] |

One candidate: 4h windows, a fall of 20% within 7 days, just past the bar (0.005) and the interval.
It is weak in two ways: boosted trees on S are poor in that cell (AUC 0.561; early stopping kept 1 and 5
trees in 2021 and 2022), and ridge on S alone beats both boosted models (0.3011 against 0.3148). In the
cell of 1d windows and a 5% fall within 1 day the framework makes boosted trees worse. Sign balanced
accuracy stays at 46.8–52.0%. Boosting beats ridge on S in two drawdown cells with 1d windows (1 day and
7 days, 10%) and in two direction cells.

The candidate is registered as H-004 (`hypotheses/H-004-boosted-framework-drawdown.md`) and tested once
on 2026 by `python -m mmlab.mftda.h004`: the level is fixed on development data first (`lab`), then the
months 2026-01 to 2026-11 are downloaded under H-004 and scored (`test`).

### H-004: result (2026-12-04)

Rejected on its one test (`hypotheses/H-004-boosted-framework-drawdown.md`, Results). The level was
fixed on 2021–2025 and pushed before 2026 was downloaded (α = 5%, size 3.1%, power 35.8%). On 3,280
decisions of 2026-01 to 2026-11 (147 falls), boosted trees with the framework do worse than without
it: G = −0.0027 nats, p = 0.72. The holdout 2026-01 to 2026-11 is used.

The study ends here: under linear models and under boosted trees, on synthetic data and on Binance
perpetuals, the framework adds no information that survives a test on data not used to choose it.
