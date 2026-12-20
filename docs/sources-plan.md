# Where the width of the spectrum comes from, and the golden cascade, on 5-minute bars (pre-registration)

Status: registered 2026-12-18 (49b7ea3), before any statistic of this step was computed on a price; run
2026-12-19 (106912c). Order in time, nonlinear structure and heavy tails each widen the spectrum in both
periods; the distribution is the main source; the golden cascade is rejected by the rule, on the spread of
the windows and not on their centre.

## Question

On windows long enough for MF-DFA to mean something ([cascade-plan.md](cascade-plan.md): 16,384 steps),

1. what makes the width Delta alpha of 5-minute returns: the heavy tails of their distribution, their
   linear correlations, or the organisation of volatility in time?
2. is that width the width of the cascade that splits mass in the golden ratio?

The step is descriptive. It forecasts nothing and names no candidate for trading.

## What is known

Earlier tracks measured Delta alpha on windows of 128 to 4,096 steps and found it mostly estimation noise
([mftda-plan.md](mftda-plan.md)); none used windows this long, and none separated the sources. In the
literature the sources are disputed: shuffling tests put the width down to tails (Barunik et al., Physica A
2012, https://doi.org/10.1016/j.physa.2012.03.037), while Kwapien et al. (Phys. Rev. E 2023,
https://doi.org/10.1103/PhysRevE.107.034139) argue that the width of a shuffled series is an artifact of
its length and that only temporal correlations make a series multifractal; for BTC and ETH Drozdz et al.
(Future Internet 2025, https://doi.org/10.3390/fi17100470) report correlations as the main source. None of
the three was read in full. The golden-cascade question is the owner's; no paper asking it was looked for.

## Data

`data/processed/B001_5m`: 5-minute klines of the 11 contracts of universe B-001, 2020-01 to 2025-12, already
on disk (intraday-plan.md, step 1). No file is downloaded and no bar of 2026 is read. The 256-step windows
of these bars were read by the intraday track; their 16,384-step widths were not computed before.

- **Periods.** Exploration 2020-01-01 to 2023-12-31; confirmation 2024-01-01 to 2025-12-31. There is no
  untouched year of these contracts left (the prices of 2026-01 to 2026-11 were read by H-004 to H-006), so
  the confirmation years stand in for a holdout and the step claims no more than a replication.
- **Windows.** 16,384 returns (about 57 days), on one calendar grid for all contracts, starting one bar
  after the start of each period: 25 windows in the exploration years, 12 in the confirmation years. A
  window enters for a contract if all its bars are present and at most 10% of its returns are zero.
- **Rhythm of the week.** Each return is divided by the mean absolute return of its contract in the same
  5-minute slot of the week (2,016 slots), estimated on the exploration years alone and used unchanged in
  the confirmation years. Without this the weekly rhythm of volatility would widen the spectrum by itself.

## Statistics

Delta alpha of MF-DFA with the module's settings (q = -5..5, 8 scales from 10 to n/4, linear detrending) of
five series per window:

- `real`: the returns after the division above;
- `shuffle`: a random permutation of them (the distribution alone);
- `iaaft`: an iterated amplitude-adjusted Fourier surrogate (the distribution and the linear correlations;
  `mmlab.mftda.shapes.iaaft`, 100 iterations);
- `gauss`: the returns replaced by Gaussian quantiles of their ranks (their order in time kept, their tails
  removed);
- synthetic references at the same length, 200 windows each: cascades with p = 0.5 (noise), 0.55, 1/phi
  and 0.70 (`mmlab.mftda.cascades`), each passed through the same `gauss` map.

## Rule (written before the run)

Intervals are 95% bootstrap intervals of a median, resampling calendar windows (all contracts of a window
together, 2,000 draws), because contracts move together.

**Sources.** In each period, for the paired differences per window:

- **T, temporal structure.** median(real - shuffle) > 0 with its interval above 0.
- **N, nonlinear structure.** median(real - iaaft) > 0 with its interval above 0.
- **H, heavy tails.** median(real - gauss) > 0 with its interval above 0.

A statement stands if it holds in both periods. Reported with them: the share of shuffled windows above the
97.5% quantile of synthetic noise (whether tails alone widen the spectrum at this length), and the two
medians median(real - shuffle) and median(shuffle) - mean(noise), read as the parts due to order in time
and to the distribution. The larger is named the main source only if the interval of their difference
excludes 0 in both periods.

**The golden cascade**, on the `gauss` widths (real and synthetic then share one distribution of values
and differ only in how they are ordered in time). In each period:

- **G1.** At least 80% of the real windows lie inside the 2.5% to 97.5% band of the golden cascade (95% is
  expected if they were golden cascades; 80% leaves room for their dependence).
- **G2.** At most 50% lie inside the band of p = 0.55 and at most 50% inside the band of p = 0.70.

Verdict: *rejected* if G1 fails in either period; *consistent with the golden cascade* if G1 and G2 hold
in both; otherwise *not distinguishable from its neighbours*. By the passport, "consistent" would not show
a cascade: any process with a width inside the band passes.

**A check of the design, made on synthetic series before registration** (60 windows per share, seed 1)
[синтетика]: the Gaussian map narrows the cascades (golden mean 0.206, band 0.133 to 0.304) and their bands
overlap more than as drawn: 37% of the p = 0.55 windows and 33% of the p = 0.70 windows fall inside the
golden band (4.5% and 0% as drawn, cascade-plan.md). G2 therefore has little power, and "consistent" would
be a weak statement; "rejected" keeps its meaning. Reported beside the rule, not deciding: the share of
`real` widths inside the bands of the cascades as drawn.

## Expectation

T and N hold; H holds or is small; the temporal part is the larger. The golden cascade is rejected or not
distinguishable.

## Run

    python -m mmlab.mftda.sources data/processed/B001_5m --out results/mftda/sources.json

## Result (run 2026-12-19, 106912c)

`results/mftda/sources.json`. Exploration: 234 windows on 25 calendar windows, 11 contracts. Confirmation:
120 windows on 12 calendar windows, 10 contracts (EOSUSDT has no whole window after 2023) [бэктест].

| | Exploration 2020 to 2023 | Confirmation 2024 to 2025 |
|---|---|---|
| Median width: real | 0.473 | 0.490 |
| shuffle | 0.368 | 0.391 |
| iaaft | 0.364 | 0.406 |
| gauss | 0.191 | 0.207 |
| T: real - shuffle | +0.101 (+0.083 to +0.126) | +0.081 (+0.058 to +0.146) |
| N: real - iaaft | +0.118 (+0.094 to +0.136) | +0.080 (+0.045 to +0.136) |
| H: real - gauss | +0.267 (+0.238 to +0.321) | +0.273 (+0.221 to +0.380) |
| Distribution part: median(shuffle) - mean(noise) | +0.277 | +0.299 |
| Order part minus distribution part | -0.160 (-0.213 to -0.122) | -0.198 (-0.329 to -0.095) |
| Shuffled windows above the noise's 97.5% | 0.987 | 1.000 |
| `gauss` inside the band of p = 0.5 / 0.55 / golden / 0.70 | 0.256 / 0.397 / 0.795 / 0.526 | 0.183 / 0.258 / 0.725 / 0.592 |
| `real` inside the bands as drawn (reported) | 0.000 / 0.000 / 0.261 / 0.628 | 0.000 / 0.000 / 0.275 / 0.492 |

Synthetic references under the Gaussian map, mean and 2.5% to 97.5% band, 200 windows each [синтетика]:
noise 0.092 (0.027 to 0.154), p = 0.55 0.117 (0.048 to 0.176), golden 0.201 (0.121 to 0.268), p = 0.70
0.311 (0.186 to 0.404).

**Sources.**

- **T, N and H stand**: each interval is above 0 in both periods.
- **The distribution is the main source**, against the expectation written above. A shuffled window,
  which keeps nothing but the values, already has a width of 0.37 to 0.39 where noise of the same length
  has 0.09, and 99% to 100% of the shuffled windows lie above the noise. Order in time adds 0.08 to 0.10 on
  top. The interval of the difference of the two parts is below 0 in both periods.
- The surrogate that keeps the linear correlations is no wider than the shuffle (0.364 against 0.368,
  0.406 against 0.391): what order adds is nonlinear, the organisation of volatility, not autocorrelation
  of returns.
- With the tails removed and the order kept (`gauss`) the width is 0.19 to 0.21, about twice the noise.
  This is the part that does not depend on the distribution of values.

Read with the literature: on these bars, at this length, both schools describe a part of the picture. Most
of the measured width is produced by the heavy tails of a finite window, as the shuffling tests say; the
part that survives the removal of the tails is real, is due to order in time, and is smaller.

**The golden cascade: rejected by the rule.** G1 fails in both periods: 79.5% and 72.5% of the Gaussianised
windows lie inside the golden band, where the rule asks for 80%. G2 fails as well (52.6% and 59.2% inside
the band of p = 0.70). The exploration share misses the bar by two windows in 234 (186 inside, 188 needed); the confirmation share
misses it clearly.

**An observation, not registered, and not a result.** The rejection comes from the spread of the windows,
not from where they sit. The median Gaussianised width is 0.191 and 0.207; the golden cascade's mean is
0.201. The median of every contract lies inside the golden band in both periods (0.164 to 0.222 in the
exploration years, 0.176 to 0.234 in the confirmation years). But single windows scatter more than
windows of one fixed cascade do: a quarter to a fifth of them also fit plain noise and more than half fit
p = 0.70. What this does and does not say:

- It says the typical width of the tail-free series is near 0.20 at this length, the same in both periods.
- It does not say the series is a cascade: any process with that width passes (cascade-plan.md), a
  multifractal random walk with a suitable intermittency included.
- It does not single out 0.618: the references are three shares far apart, and a width of 0.19 to 0.21
  lies between those of p = 0.55 and p = 0.70 for a range of shares that this step did not measure.
- It was seen after the run. To become a claim it needs a rule written first and data not read yet: an
  estimate of the share with an interval, on a fine grid of shares, on another market or on bars after
  2026-12-01.

## Note added 2026-12-19, after the calibration ([calibration-plan.md](calibration-plan.md))

The verdict above stands as registered. It is fragile, and this is recorded so that it is not read as more
than it is. The golden band of this step came from 200 synthetic windows (0.121 to 0.268). The calibration
drew 2,000 and its band is wider at the lower end (0.097 to 0.282); a 2.5% quantile of 200 draws rests on
five windows. Against the calibration's bands, a reading made after both runs and not registered [бэктест]:

| | Exploration | Confirmation |
|---|---|---|
| `gauss` inside the band of p = 0.50 | 0.252 | 0.183 |
| p = 0.55 | 0.462 | 0.325 |
| golden | 0.885 | 0.833 |
| p = 0.70 | 0.406 | 0.458 |

With these bands G1 and G2 would both hold and the verdict would read "consistent with the golden
cascade", which the design check called a weak statement. So the step neither rejects nor supports the
golden cascade; the rule's 80% sat within the noise of its own reference. Two things do not depend on the
bands: the windows scatter more than those of one cascade (standard deviation of the `gauss` width 0.090
and 0.167, against 0.047 for the golden cell), and the median width, 0.191 and 0.207, reads as a share of
0.614 and 0.625 on the calibration's curve. With 25 and 12 calendar windows that is a share between about
0.59 and 0.65 (the calibration's intervals at M = 25 and M = 12, taken as a rough guide because the
contracts of one calendar window move together).

## Note 2026-12-20: spot, 2018-06 to 2019-12

The statements of this step were tried on unread Binance spot prices ([spot-plan.md](spot-plan.md), run
1646614). The width of the real returns is again mostly tails and distribution (`gauss` median 0.187
against 0.19 to 0.21 here), and the temporal and nonlinear differences have the registered signs. The
registered claim that the distribution is the main source is not confirmed: the interval of the order
part minus the distribution part reaches +0.006 on 4 calendar windows, with the point estimate at -0.047.
