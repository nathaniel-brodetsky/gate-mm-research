# Where the width of the spectrum comes from, and the golden cascade, on 5-minute bars (pre-registration)

Status: registered 2026-12-18, before any statistic of this step was computed on a price.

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

## Result

Not run yet.
