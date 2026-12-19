# From a width to a share: the calibration of the cascade estimator (pre-registration)

Status: registered 2026-12-19 (94d032f), before the run; run 2026-12-19 (d2d1fab). Synthetic only: no price
is read. Sets of 12 or more independent windows resolve a share near 0.618 from 0.55 and 0.70; a lognormal
cascade with nu^2 = 0.056 is as wide as the golden one.

## Why

The sources step ([sources-plan.md](sources-plan.md)) rejected the golden cascade on the spread of the
windows and left an observation it could not turn into a claim: the median width of the tail-free
(Gaussianised) 5-minute returns, 0.19 to 0.21, sits at the golden cascade's mean. Three references far
apart (p = 0.55, 1/phi, 0.70) cannot say which shares give such a width, how precisely a share can be read
off a set of windows, or whether a process that is not a binomial cascade gives the same width. A test on
data not read yet needs those three answers first, and needs its estimator fixed before the data.

## Design

Windows of 16,384 steps, seed 20261221, 2,000 windows per cell. Per window, Delta alpha of MF-DFA with the
module's settings, of the series as drawn (`raw`) and of its Gaussianised ranks (`gauss`), as in the
sources step.

- **Binomial cascades**: shares p = 0.50, 0.51, ..., 0.80 and the golden share 1/phi (32 cells).
- **Lognormal cascades**, the alternative: at each split each half's density is multiplied by an independent
  exp(nu g - nu^2 / 2), g standard normal; nu^2 = 0, 0.01, ..., 0.15 (16 cells). This is the discrete
  relative of the multifractal random walk, whose generator in `mmlab.mftda.processes` factorises an n by n
  matrix and cannot make windows this long. nu^2 = 0 is noise.

## What is fixed here for later steps

**The estimator.** The share of a set of windows is

    p_hat = the share at which the calibration's median `gauss` width equals the set's median `gauss` width,

by linear interpolation between neighbouring shares of the grid 0.50 to 0.80 (the golden cell is not used
as a node), after the medians are made non-decreasing in p by a running maximum. A width below the first
node gives 0.50, above the last 0.80. The estimator reads the calibration table of this run; any later
step that uses it names this file.

**Outputs.**

1. The table: per cell the mean, the standard deviation and the 2.5%, 50% and 97.5% quantiles of `gauss`
   and `raw`.
2. Resolution: for M = 12, 25, 50, 100 and 200 independent windows of a golden cascade, the 2.5% to 97.5%
   interval of p_hat over 2,000 draws of M windows from the golden cell; the same for p = 0.55, 0.60, 0.65
   and 0.70. Real windows are dependent, so real intervals are wider than these.
3. Not identifiable from the width: the nu^2 at which the lognormal cascade's median `gauss` width equals
   the golden cell's, by the same interpolation, and the 2.5% to 97.5% band of that lognormal cell next to
   the golden band.

## What would count, written now

- The estimator is usable for a share near 0.618 with M windows if its interval for the golden cell at
  that M lies inside 0.58 to 0.66, and the intervals for p = 0.55 and p = 0.70 at that M do not contain
  0.618. The smallest tested M that meets both is reported; if none does, the question "is the share
  0.618" is not asked of fresh data with this estimator.
- Whatever M is, a share read off the width says nothing about the kind of process: output 3 says which
  lognormal cascade is as good.

Nothing in this step is applied to a price. A step that applies p_hat to data registers its data, its
windows and its rule separately.

## Run

    python -m mmlab.mftda.calibration --workers 24 --out results/mftda/calibration.json

## Result (run 2026-12-19, d2d1fab)

`results/mftda/calibration.json`: 96,000 windows, 3 h 43 min on 28 processes [синтетика].

**1. The table.** The median `gauss` width rises from 0.095 at p = 0.50 to 0.456 at p = 0.80, by about
0.014 per 0.01 of share between 0.58 and 0.70. Around the golden share:

| Share | Median `gauss` | 2.5% to 97.5% | Median `raw` |
|---|---|---|---|
| 0.55 | 0.118 | 0.044 to 0.186 | 0.132 |
| 0.60 | 0.175 | 0.085 to 0.252 | 0.241 |
| 0.61 | 0.183 | 0.095 to 0.269 | 0.267 |
| 1/phi | 0.197 | 0.097 to 0.282 | 0.295 |
| 0.62 | 0.201 | 0.097 to 0.289 | 0.299 |
| 0.63 | 0.212 | 0.117 to 0.300 | 0.331 |
| 0.64 | 0.231 | 0.130 to 0.326 | 0.366 |
| 0.70 | 0.314 | 0.204 to 0.424 | 0.585 |

Below p = 0.53 the width is that of noise (0.093 to 0.104 against 0.095): a cascade that weak cannot be
seen at this length. One window says little: the band of a single share spans about 0.19, the distance
between the medians of p = 0.55 and p = 0.70.

**2. Resolution of p_hat**, 2.5% to 97.5% over sets of M independent windows:

| True share | M = 12 | 25 | 50 | 100 | 200 |
|---|---|---|---|---|---|
| 0.55 | 0.500 to 0.573 | 0.519 to 0.567 | 0.532 to 0.563 | 0.538 to 0.560 | 0.542 to 0.558 |
| 0.60 | 0.574 to 0.622 | 0.582 to 0.617 | 0.587 to 0.614 | 0.591 to 0.612 | 0.593 to 0.610 |
| 1/phi | 0.589 to 0.638 | 0.599 to 0.634 | 0.609 to 0.631 | 0.612 to 0.627 | 0.614 to 0.624 |
| 0.65 | 0.623 to 0.672 | 0.629 to 0.665 | 0.634 to 0.659 | 0.637 to 0.657 | 0.639 to 0.655 |
| 0.70 | 0.674 to 0.725 | 0.682 to 0.719 | 0.687 to 0.713 | 0.692 to 0.709 | 0.694 to 0.707 |

By the rule the estimator is usable from M = 12: the golden interval lies inside 0.58 to 0.66 and those of
0.55 and 0.70 exclude 0.618 at every tested M. What the rule did not ask and the table shows: the intervals
of 0.60 and 1/phi overlap up to M = 50 (0.587 to 0.614 against 0.609 to 0.631) and part only at M = 100.
Telling 0.618 from 0.60 or from 0.64 takes about 100 independent windows; telling it from 0.61 or 0.63
takes more than the 200 tested.

**3. Not identifiable from the width.** A lognormal cascade with nu^2 = 0.056 has the golden cascade's
median width. The nearest cell, nu^2 = 0.06: median 0.202, band 0.102 to 0.304; the golden cell: median
0.197, band 0.097 to 0.282. The two cannot be told apart by this statistic.

**What this means for a test on fresh data.**

- A share can be read off the Gaussianised width to about 0.01 with a hundred independent windows, if
  the series is a binomial cascade. A hundred windows of 16,384 five-minute bars are 15 years of one
  series; contracts that move together are not independent windows.
- A share of 0.618 could at best be reported as "p_hat is 0.62, give or take the interval". That 0.618
  is the golden ratio would carry no weight by itself: nothing here distinguishes it from 0.61 or 0.63,
  and a lognormal cascade with no share at all fits as well.
- The estimator is therefore a way to state the width of the tail-free series in a unit that has a
  meaning (the share of the equivalent binomial cascade), not a test of the golden ratio.
