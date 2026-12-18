# From a width to a share: the calibration of the cascade estimator (pre-registration)

Status: registered 2026-12-19, before the run. Synthetic only: no price is read.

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

## Result

Not run yet.
