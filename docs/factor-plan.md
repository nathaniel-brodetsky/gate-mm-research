# The market's part and a contract's own part of the width (pre-registration)

Status: registered 2026-12-19, before any statistic of this step was computed on a price.

## Question

The 11 contracts of B-001 move together. Is the width of the spectrum of a contract's 5-minute returns a
property of the common movement of the market, of what is left of the contract once that movement is taken
out, or of both? No paper asking this of the multifractal width was found (the search of 2026-12-18 covered
cross-correlation analyses of exchange rates and the dollar factor of Verdelhan, J. Finance 2018,
https://doi.org/10.1111/jofi.12587, not read in full; it was not exhaustive).

The step is descriptive. It forecasts nothing and names no candidate for trading.

## Data and windows

As in [sources-plan.md](sources-plan.md): `data/processed/B001_5m`, exploration 2020 to 2023, confirmation
2024 to 2025, no bar of 2026; windows of 16,384 returns on the same calendar grid; each return divided by
its contract's weekly rhythm estimated on the exploration years. These windows were read by the sources
step; this step reads them a second time, for a different question, and claims a replication across the two
periods, not a holdout.

A calendar window enters if at least 6 contracts have it whole.

## Decomposition, per calendar window

Each contract's returns are standardised within the window (mean 0, variance 1): z_i.

- **Factor**: f, the mean of z over the contracts of the window (one series per window).
- **Own part** of contract i: e_i = z_i - b_i f_i, where f_i is the mean of z over the *other* contracts and
  b_i the least-squares slope of z_i on f_i within the window. Leaving the contract out of its own factor
  keeps its noise from being counted as common.

Statistics: Delta alpha of the Gaussianised ranks (`gauss`, the statistic the sources step found stable;
the rule reads it) and of the series as it is (`raw`, reported) for z_i, e_i and f. Also reported: the
share of variance b_i explains (R^2), the mean correlation between the absolute own parts |e_i| of
different contracts (volatility that is shared although the returns are orthogonal to the factor), and the
widths read as shares on the curve of `results/mftda/calibration.json`.

## A planted check, run with the step

Synthetic markets of 10 contracts, 30 windows each, z_i = sqrt(0.5) c + sqrt(0.5) u_i:

- **A**: the common c a golden cascade, the own u_i noise;
- **B**: c noise, the u_i independent golden cascades;
- **C**: both golden.

The decomposition must find what was planted. With `top` the 97.5% quantile of the noise cell of the
calibration (0.154): in A the median factor width is above `top` and the median own width below it; in B
the reverse; in C both are above. If any of the three fails, the results on prices are recorded but not
interpreted.

A look at the design on synthetic series before registration (4 windows per case, seed 1) [синтетика]:
median factor and own widths 0.187 and 0.081 in A, 0.109 and 0.167 in B, 0.199 and 0.185 in C. The check
would hold; in B the own part clears `top` by 0.013 only, because half of each contract's variance there is
the common noise that the regression removes imperfectly.

## Rule (written before the run)

Intervals: 95% bootstrap intervals of a median over calendar windows (2,000 draws). Per period:

- **F1, factor against own part.** d_k = width(f) - median over contracts of width(e_i), one value per
  calendar window. "The factor is wider" if the interval of median(d) is above 0; "the own part is wider"
  if below 0.
- **F2, the own part by itself.** "The own part is multifractal by this measure" if at least half of the
  own-part windows are above `top`.
- **F3, what the regression removes.** median over windows and contracts of width(z_i) - width(e_i), with
  an interval resampling calendar windows; "taking the market out narrows the spectrum" if above 0.

A statement stands if it holds in both periods. Possible readings, fixed now:

- F1 factor wider, F2 fails: the width is the market's.
- F1 own part wider or undecided, F2 holds, F3 near 0: the width is each contract's own, and the market
  adds none.
- F2 holds and the correlation of the |e_i| is high: the returns' own parts are separate but their
  volatility is shared, so "own" is true of direction and not of activity.

## Expectation

F2 holds (the own parts keep a width above noise) and the |e_i| are correlated: volatility is market-wide
even where returns are not. No expectation on the sign of F1.

## Run

    python -m mmlab.mftda.factor data/processed/B001_5m --workers 24 --out results/mftda/factor.json

## Result

Not run yet.
