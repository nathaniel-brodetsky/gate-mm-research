# The market's part and a contract's own part of the width (pre-registration)

Status: registered 2026-12-19 (fa6a57c), before any statistic of this step was computed on a price; run
2026-12-19 (8a5a080). The planted check holds. The factor and the own parts are equally wide; the own parts
are above noise; taking the market out does not narrow the spectrum; the sizes of the own parts are
correlated across contracts.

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

## Result (run 2026-12-19, 8a5a080)

`results/mftda/factor.json`. Exploration: 24 calendar windows (one of the 25 has fewer than 6 whole
contracts), 231 rows, 7 to 11 contracts a window. Confirmation: 12 calendar windows, 120 rows, 10 contracts
a window [бэктест].

**The planted check holds** [синтетика]. Median `gauss` widths of factor and own part: A 0.158 and 0.097,
B 0.092 and 0.165, C 0.172 and 0.174, against `top` = 0.154. The decomposition finds a cascade where one
was put and nowhere else. The margins are small in A and B (0.004 and 0.011), as the look before
registration warned.

| | Exploration | Confirmation | Planted A | B | C |
|---|---|---|---|---|---|
| Median `gauss`: series | 0.190 | 0.207 | 0.119 | 0.115 | 0.162 |
| own part | 0.175 | 0.187 | 0.097 | 0.165 | 0.174 |
| factor | 0.185 | 0.184 | 0.158 | 0.092 | 0.172 |
| As shares: series / own / factor | 0.614 / 0.600 / 0.611 | 0.625 / 0.613 / 0.611 | | | |
| F1: factor - own | +0.018 (-0.017 to +0.036) | -0.005 (-0.039 to +0.015) | +0.063 | -0.077 | -0.001 |
| F2: own parts above noise | 0.680 | 0.717 | 0.027 | 0.580 | 0.683 |
| Factor windows above noise | 0.750 | 0.833 | 0.533 | 0.000 | 0.667 |
| F3: series - own | +0.013 (-0.004 to +0.028) | +0.013 (-0.002 to +0.029) | +0.027 | -0.052 | -0.011 |
| Median R^2 | 0.663 | 0.653 | 0.450 | 0.449 | 0.450 |
| Correlation of the absolute own parts | 0.216 | 0.181 | 0.009 | 0.020 | 0.019 |
| Median `raw`: series / own / factor | 0.472 / 0.412 / 0.470 | 0.490 / 0.439 / 0.491 | | | |

- **F1: neither is wider.** The interval of factor minus own part contains 0 in both periods.
- **F2 holds.** 68% and 72% of the own-part windows are above the noise; their median width, 0.175 and
  0.187, reads as a share of 0.600 and 0.613.
- **F3 does not hold.** Taking the market out narrows a contract's spectrum by 0.013 in both periods, with
  intervals that contain 0.
- The market explains two thirds of a contract's variance (R^2 0.66 and 0.65), and what is left is as wide
  as what was removed.
- **The sizes of the own parts move together**: correlation 0.22 and 0.18 between the absolute own parts of
  different contracts, against 0.01 to 0.02 in the synthetic markets, whose own parts are independent by
  construction.

**Reading, by the list fixed above.** The second and third readings both apply: the width is not the
market's alone (F1 undecided, F2 holds, F3 near 0), and the own parts are separate in direction but not in
activity. Of the three planted markets the real one looks like C: the same width in the common part and in
every own part. The simplest account that fits is one volatility process shared by the whole market, which
scales the common movement and each contract's own movement alike; the regression on returns removes the
common direction and leaves that shared activity in place. The step does not test this account: the plan
did not fix a threshold for the correlation of the absolute own parts, and it did not take the common
activity out. A step that divides each own part by a market-wide volatility and asks whether the width
survives would test it.

What the step does not say: that the own parts are cascades (calibration-plan.md, output 3), or that the
share 0.60 to 0.61 is special (the same file, output 2).

## Note 2026-12-20: spot, 2018-06 to 2019-12

On unread Binance spot prices ([spot-plan.md](spot-plan.md), run 1646614) the factor and own parts have
the registered relation (factor minus own -0.026, correlation of absolute own parts 0.148), but only 37%
of the own parts are above the noise ceiling, against 68% and 72% here: prediction P6 failed.
