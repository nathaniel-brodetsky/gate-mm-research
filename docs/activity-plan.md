# Is the width one shared activity? (pre-registration)

Status: registered 2026-12-19, before any statistic of this step was computed on a price.

## Question

The factor step ([factor-plan.md](factor-plan.md)) found the same width in the market's common movement and
in every contract's own part, and found the sizes of the own parts correlated across contracts. One account
fits: a single volatility process, shared by the market, scales everything. If so, dividing a contract's
own part by the activity of the *other* contracts at the same time should leave noise. If a contract's own
part has a multifractal structure of its own, the division should leave it in place.

The step is descriptive. It forecasts nothing and names no candidate for trading.

## Data and windows

Exactly those of the factor step: `data/processed/B001_5m`, 2020 to 2023 and 2024 to 2025, no bar of 2026,
calendar windows of 16,384 returns with at least 6 whole contracts, the same weekly rhythm divided out, the
same standardisation, the same own parts e_i. This is a third reading of these windows; the step claims a
replication across the two periods, not a holdout.

## The division

For contract i, the market's activity is

    A_i(t) = the mean over the other contracts j of |e_j|, averaged over the 12 bars centred on t (one hour),

and the divided own part is d_i = e_i / A_i. The contract's own size never enters its divisor. A divisor of
zero is replaced by the smallest positive value of that divisor in the window.

Statistic: Delta alpha of the Gaussianised ranks, as in the two steps before, of e_i (`own`) and of d_i
(`after`). Gaussianising matters here: a ratio has heavy tails of its own, and the ranks ignore them.

## A planted check, run with the step

Synthetic markets of 10 contracts, 30 windows each:

- **S, shared**: one golden cascade as the common volatility of noise series with a common return factor;
- **B, own**: the planted B of the factor step (common noise, own parts independent golden cascades);
- **N, none**: noise with a common return factor.

With `top` the 97.5% quantile of the noise cell of the calibration (0.154), the method is valid if: in S at
least half of the `own` windows are above `top` and at most 10% of the `after` windows are; in B the median
of own - after lies within 0.02 of 0; in N at most 10% of the `after` windows are above `top`. If any
fails, the results on prices are recorded and not interpreted.

A look at the design on synthetic series before registration (6 windows per case, 3 contracts each, seed 7)
[синтетика]: median `own` and `after` 0.191 and 0.096 in S, 0.160 and 0.166 in B, 0.082 and 0.089 in N.
Averaging over 1 bar or 48 bars instead of 12 gave the same picture (S 0.097 and 0.106, B 0.160 and 0.160).
The 12 bars were fixed after this look and before any price.

## Rule (written before the run)

Intervals: 95% bootstrap intervals of a median, resampling calendar windows (2,000 draws). Per period:

- **A1.** median(own - after) > 0 with its interval above 0: the division narrows the spectrum.
- **A2.** The share of `after` windows above `top`.

Verdict, if it is the same in both periods:

- *the width is the shared activity*: A1 holds and A2 is at most 0.10;
- *partly*: A1 holds and A2 is above 0.10; reported with it, the removed fraction
  (median own - median after) / (median own - the noise cell's median);
- *the width is the contract's own*: A1 does not hold.

If the two periods disagree, the verdict is *not settled*.

## Expectation

*Partly*, with most of the excess over noise removed.

## Run

    python -m mmlab.mftda.activity data/processed/B001_5m --workers 24 --out results/mftda/activity.json

## Result

Not run yet.
