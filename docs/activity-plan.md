# Is the width one shared activity? (pre-registration)

Status: registered 2026-12-19 (74fe1e1), before any statistic of this step was computed on a price; run
2026-12-19 (e10bef3). The planted check holds. Verdict: partly. Dividing by the market's activity removes
42% and 37% of the own parts' excess over noise; the rest stays.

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

## Result (run 2026-12-19, e10bef3)

`results/mftda/activity.json`. The windows of the factor step: 24 and 12 calendar windows, 231 and 120
rows [бэктест]. Noise at this length: median 0.095, `top` 0.154 [синтетика].

| | Exploration | Confirmation | Planted S | B | N |
|---|---|---|---|---|---|
| Median `own` | 0.175 | 0.187 | 0.201 | 0.171 | 0.095 |
| Median `after` | 0.141 | 0.153 | 0.095 | 0.178 | 0.097 |
| A1: own - after | +0.042 (+0.037 to +0.050) | +0.034 (+0.018 to +0.053) | +0.102 | -0.005 | -0.004 |
| `own` above noise | 0.680 | 0.717 | 0.807 | 0.650 | 0.027 |
| A2: `after` above noise | 0.394 | 0.492 | 0.030 | 0.707 | 0.027 |
| Removed fraction | 0.42 | 0.37 | 1.00 | -0.09 | |

**The planted check holds** [синтетика]: a shared cascade of volatility is removed whole (0.201 to 0.095,
3% of windows left above noise), own cascades are left in place (0.171 to 0.178), noise stays noise.

**Verdict: partly, in both periods.** A1 holds: the division narrows the spectrum, with intervals well
above 0. A2 is 0.39 and 0.49, far above the 0.10 that would mean nothing is left. The division removes
42% and 37% of the excess of the own parts' width over noise. The expectation written above ("most of the
excess removed") was wrong: less than half goes.

**Reading.** The own part of a contract has two layers of about equal weight.

- One is the market's: an activity common to the contracts at the scale of an hour. It is what made the
  own parts' sizes correlate in the factor step, and it accounts for about four tenths of their excess
  width.
- The other survives the division: a median width of 0.141 and 0.153 (shares of 0.571 and 0.583 on the
  calibration's curve), with 39% and 49% of windows above noise. By the planted market B this is what a
  structure of the contract's own looks like under this method.

**What the step does not settle.**

- The divisor is the activity of 6 to 10 other contracts averaged over an hour. A common activity that is
  faster than an hour, or that this average measures with error, is not fully removed, and what it leaves
  would be counted as the contract's own. In the planted market S the common volatility is exactly common
  and the divisor averages 9 series; real contracts load on the market's activity unequally. The surviving
  layer is therefore an upper bound on what is the contract's own.
- "Own" here means "not shared at the same time by the other ten contracts", not "unrelated to the
  market": a contract that follows the market's activity with a delay would keep its width.
- Nothing here says the surviving structure is a cascade or that its share is special
  (calibration-plan.md).

## Note 2026-12-20: spot, 2018-06 to 2019-12

On unread Binance spot prices ([spot-plan.md](spot-plan.md), run 1646614) the division by the shared
hourly activity takes the own part from 0.142 to 0.091, the noise median, and 8% of the windows stay above
the ceiling, against 39% and 49% here: predictions P10 and P11 failed. On these 4 calendar windows the
own part is shared activity; the surviving layer found on the perpetual contracts is not confirmed.
