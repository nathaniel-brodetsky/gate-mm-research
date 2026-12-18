# MF-DFA on binomial cascades: the passport (pre-registration)

Status: registered 2026-12-18 (20cae47), before the first run of `mmlab.mftda.cascades`; run 2026-12-18
(12a6733). The width meets A and B at 16,384 steps only, and overshoots the known value (C fails).

## Question

The seven test processes of [mftda-plan.md](mftda-plan.md) include the multifractal random walk, but none is
a multiplicative cascade, the textbook "fractal inside a fractal", whose spectrum is known exactly. Two
questions follow, both synthetic (no price is read):

1. On a process with a known answer, how long must a window be before the module's MF-DFA tells a cascade
   from noise, and one cascade from its neighbours?
2. Can it single out the cascade that splits mass in the golden ratio? This decides whether the question
   "is the width of a price series that of the golden cascade?" may be asked of real data at all.

## The process

The binomial cascade on 2^k steps: the unit mass of the whole interval is split between its halves in the
shares p and 1 - p (which half gets p is drawn at random), and so on down to single steps. The density mu
has mean 1. Returns are r_t = sqrt(mu_t) eps_t with eps iid N(0, 1): unit variance, uncorrelated, with a
volatility that is a cascade. p = 0.5 gives iid Gaussian returns.

Known answers. For the masses, tau(u) = -log2(p^u + (1 - p)^u), and the spectrum of the measure has width
log2(p / (1 - p)). For the returns, in the convention of `mmlab.mftda.multifractal` (tau(q) = q h(q) - 1),
q h(q) = 1 + tau(q / 2), so h(2) = 1/2 for every p, and the full width of the returns' spectrum is half the
width of the measure's.

Three values of p are named: 0.55, the golden share 1/phi = 0.618..., and 0.70. The golden cascade splits
each interval's mass in the ratio phi : 1. Its measure has width log2(phi) = 0.694 and its returns, over
all q, 0.347; over q = -5..5 on the grid of the module, less (the run prints the value).

## Statistics

Per window, from MF-DFA with the module's settings (q = -5..5, 8 scales from 10 to n/4, linear detrending):

- `mfdfa_width`: Delta alpha, the statistic of every earlier track;
- `mfdfa_spread`: h(0.5) - h(5), which uses positive moments only.

## A barcode estimator, dropped before registration

A second estimator was drafted for this step and is not part of it. The path was read at strides s; Z_q(s)
was the sum of the lengths of its H0 sublevel bars (`mmlab.topology.persistence.swing_bars`) to the power
q, and h_bar(q) = (slope of log Z_q(s) on log s + 1) / q. Its first unit test, before any passport run, gave
h_bar(2) = 0.38 on Gaussian random walks (20 paths of 8,192 steps, seed 8) where 0.5 is the answer
[синтетика]. The reason is in the design, not the sample: the number of bars longer than x falls as
x^(-1/H), so for q >= 1/H the sum is carried by the few longest bars, which do not depend on the stride
(the p-variation threshold of Picard, Ann. Probab. 2008, https://doi.org/10.1214/07-AOP388, not read in
full). Moments below 1/H remain usable but span too little of the spectrum. A design on the durations
between swings of a fixed size avoids this; it is close to the directional-change scaling laws known for
exchange rates, needs its own reading of that literature and its own registration, and is left for a later
step.

## Design

Seed 20261218. Windows of 1,024, 4,096 and 16,384 steps; 200 windows per process and length. Processes:
cascades with p = 0.5, 0.55, 1/phi, 0.70; fractional Gaussian noise with H = 0.3 and 0.7 (monofractal
controls, at 1,024 and 4,096 steps only: their generator factorises an n by n matrix).

## Rule (written before the run)

For each statistic, at 16,384 steps:

- **A, detects.** At least 80% of the golden windows lie above the 97.5% quantile of the p = 0.5 windows.
- **B, resolves the neighbours.** At most 20% of the p = 0.55 windows and at most 20% of the p = 0.70
  windows lie inside the 2.5% to 97.5% band of the golden windows.
- **C, is near the known value.** The mean over the golden windows is within 25% of the theoretical value
  of that statistic.

A statistic that meets A and B is usable for the golden-cascade question on real series of that length;
one that also meets C measures what it is meant to. The same three shares are reported at 1,024 and 4,096
steps; the minimal window of a statistic is the shortest tested length at which it meets A and B.

**D, sanity on monofractal paths.** At 4,096 steps the mean h(2) of MF-DFA is within 0.05 of H for
H = 0.3, 0.5 (the p = 0.5 cascade) and 0.7.

If no statistic meets A and B at 16,384 steps, the golden-cascade question is not asked of real data with
these estimators.

## Run

    python -m mmlab.mftda.cascades --out results/mftda/cascade_passport.json

## Result (run 2026-12-18, 12a6733)

`results/mftda/cascade_passport.json`; 200 windows per process and length [синтетика].

| Steps | Statistic | A: golden above the noise's 97.5% | B: p = 0.55 inside the golden band | B: p = 0.70 inside | Golden mean | Known value |
|---|---|---|---|---|---|---|
| 1,024 | width | 0.515 | 0.775 | 0.325 | 0.350 | 0.188 |
| 1,024 | spread | 0.635 | 0.935 | 0.400 | 0.075 | 0.044 |
| 4,096 | width | 0.885 | 0.415 | 0.080 | 0.316 | 0.188 |
| 4,096 | spread | 0.870 | 0.790 | 0.095 | 0.064 | 0.044 |
| 16,384 | width | 1.000 | 0.045 | 0.000 | 0.292 | 0.188 |
| 16,384 | spread | 0.950 | 0.590 | 0.015 | 0.061 | 0.044 |

- **Width (Delta alpha): A and B hold at 16,384 steps, C fails.** Every golden window lies above the noise,
  and 4.5% of the p = 0.55 windows and none of the p = 0.70 windows fall inside the golden band. The mean,
  0.292, is 55% above the known 0.188 (allowed: 25%). The minimal window is 16,384 steps: at 4,096 the
  width detects the cascade (0.885) but 41.5% of the p = 0.55 windows pass for golden.
- **Spread (h(0.5) - h(5)): A holds, B and C fail.** At 16,384 steps 59% of the p = 0.55 windows fall inside
  the golden band. It has no minimal window among the tested lengths.
- **D holds.** At 4,096 steps the mean h(2) is 0.303, 0.500 and 0.695 for H = 0.3, 0.5 and 0.7.
- **The overshoot is finite-size bias, and it does not vanish at these lengths.** Noise itself (p = 0.5,
  known width 0) averages 0.173, 0.119 and 0.096 at the three lengths, and the golden cascade 0.350, 0.316
  and 0.292. The excess of the golden mean over the noise mean (0.177, 0.197, 0.196) is close to the known
  0.188; this was not a registered statistic and is reported as an observation only.

**What this means.**

- The golden-cascade question may be asked of real series with the width, on windows of 16,384 steps or
  more, and only by comparing a series with synthetic cascades of the same length run through the same
  estimator. Comparing an estimate with the formula would be wrong by half.
- It may not be asked on windows of 4,096 steps or fewer: there the estimator cannot tell 0.618 from 0.55.
- The spread adds nothing to the width and is dropped.
- A match of a real series with the golden band would still not show a cascade: the band is 0.187 to 0.393
  wide at 16,384 steps, and any process with a width in that range falls inside. The test can reject the
  golden cascade; it cannot confirm it against processes that are not cascades.
