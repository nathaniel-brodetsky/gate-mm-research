# Circulation in the states of the book: a calibration on a planted chain

Status: step 1 registered 2026-12-29, before the calibration was run. No market data are read in this step.

## Why

The persistent homology of the top of the book was tested in [gatebook-plan.md](gatebook-plan.md). Step 7
there found that the zero-dimensional summaries of the path are activity (0.91 to 0.97 of their variance
explained by trees on plain columns) and that the longest one-dimensional bars are not (0.42 for the path,
0.07 for the cloud). That is a statement about what plain columns do not explain, not a forecast: on the
held-out months the one cell that survived the twin check failed (H-007, gain -0.0040 nats).

An untested reading of those longest bars is circulation: a loop that the book goes round in one
direction, as against a loop that it goes out and back along. The persistence of a Rips complex does not
see direction ([mftda-plan.md](mftda-plan.md) already records that the framework is blind to direction by
construction), so a loop in it may be nothing more than a quote that bounces and returns. Circulation has
its own measure: the net flow of the transitions between states, which on a chain of states is the
probability current. For a stationary chain that current has no gradient part (it has no divergence), so
all of it is rotational, and its entropy production is positive exactly when detailed balance is broken
(Jiang, Lim, Yao and Ye, Mathematical Programming, 2010, <https://doi.org/10.1007/s10107-010-0419-x>, on
the Hodge decomposition of flows on graphs; not read in full).

This step asks one thing and nothing about markets: if a cycle is planted in a chain of 75 states, can the
estimators that a later step would use find it from windows of the length that the data allow, and how
large is their bias when there is none?

## What is fixed before the run

**States.** The 5 x 3 x 5 grid of the book states (change of the mid in ticks, spread, imbalance), 75
states. No data decide the grid in this step.

**Reversible chain.** P[u, v] proportional to g_u g_v exp(-d(u, v) / 1.5), d the city-block distance on the
grid, g_u = exp(0.5 z_u) with z_u standard normal from seed 20261229. Symmetric weights, so the chain is
reversible and its entropy production is zero.

**Planted cycle.** The rim of the 5 x 5 square of (mid change, imbalance) at the middle spread, 16 states,
neighbours on the grid. Every edge along the rim is multiplied by 1 + a forward and divided by 1 + a
backward, the rows are normalised. Strengths a = 0, 0.5, 1, 2. The entropy production per step of each
chain is computed exactly from its stationary distribution: 0, 0.0092, 0.0281, 0.0777 nats (computed on
2026-12-29 before this document was written; the chain was not simulated).

**Windows.** Paths started from the stationary distribution, of N = 3,000 transitions (1,000 windows per
strength) and N = 30,000 (300 windows per strength). The sizes of the windows are the two cases of the
data: 3,000 events and ten times as many.

**Estimators.** (1) The plug-in entropy production per step: the sum over the pairs of states u < v seen
at least once of (N_uv - N_vu) / N times ln((N_uv + 1/2) / (N_vu + 1/2)). (2) A z-score: the sum over the
pairs seen of (N_uv - N_vu)^2 / (N_uv + N_vu) has, if every pair is crossed in either direction with
probability a half independently, mean 1 and variance 2 - 2 / (N_uv + N_vu); z is the sum minus the
number of pairs, over the root of the sum of the variances. A window is called irreversible when z > 1.645.

**What was and was not run before this registration.** The unit tests ran on small chains and short
paths. One timing run of 50 windows of 3,000 and 10 of 30,000 transitions was made to estimate the cost;
its output was not read. The calibration at full size was not run.

## Predictions

Written before the run; each is a guess, not a result.

- **P1.** With no planted cycle (a = 0) and N = 3,000, the median plug-in entropy production exceeds 0.1
  nats per step, against a true value of 0.
- **P2.** At a = 0 the median plug-in estimate at N = 30,000 is positive and less than half of that at
  N = 3,000: the bias shrinks with the window but does not vanish.
- **P3.** The false-positive rate of the z-test at a = 0 lies between 0.02 and 0.08 at both window sizes.
- **P4.** At the strongest cycle (a = 2) and N = 30,000 the z-test calls at least 0.8 of the windows
  irreversible.
- **P5.** At N = 3,000 the median plug-in estimate at a = 2 is below 1.2 times that at a = 0: the bias
  swamps the signal.
- **P6.** At N = 3,000 the z-test calls at least 0.5 of the windows irreversible at a = 2.

## Reading rules

The verdict is "usable as it stands" if P3 and P4 both hold, and "not usable as it stands" if either
fails. If P3 fails the z-test is not calibrated: the next step is a bootstrap null (a reversible chain fitted
to the symmetrised counts of each window), still on planted chains. If P4 fails at a = 2 the windows are
too short for a cycle of that size: the next step says which strength and which length are detectable.
Whatever the verdict, this step says nothing about whether the book has a cycle.

## What this step does not decide

- Whether the longest one-dimensional bars of the book are circulation. Their relation to the net flow is
  not measured.
- The states of the book. The grid above is a guess about what the data allow; the number of states, the
  tick of the change of the mid and the bins of the imbalance are chosen in a later step on development
  months only.
- The count of messages per trade. A figure of 35 to 60 updates per trade was proposed for this step as
  taken from the audit of the archive; neither stage1-data-audit.md nor gatebook-plan.md contains such a
  count, and none is used. The nearest statement there is that over 99.9% of the `take` volume of the book
  was cancellations (LUNC, GPS, RAIN; trades explain 0.014% to 0.090% of it), which is a share of volume,
  not a ratio of counts. Counts of cancellations against trades can be made from the book rows and the
  trade files (which the audit found complete where checked), on development months only, in a later
  step.
- Data for a confirmation. The Gate months to 2024-10-11 are spent for BTC and ETH (H-007), and from
  2024-10-12 the book of the archive no longer agrees with the exchange's snapshots. Perpetual prices of
  Binance are clean only from 2026-12-01, and no free source of order books for those months has been
  checked. A later step has to settle this before any hypothesis about the book is registered on data.

## Run

    python -m mmlab.mftda.vortex calibrate --out results/mftda/vortex_calibration.json
