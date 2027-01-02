# Circulation in the states of the book: a calibration on a planted chain

Status: step 1 registered 2026-12-29, before the calibration was run (852ec9b); run the same day (d9b717a):
the z-test is not calibrated, P3 and P6 failed, verdict "not usable as it stands". Step 2 (a sparse chain and
a bootstrap null) registered 2026-12-29 (5090854), run the same day (ea1d86f): the bootstrap null is not
calibrated, S2 and S4 failed. No market data are read in either step. Step 3 (a census of the transitions of the real book, development months only) registered 2026-12-30 (240e6f3), run the same day (5c09cc6): the graph of the real book is far sparser
than the lattice of step 2 and C2 failed. Step 3b (the shape of the book alone, read at its moves) registered
2026-12-30 (a6f9e1f), run the same day (a7ce106): the counts per pair rose, half of the moves are returns, D2, D3 and D4
failed. Step 3c (the flicker of the state taken out) registered 2026-12-30 (917fd00), run the same day (b90d2b2): a hysteresis
removes part of the returns, a debounce none, the chain stays one-dimensional; F3 failed. Step 4 (a second coordinate from
the depth of the book) registered 2026-12-30 (f801d54), run the same day (a25430c): the graph is far richer (25 states,
82 to 100 pairs per 300 s), the returns fell to 0.33 to 0.40, G2, G3, G5 and G7 failed. Step 5 (a calibration of two
circulation statistics on the real graph, synthetic windows only) registered 2026-12-30 (8ca1f1a), run the same day
(2768486): a window of 500 moves sees only a nearly one-way cycle, and only by the entropy production; H2, H3, H4 and H6
failed. Step 6 (the net flow over all hours, and the path of the book after a trade) registered 2026-12-30 (06c3c3e), run the
same day (005366f): the net flow is not zero and repeats between two sets of hours; branch B was spoilt by a reading error
and was run again (57357cb): the book turns as much without a trade as after one, and a trade adds a little. Step 7 (does the
net flow pass through the moves of the price; hours not read before) registered 2026-12-30 (788b45e), run the same day
(01039a4): the flow and its ratchet repeat, 11% to 15% of the moves carry two thirds of it, and a part turns at an unchanged
price; L4 failed. Step 8 (that part on a fixed grid of prices, without hidden moves of the price) registered 2026-12-30
(934dd51), run the same day (0c292c9): verdict V in both markets, the flow survives; M2, M3 and M4 failed. The liquidity at
fixed prices is irreversible in time, in the form of a ratchet. Step 9 (the same test on nine other contracts) registered
2026-12-31 (8588e21), run the same day (cabeb12): the flow at fixed prices is there on all nine (verdict V), the ratchet is
not; outcome "does not repeat"; N3, N4 and N6 failed. Step 10 (does that flow turn, and which way)
registered 2026-12-31 (15a9e9b), run the same day (1e12946): the turn is confirmed with the sign fixed in advance in all
seven contracts and in XRP_USDT; O3 failed. It is weaker in the second half of the period.
Step 11 (the same flow on a second venue, Bybit, against Gate on the same days of 2023) registered 2026-12-31 (da47c26), run the
same day (87be228): the flow at unchanged best prices is irreversible on Bybit in all eleven contracts; for the turn there is no
reference, as Gate shows four of its seven signs on these days; Q2, Q3 and Q4 failed. Step 12 (is there one common flow where the
spread is tight; sixteen new contracts) registered 2026-12-31 (4fa213a), run the same day (3fc8efc): a common flow is confirmed,
13 of 16 contracts; the spread does not explain the three that differ. Step 13 (does the tick relative to the price set the
form; changes of the tick in February 2023) registered 2027-01-01 (9cb341f), run the same day (f548a02): not tested, 4 valid
contracts of 11, because the reader dropped every day with one ask far from the market. Reader corrected and step 13 registered to
be run again with the same predictions, 2027-01-01 (99857c2); run the same day (a5b1349): all 11 contracts valid, the form appears in
3 of 11; outcome "the tick does not set the form". S2 holds, S1, S3 and S4 failed. Step 14 (the direction
of the flow said in advance from the tick and the spread; forty contracts on new days and forty new ones) registered 2027-01-01,
before it was run (5230f55), run the same day (41bf726): the sign is right in 53 of 54 contracts; outcome "the tick and the spread set the
direction". T1 to T4 hold; T5 failed, so the tick and the distance of the band are not separated. Step 15 (bands that end at the same
distance in price) registered 2027-01-01, before it was run (5982cdd), run the same day (f80a225): outcome "not separated". U2 holds (the tick
counts at an equal distance), U1 and U3 fail on the contracts with a large tick. Step 16 (does the quicker of the two imbalances lead?)
run 2027-01-02: in part; V1, V3 and V4 fail, and with a large tick no common pressure is seen.
Step 17 (which of the two links between the imbalances does the tick change?) run 2027-01-02: not one link only; W1, W2 and W4 fail, W3 holds.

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

## Result of step 1 (run 2026-12-29, d9b717a; synthetic)

`results/mftda/vortex_calibration.json`, 5 seconds. True entropy production per step in nats; plug-in
median with its 5% to 95% range; median z; share of windows with z > 1.645.

| a | N | windows | true EP | plug-in median (5% to 95%) | z median | share called irreversible |
|---|---|---|---|---|---|---|
| 0 | 3,000 | 1,000 | 0 | 0.540 (0.507 to 0.572) | -1.29 | 0.002 |
| 0 | 30,000 | 300 | 0 | 0.140 (0.133 to 0.148) | -1.04 | 0.010 |
| 0.5 | 3,000 | 1,000 | 0.0092 | 0.545 (0.514 to 0.576) | -0.98 | 0.002 |
| 0.5 | 30,000 | 300 | 0.0092 | 0.149 (0.142 to 0.156) | +1.17 | 0.320 |
| 1 | 3,000 | 1,000 | 0.0281 | 0.559 (0.526 to 0.596) | -0.31 | 0.029 |
| 1 | 30,000 | 300 | 0.0281 | 0.167 (0.160 to 0.176) | +5.21 | 1.000 |
| 2 | 3,000 | 1,000 | 0.0777 | 0.599 (0.563 to 0.640) | +1.45 | 0.429 |
| 2 | 30,000 | 300 | 0.0777 | 0.216 (0.205 to 0.228) | +13.66 | 1.000 |

Predictions:

- **P1 holds.** With no cycle the plug-in reads 0.540 nats per step at N = 3,000 against a true value of 0.
- **P2 holds.** At N = 30,000 it is 0.140, 0.26 of that: the bias shrinks with the window and does not vanish.
- **P3 fails.** The false-positive rate of the z-test is 0.002 and 0.010, below the band 0.02 to 0.08; the
  median z under no cycle is -1.29 and -1.04, not 0. The test is conservative and its null is not centred.
  A likely reason, not tested here: after a crossing of a pair the chain tends to return along the same pair,
  so the net flows vary less than independent fair splits.
- **P4 holds.** At a = 2 and N = 30,000 all windows are called irreversible (1.000).
- **P5 holds.** At N = 3,000 the plug-in at a = 2 is 1.11 times that at a = 0 (0.599 against 0.540): the
  bias swamps the signal.
- **P6 fails.** At a = 2 and N = 3,000 the z-test calls 0.429 of the windows, below 0.5.

Verdict (the reading rule): P3 fails, so the z-test is **not usable as it stands**.

What the table says, for this chain only:

- At N = 3,000 neither estimator finds a cycle of a true entropy production of 0.028 nats per step (a = 1):
  the z-test calls 0.029 of the windows against 0.002 with none, and the plug-in moves by 0.02 on a bias of
  0.54. At N = 30,000 the z-test calls every window for a >= 1 and 0.32 for a = 0.5 (0.0092 nats), with a
  false-positive rate of 0.010. If a step of the book were 100 ms, 3,000 steps are five minutes and 30,000
  fifty minutes.
- An observation, not a prediction: at N = 30,000 the plug-in minus its own value at a = 0 is 0.0088, 0.0275
  and 0.0762, against a true 0.0092, 0.0281 and 0.0777. At N = 3,000 it is 0.0053, 0.0195 and 0.0596, below
  the truth. Here the level at a = 0 is known because a = 0 was simulated; on data it would have to come from
  a reversible chain fitted to the window, which has not been tried.
- The simulated chain moves between all pairs of the 75 states with weights that fall with distance, so it
  has more distinct pairs than a real book is likely to have. The sizes of the windows that work here say
  nothing yet about a book.

What follows from the reading rules, not yet registered: a bootstrap null for the z-test (a reversible chain
fitted to the symmetrised counts of each window) and a plug-in corrected by the same null, both on planted
chains again, and a coarser grid of states with fewer pairs. The choice of the grid on development months
and every statement about a book come after them.

## Step 2: a sparse chain and a bootstrap null (registered 2026-12-29)

**Why.** The chain of step 1 was dense: of the 2,775 pairs of states, 1,173 were seen in a window of 3,000
steps, so most pairs had no count to compare. Two further readings were checked on 2026-12-29 after step 1
and are not registered predictions: with the closed-form z, independent fair splits of the same crossing
counts give a mean of +0.06 and a standard deviation of 1.01, and the chain itself a mean of -1.37 (-1.12 at
30,000 steps): the shift comes from the dependence between crossings, not from the form of the statistic;
and the bias of the plug-in is not |pairs seen| / (2N), the first-order term for the entropy of a
distribution (0.195 against 0.537 observed at 3,000 steps, 0.040 against 0.140 at 30,000).

**Sparse chain.** The same 75 states, and the same weights g, but a state moves only to a neighbour along
one axis of the grid (city-block distance 1) or stays: 170 pairs. The weight of a stay is 2 g_u^2, and of
an edge g_u g_v. Reversible. The rim of step 1 runs along edges of this chain, so the same cycle is planted:
edges along the rim multiplied by 1 + a forward and divided by 1 + a backward, rows normalised. Strengths
a = 0, 0.1, 0.25, 0.5, 1, 2; the exact entropy production per step is 0, 0.00126, 0.00685, 0.02259, 0.0672
and 0.1807 nats (computed on 2026-12-29 before this section was written, no simulation).

**Windows.** N = 1,000, 3,000 and 10,000 transitions, 300, 200 and 100 windows per strength, from the
stationary distribution.

**Bootstrap null.** For each window, the reversible chain fitted to its counts: weight (N_uv + N_vu) / 2 on
a pair u != v and N_uu on a stay, rows normalised, the first state drawn from the row sums, 99 windows of the
same length simulated from it. The plug-in entropy production and the closed-form z of step 1 are computed
on each. The bootstrap p-value of a statistic is (1 + the number of null values at least as large) / 100;
a window is called irreversible when p <= 0.05. The corrected plug-in is the plug-in minus the median of its
null values.

**What was and was not run before this registration.** The unit tests ran on small chains and short paths. One
timing run of 10 windows of 3,000, 3 of 10,000 and 20 of 1,000 transitions was made to estimate the cost; its
output was not read. The calibration at full size was not run.

**Predictions** (guesses, written before the run):

- **S1.** At a = 0 and N = 3,000 the median plug-in is below 0.1 nats per step (fewer pairs, less bias).
- **S2.** At a = 0 the median corrected plug-in is within 0.005 of 0 at every N.
- **S3.** At a = 0 and N = 3,000 the median closed-form z is below -1.
- **S4.** At a = 0 the share of windows called irreversible lies between 0.02 and 0.08 at every N, for the
  bootstrap p-value of z and for that of the plug-in.
- **S5.** At a = 1 (0.0672 nats) and N = 3,000 the bootstrap test on z calls at least 0.8 of the windows.
- **S6.** At a = 0.25 (0.00685 nats) and N = 10,000 it calls at least 0.5 of the windows.
- **S7.** At a = 2 and N = 3,000 the median corrected plug-in is within 25% of the true 0.1807.

**Reading rules.** The verdict is "bootstrap null calibrated" if S4 holds, "not calibrated" if it fails. The
output also gives, for each N, the weakest strength in the ladder that the bootstrap test on z finds in at
least 0.8 of the windows. Whatever the verdict, nothing follows about a book: whether the transitions of a
real book are as sparse as this chain is a count that has not been made. It is made in a later step, on
development months only: the number of distinct transitions of the states per window, and the share of the
observed transitions that a rule of "neighbours only" would drop.

## Result of step 2 (run 2026-12-29, ea1d86f; synthetic)

`results/mftda/vortex_sparse.json`, 22 seconds on 18 processes. Pairs seen: of 170, 146 to 147 at N = 1,000,
167 to 168 at 3,000, 170 at 10,000. EP: entropy production per step in nats; corrected: plug-in minus the
median of its null; z: closed form; the last three columns are shares of windows called irreversible.

| a | N | true EP | plug-in | corrected | z median | z > 1.645 | bootstrap on z | bootstrap on plug-in |
|---|---|---|---|---|---|---|---|---|
| 0 | 1,000 | 0 | 0.1495 | +0.0389 | -3.96 | 0.000 | 0.083 | 0.533 |
| 0 | 3,000 | 0 | 0.0644 | +0.0059 | -3.79 | 0.000 | 0.035 | 0.095 |
| 0 | 10,000 | 0 | 0.0188 | -0.0001 | -4.10 | 0.000 | 0.040 | 0.050 |
| 0.1 | 1,000 | 0.00126 | 0.1498 | +0.0392 | -3.85 | 0.000 | 0.073 | 0.553 |
| 0.1 | 3,000 | 0.00126 | 0.0619 | +0.0042 | -3.99 | 0.000 | 0.080 | 0.110 |
| 0.1 | 10,000 | 0.00126 | 0.0211 | +0.0021 | -3.46 | 0.000 | 0.210 | 0.210 |
| 0.25 | 1,000 | 0.00685 | 0.1544 | +0.0459 | -3.70 | 0.000 | 0.173 | 0.630 |
| 0.25 | 3,000 | 0.00685 | 0.0694 | +0.0110 | -3.38 | 0.000 | 0.220 | 0.290 |
| 0.25 | 10,000 | 0.00685 | 0.0260 | +0.0068 | -2.16 | 0.000 | 0.730 | 0.710 |
| 0.5 | 1,000 | 0.02259 | 0.1675 | +0.0583 | -3.17 | 0.000 | 0.317 | 0.823 |
| 0.5 | 3,000 | 0.02259 | 0.0838 | +0.0251 | -2.16 | 0.000 | 0.685 | 0.785 |
| 0.5 | 10,000 | 0.02259 | 0.0415 | +0.0223 | +1.86 | 0.560 | 1.000 | 1.000 |
| 1 | 1,000 | 0.0672 | 0.2090 | +0.0974 | -1.79 | 0.000 | 0.803 | 0.983 |
| 1 | 3,000 | 0.0672 | 0.1273 | +0.0688 | +1.08 | 0.310 | 1.000 | 1.000 |
| 1 | 10,000 | 0.0672 | 0.0846 | +0.0656 | +11.70 | 1.000 | 1.000 | 1.000 |
| 2 | 1,000 | 0.1807 | 0.2960 | +0.1845 | +0.69 | 0.220 | 0.997 | 1.000 |
| 2 | 3,000 | 0.1807 | 0.2375 | +0.1794 | +7.58 | 1.000 | 1.000 | 1.000 |
| 2 | 10,000 | 0.1807 | 0.1987 | +0.1797 | +32.20 | 1.000 | 1.000 | 1.000 |

Predictions:

- **S1 holds.** At a = 0 and N = 3,000 the plug-in is 0.064, below 0.1.
- **S2 fails.** The corrected plug-in at a = 0 is +0.0389 at N = 1,000 and +0.0059 at 3,000, outside 0.005;
  at 10,000 it is -0.0001.
- **S3 holds, by far.** The median closed-form z at a = 0 is -3.79 at N = 3,000, and no window of the null is
  called at any N: on the sparse chain the closed-form z is further from 0 than on the dense one (-1.3).
- **S4 fails.** At a = 0 the bootstrap on z calls 0.083, 0.035 and 0.040 of the windows at N = 1,000, 3,000
  and 10,000 (the first is outside the band 0.02 to 0.08); the bootstrap on the plug-in calls 0.533, 0.095
  and 0.050 (the first two are outside).
- **S5 holds.** At a = 1 and N = 3,000 the bootstrap on z calls 1.000 of the windows.
- **S6 holds.** At a = 0.25 and N = 10,000 it calls 0.730.
- **S7 holds.** At a = 2 and N = 3,000 the corrected plug-in is 0.1794 against a true 0.1807.

Verdict (the reading rule): S4 fails, so the bootstrap null is **not calibrated**. The weakest strength that
the bootstrap on z finds in 0.8 of the windows is a = 1 (0.0672 nats) at N = 1,000 and at 3,000, and a = 0.5
(0.0226 nats) at 10,000. This record does not read one statistic alone: a step that used only the bootstrap
on z, whose rate at N = 1,000 is 0.083 on 300 windows (standard error 0.013 around 0.05), would have to
register that reading first.

What the table says, for this chain only:

- A cycle of 0.067 nats per step is found in every window of 3,000 steps by the bootstrap on z. On the dense
  chain of step 1 the closed-form z found a cycle of 0.078 nats in 0.429 of the windows of 3,000 steps: a
  different chain and a different test, so not a controlled comparison, but the sparse graph is the likely
  reason. Weaker cycles need longer windows: 0.0226 nats needs 10,000 steps, 0.00685 nats is found in 0.73
  of the windows of 10,000, 0.00126 in 0.21 (with 0.04 false positives).
- The closed-form z is useless here; the bootstrap on the plug-in is far too permissive on short windows (0.533
  of the null windows at N = 1,000). A likely reason, not tested: a chain fitted to a few counts per pair
  reproduces the bias of its own window less well than a chain fitted to many.
- An observation, not a prediction: at N = 10,000 the corrected plug-in is 0.0068, 0.0223, 0.0656 and 0.1797
  at a = 0.25, 0.5, 1 and 2, against a true 0.00685, 0.0226, 0.0672 and 0.1807; at N = 3,000 it is 0.0110,
  0.0251, 0.0688 and 0.1794. The null is simulated from a graph that is known to be sparse and reversible
  here; on a book neither is known.

What follows, not yet registered. Nothing in these two steps touches a book. The sparse chain moves only to
the neighbours that the chain was given; whether the states of a real book move like that is a count to make,
on development months only: the number of distinct transitions of the states per window, the share of the
observed transitions outside a rule of neighbours, and how long a window has to be for the pairs seen to stop
growing. The grid, the tick of the change of the mid and the bins of the imbalance are chosen there. Whether
the plug-in and the bootstrap on z need a correction at N = 1,000, where the null is not calibrated, matters
only if a window of that length is needed.

## Step 3: a census of the transitions of the real book (registered 2026-12-30)

**Why.** Step 2 gave the chain a graph of 170 pairs by a rule (a move along one axis of the grid, or a stay)
and found that 3,000 steps then suffice for a strong cycle. Whether a real book moves between the states of
the grid like that was assumed, not counted. This step counts, on development months only, and estimates
nothing about circulation: no net flow, no entropy production, no cycle is computed from market data.

**Data.** The top of the Gate perpetual book, BTC_USDT and ETH_USDT, from the hourly `orderbooks` files,
replayed as in `gate_dataset` in the 100 ms batches of the archive. Hours: the good development hours of
`results/gatebook/dataset_hours.csv` (2021-08-01 to 2023-08-31; 3,883 for BTC_USDT, 3,981 for ETH_USDT), in
time order, every 60th from offset 15 (the fit hours: 65 and 67) and from offset 45 (the census hours: 64
and 66): disjoint sets, spread over the whole period. No held-out month is read and the
module refuses an hour outside the development months. The first minute of each hour is left out.

**Steps.** The state at each 100 ms slot is the book after the batch stamped in it (a slot without a batch
keeps the last state). The state of a step is the cell of the 5 x 3 x 5 grid, 75 cells:

- the change of the mid since the previous slot, in ticks, rounded to the nearest tick (half a tick away from
  zero) and clipped to -2, -1, 0, +1, +2;
- the spread in ticks: 1, 2, 3 or more;
- the imbalance of the sizes at the best prices, (bid - ask) / (bid + ask), in five bins of equal frequency.
  The four edges are the 20%, 40%, 60% and 80% points of the imbalance over all steps of the fit hours of the
  market and are applied unchanged to the census hours.

The tick of a market is the largest step that divides every price of the snapshot of the hour (computed in
exact decimals); the census reports whether it is one value across hours.

**Readings of the request that were chosen here.** The imbalance is read as the quintiles of the imbalance at
the best price, not of a volume summed over several levels. A raw chain of 100 ms steps and the chain of its
moves (repeats collapsed) have the same pairs of distinct states, since collapsing only removes stays; they
differ in the diagonal. So the number of pairs is counted once, and the stays are reported as a share of the
steps (and the mean holding time follows from it).

**What is counted.** In windows of 30, 60, 120, 300, 600 and 900 seconds (non-overlapping, from the second
minute of every census hour), per market:

1. the distinct pairs of states between which the book moved, undirected and directed, out of 2,775 and 5,550,
   and the number of states visited;
2. the share of steps that stay in the same state;
3. over all moves of the census hours, the share of moves that change each coordinate by at most one bin, the
   share inside the rule of step 2 (the changes of the three coordinates add up to at most 1, "L1") and inside
   the looser rule (every change at most 1, "Linf"), and the commonest moves outside the looser rule;
4. the median number of pairs in a window against its length, and the elasticity of that number with respect
   to the length (the log of the ratio of the medians over the log of the ratio of the lengths); the length is
   called a plateau if every later elasticity is below 0.1.

Added because the bias of an estimator of the flows depends on it: in a window, the share of the pairs crossed
once, twice and five times or more, and the share of the pairs crossed in both directions.

## Predictions (step 3)

Written before the run, from no data of the book; each is a guess. "Median" is the median over windows (or
hours, for C1) pooled over the census hours of the market; every prediction is for both markets.

- **C1.** The share of 100 ms steps that stay in the same state lies between 0.5 and 0.95.
- **C2.** In a window of 300 seconds (3,000 steps) the median number of distinct undirected pairs lies
  between 80 and 700, that is between 3% and 25% of the 2,775.
- **C3.** The share of moves inside the looser rule (Linf) lies between 0.5 and 0.95 and the share inside the
  rule of step 2 (L1) is below 0.6. Step 2's lattice is called the real graph only if the L1 share is at least
  0.9 in both markets.
- **C4.** In a window of 300 seconds at least a quarter of the pairs seen are crossed exactly once (median).
- **C5.** The pairs seen have not reached a plateau by 900 seconds: the elasticity is at least 0.15 between 300
  and 600 seconds and between 600 and 900 seconds.
- **C6.** One tick is found in at least 99% of the hours of a market.
- **C7.** The five imbalance bins hold between 15% and 25% of the steps of the census hours each, the edges
  having been fitted on other hours.

## Reading rules (step 3)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- If the L1 share is at least 0.9 in both markets, the graph of step 2 is a fair picture of the real one and
  the next step is to apply the estimators of step 2 to real windows of the length that C2 and C5 allow, on
  development months, and to say how a reversible null built on the support of the fit hours behaves.
- If it is below, the chain of step 2 is not the book. The next step would plant the cycle again on the
  support that the book shows (the pairs seen in the fit hours, with their frequencies) instead of a lattice,
  and recalibrate there.
- If C4 fails the other way round (few pairs crossed once) the counts per pair are large and the dense case
  of step 1 is the wrong comparison; if it holds, the counts per pair are small and the plug-in bias of step
  1 applies in full.
- If C6 fails the grid is not in ticks of one size and the census is read only for the hours of the
  commonest tick.
- Whatever the outcome, this step says nothing about whether the book circulates.

## Result of step 3 (run 2026-12-30, 5c09cc6; real books, development months)

`results/mftda/vortex_census.json`, 475 seconds. BTC_USDT: 65 fit hours, 64 census hours, tick 0.1; ETH_USDT:
67 and 66 hours, tick 0.05; no hour skipped. Medians over the windows of the census hours.

| window | BTC_USDT moves | BTC_USDT pairs | BTC_USDT crossed once | ETH_USDT moves | ETH_USDT pairs | ETH_USDT crossed once |
|---|---|---|---|---|---|---|
| 30 s | 19 | 7 | 0.50 | 29 | 10 | 0.52 |
| 60 s | 39 | 11 | 0.50 | 58 | 16 | 0.51 |
| 120 s | 77 | 17 | 0.50 | 117 | 25 | 0.50 |
| 300 s | 202 | 31 | 0.50 | 296 | 44 | 0.50 |
| 600 s | 392 | 46 | 0.48 | 588 | 63 | 0.49 |
| 900 s | 616 | 59 | 0.46 | 922 | 80 | 0.48 |

Pairs are distinct undirected pairs of states out of 2,775; a move is a step that leaves the state. Pairs
crossed in both directions in a window of 300 s: 0.39 (BTC_USDT) and 0.38 (ETH_USDT). Steps that stay in the
same state: 0.935 and 0.896 (median over hours). States visited in an hour: median 33 and 44. Elasticity of
the pairs with respect to the length of the window: 0.58 to 0.66 (BTC_USDT) and 0.52 to 0.68 (ETH_USDT), every
step of the ladder; no plateau by 900 s. Moves inside the rule of step 2 (L1, changes of the three coordinates
adding up to at most 1): 0.520 and 0.535; inside the looser rule (every change at most 1): 0.526 and 0.565. The
commonest moves outside it are the change of the mid going from +2 to 0 or from -2 to 0 in one step: 0.124 and
0.123 of all moves for BTC_USDT, 0.088 and 0.088 for ETH_USDT. The five imbalance bins hold 0.18 to 0.22 of the
steps on census hours that were not used to fit the edges.

Predictions:

- **C1 holds.** The stays are 0.935 and 0.896 of the steps, inside 0.5 to 0.95 (BTC_USDT near the top).
- **C2 fails.** A window of 300 s holds 31 and 44 distinct pairs, below 80, not 80 to 700: 1.1% and 1.6% of the
  2,775 pairs. The guess was too high by a factor of two or more.
- **C3 holds as written and the lattice fails.** The looser share is 0.526 and 0.565 (inside 0.5 to 0.95) and the
  L1 share 0.520 and 0.535 (below 0.6). The lattice of step 2 is the real graph only above 0.9.
- **C4 holds.** The median share of pairs crossed once in a window of 300 s is 0.50 in both.
- **C5 holds.** The elasticity is at least 0.52 from 300 to 900 s; there is no plateau.
- **C6 holds.** One tick in every hour of both markets.
- **C7 holds.** Every bin is inside 0.15 to 0.25.

Verdict (the reading rules): the L1 share is far below 0.9, so **the chain of step 2 is not the book**.
What follows for the windows of step 2, as a reading and not a test: a window of 300 s is about 3,000 steps but
only 200 to 300 moves (a stay is 90% or more of the steps), half of the pairs seen in it are crossed once, and
a pair is crossed in both directions in fewer than 40% of the cases. The 3,000 transitions of step 2 included
stays; the two are not directly comparable and no comparison was made. Whether circulation is there is not
touched: no flow was computed from market data.

A further reading of the table, not registered as a prediction: about a quarter of all moves of the BTC_USDT
chain are the change of the mid going back to 0 after a tick, because the change of the mid, which says what
the book did in the last step, is a coordinate of the state. That coordinate makes the chain jump back and
forth by the definition of the state, and says nothing about the shape of the book.

## Step 3b: the shape of the book alone, read at its moves (registered 2026-12-30)

**Why.** Step 3 found that the change of the mid, which is a coordinate of the 75 states, makes the chain
jump from +2 or -2 back to 0 in a quarter of the moves of BTC_USDT: it describes what the book did in the last
step, not how the book looks. The same reply that proposed taking it out (a second assistant's answer pasted
by the author, 2026-12-30) also proposed reading the chain only when it moves. Two things of that proposal
are not used here, and one claim in it is not a result:

- A third coordinate of the shape (a depth ratio or a curvature of the second level, 45 states) was proposed
  with no definition. It is not used; the state has two coordinates.
- The claim that dropping the stays turns 3,000 steps into 300 to 500 dense moves does not follow from step
  3: the 200 to 300 moves of a window of 300 s are already moves, and the stays were never counted as moves.
  Taking the change of the mid out of the state makes some moves disappear (a tick that leaves the spread and
  the imbalance bin as they were), so the number of moves should fall. What can rise is the number of counts
  per pair, because there are 105 pairs instead of 2,775. That is what is tested.
- The figures 80% to 90% of pairs crossed in both directions and a drop in the pairs crossed once are guesses of
  that reply; here they are predictions D3 and D4, with bands.

**Data.** The same hours, ticks and imbalance edges as step 3 (`_hour` and the fit hours of the census are
reused unchanged), development months only. The module refuses a held-out hour as before.

**States.** The spread in ticks (1, 2, 3 or more) and the imbalance at the best price in the five bins whose
edges were fitted on the fit hours of step 3: 15 states, 105 undirected pairs, 210 directed. The change of the
mid is not part of the state.

**Chain.** The sequence of states of the 100 ms steps, from the second minute of the hour, with the stays
dropped: a move is a step whose state differs from the state before. Two changes inside one 100 ms step are one
move.

**What is counted.** In windows of 60, 300 and 900 seconds (non-overlapping, as in step 3) and in windows of
100, 200, 400 and 800 consecutive moves (non-overlapping inside an hour): the moves, the states visited, the
distinct pairs (undirected, directed), the shares of pairs crossed once, twice and five times or more, the
share crossed in both directions, and the share of the triples u, v, w of consecutive states with w = u (the
return). Over all moves of the census hours: the share of moves that carry a change of the mid in the same step,
the share of changes of the mid that leave the state as it was (they would be invisible to a chain of shapes),
the share of moves inside the L1 and Linf rules of the two coordinates, and the share that change the imbalance
by two bins or more.

## Predictions (step 3b)

Written before the run, from no data of this chain; each is a guess, for both markets.

- **D1.** The median number of moves in a window of 300 s is below that of step 3 (202 for BTC_USDT, 295.5 for
  ETH_USDT).
- **D2.** The median number of distinct undirected pairs in a window of 300 s lies between 20 and 70 (of 105).
- **D3.** In windows of 200 moves, fewer than 30% of the pairs seen are crossed once (median).
- **D4.** In windows of 200 moves, at least 60% of the pairs seen are crossed in both directions (median).
- **D5.** At least 30% of the moves are followed at once by a return to the state they left (all moves of the
  census hours).
- **D6.** Between 10% and 50% of the moves carry a change of the mid.
- **D7.** At least 20% of the changes of the mid leave the state as it was.

## Reading rules (step 3b)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- If D3 and D4 hold, the graph of the shapes has counts per pair that a calibration can use, and the next step
  plants a cycle on this graph with the frequencies of the fit hours, with windows counted in moves
  (not registered).
- If D5 holds, much of the traffic in both directions may be flicker of a continuous quantity around the edge
  of a bin. Before any calibration the bins need a dead band (a change of bin counts only after the imbalance
  has crossed the edge by a margin), and the census is repeated with it.
- If D3 or D4 fails, the 15 states are still too thin at 200 moves, and the length of a window in moves needed
  for enough counts per pair is read off the table of move windows.
- If D6 and D7 show that many changes of the mid are invisible to the shape, a reading of price as a current
  along the edges of this graph would miss them; the price events would need a mark of their own.
- Whatever the outcome, this step says nothing about whether the book circulates.

## Result of step 3b (run 2026-12-30, a7ce106; real books, development months)

`results/mftda/vortex_shape.json`, 315 seconds, the same 129 and 133 hours as step 3. The state is the spread
(1, 2, 3 or more ticks) and the imbalance at the best price in the five bins of step 3: 15 states, 105 pairs. A
move is a step that leaves the state. Medians over windows.

| window | BTC_USDT moves | pairs | once | both ways | returns | ETH_USDT moves | pairs | once | both ways | returns |
|---|---|---|---|---|---|---|---|---|---|---|
| 60 s | 30 | 6 | 0.30 | 0.67 | | 43 | 8 | 0.33 | 0.64 | |
| 300 s | 148 | 14 | 0.31 | 0.64 | | 219 | 16 | 0.30 | 0.64 | |
| 900 s | 436 | 24 | 0.29 | 0.64 | | 699 | 27 | 0.30 | 0.62 | |
| 100 moves | 100 | 14 | 0.33 | 0.62 | 0.49 | 100 | 15 | 0.35 | 0.58 | 0.45 |
| 200 moves | 200 | 19 | 0.32 | 0.61 | 0.49 | 200 | 20 | 0.33 | 0.59 | 0.45 |
| 400 moves | 400 | 26 | 0.31 | 0.63 | 0.49 | 400 | 27 | 0.33 | 0.59 | 0.45 |
| 800 moves | 800 | 34 | 0.30 | 0.64 | 0.48 | 800 | 39 | 0.32 | 0.60 | 0.44 |

Over all moves of the census hours (BTC_USDT, ETH_USDT): steps that stay 0.930 and 0.897; moves followed at once by
a return to the state they left 0.509 and 0.465; moves that carry a change of the mid 0.209 and 0.255; changes of
the mid that leave the state as it was 0.518 and 0.438; moves inside the L1 rule 0.765 and 0.737, inside the Linf
rule 0.767 and 0.747; moves that change the imbalance by two bins or more 0.151 and 0.195. The spread is one tick in
0.995 (BTC_USDT) and 0.992 (ETH_USDT) of the steps, two ticks in 0.0004 and 0.0024, three or more in 0.0043 and
0.0056.

Predictions:

- **D1 holds.** 148 and 219 moves in a window of 300 s, below 202 and 295.5 of step 3.
- **D2 fails.** 14 and 16 distinct pairs in a window of 300 s, below 20 to 70.
- **D3 fails.** 0.32 and 0.33 of the pairs are crossed once in windows of 200 moves, not below 0.30 (0.50 in step 3).
- **D4 fails.** 0.61 and 0.59 of the pairs are crossed in both directions in windows of 200 moves; the bar was 0.6, so
  BTC_USDT passes and ETH_USDT misses by 0.01, and the prediction, which needed both, fails.
- **D5 holds.** 0.509 and 0.465 of the moves are followed at once by a return, far above 0.30.
- **D6 holds.** 0.209 and 0.255 of the moves carry a change of the mid, inside 0.10 to 0.50.
- **D7 holds.** 0.518 and 0.438 of the changes of the mid leave the state as it was, at least 0.20.

Verdict (the reading rules): D5 holds, so much of the traffic in both directions may be flicker of a continuous
quantity around the edge of a bin, and the bins need a dead band before any calibration; D3 and D4 failed, so at 200
moves about a third of the pairs still have a single crossing. The counts per pair rose from 0.50 to about 0.32
crossed once, and the pairs crossed both ways from 0.38 to 0.6, with the 105 pairs instead of 2,775, which is what
was to be tested. The 80% to 90% of pairs crossed in both directions that the reply behind this step guessed did not
appear.

Readings of the table, not registered as predictions:

- The spread is one tick in 99% of the steps, so the 15 states are in practice the five bins of the imbalance. A
  chain that moves only between neighbouring bins of one ordered coordinate is reversible (a birth and death
  chain). Here 15% and 20% of the moves jump two bins or more, so the argument is not exact, but a cycle needs a
  second coordinate that varies, and the spread is not one. The change of the mid was one; it was taken out of the
  state in this step.
- About half of the moves being returns says that the number of moves that can carry a net flow is about half of
  the number counted: of the 148 and 219 moves of a window of 300 s, roughly 75 and 110.
- A change of the mid with no change of the state is not lost by the chain's definition only; computed from the
  shares above, such changes are about 18% (BTC_USDT) and 17% (ETH_USDT) of the events, an event being a step in
  which the state or the mid changes.

## Step 3c: the flicker of the state taken out (registered 2026-12-30)

**Why.** Step 3b found that 51% and 47% of the moves of the chain of shapes are followed at once by a return to
the state they left. Such a return carries no net flow and, if it is flicker of a continuous quantity around the
edge of a bin, makes the pairs look reversible. Two filters are compared with the plain chain.

**Variants** (same hours, same ticks, same edges of the imbalance bins as steps 3 and 3b; development months
only):

- `plain`: as in step 3b.
- `hyst10` and `hyst15`: a hysteresis on the imbalance bin (a Schmitt trigger on the value). A step keeps the bin
  it was in while the imbalance is inside that bin widened on both sides by the margin; once outside, it takes the
  plain bin of its value. The margin is 10% or 15% of the mean bin width, 2 / 5 = 0.4 of the imbalance, that is
  0.04 and 0.06 (the bins are not equal in width: the five bins of step 3 are 0.27 to 0.54 wide). The spread is
  not filtered; it is one tick in 99% of the steps.
- `debounce2`: the state of a step is the new state only if it was seen in two steps in a row; a run of one step
  is ignored. It acts on the whole state and costs 100 ms of lag.

**What is counted** (per variant, as in step 3b): the windows of 60, 300 and 900 seconds and of 100, 200, 400 and
800 moves, the pairs, the shares crossed once, twice and five times or more and crossed both ways, the share of
returns, the share of moves inside the L1 and Linf rules, the share of moves carrying a change of the mid, and the
share of changes of the mid that leave the state as it was. Added: the effective number of states (the exponential
of the entropy of the visits of the chain, out of 15), and for the plain shape the changes of the mid that leave it
as it was: how many, how many of them at a spread of one or two ticks (where an unchanged spread and a changed mid
mean that both best prices moved by the same amount), and the share of them upwards.

**Taken from the reply behind this step, and not.** A change of the mid with no change of the shape is not dropped
from the counts, and the count of such steps is reported. It adds no pair to the graph and no return to the
sequence of states, so it does not change the statistics above; it matters only when the price is attached to the
edges, which is not done here. The reply's statement that market makers re-quote inside one batch within a few
milliseconds is not tested: the data are 100 ms batches, nothing finer can be seen, and what is measured is whether
the changes of the mid that the shape does not see are shifts of both best prices at a spread of one or two ticks.
The reply's concern that a debounce of two steps removes real fast dynamics is accepted: it is kept as a
comparison, not as the chain to use, and its lag is one step.

## Predictions (step 3c)

Written before the run, from no data of the filtered chains; each is a guess, for both markets.

- **F1.** With `hyst10` the share of returns lies between 0.30 and 0.45: below 0.51 and 0.47 of step 3b, not gone.
- **F2.** With `hyst15` it lies between 0.25 and 0.42 and is below that of `hyst10`.
- **F3.** With `debounce2` it is below 0.30.
- **F4.** With `debounce2`, in windows of 200 moves, fewer than 30% of the pairs are crossed once and at least 60%
  are crossed in both directions (medians).
- **F5.** The effective number of states of the plain chain is at most 8 of 15.

## Reading rules (step 3c)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- If a hysteresis brings the returns below 0.30, the flicker of the threshold was most of them, and the hysteresis
  chain is the one to calibrate on.
- If F1 and F2 hold, a hysteresis removes part of the returns and a large rest remains; the rest is not a threshold
  effect (a flicker of the spread, which is rare, or a quote that is taken and refilled within a step or two), and
  the next step separates the returns by what changed.
- If F3 holds and the hysteresis does not remove the returns, the returns are one-step excursions. The debounce
  removes them at the cost of 100 ms of resolution, and which chain to calibrate on is then a choice to make with
  that cost in view.
- If F4 holds the counts per pair of the debounced chain are enough to calibrate on; if it fails they are not.
- If F5 holds the state space is in practice one coordinate, and a cycle needs a second one that varies. A second
  coordinate (for example a quantity of the second level, or the change of the mid kept as a mark on the moves)
  is defined, with its bins and its reason, and registered before any run on it.
- Whatever the outcome, this step says nothing about whether the book circulates.

## Result of step 3c (run 2026-12-30, b90d2b2; real books, development months)

`results/mftda/vortex_filter.json`, 360 seconds, the same 129 and 133 hours, none skipped. BTC_USDT and ETH_USDT
(medians where windows are meant).

| variant | returns | moves per 300 s | pairs per 300 s | once at 200 moves | both ways at 200 moves | L1 <= 1 | mid changes invisible |
|---|---|---|---|---|---|---|---|
| plain | 0.509 / 0.465 | 148 / 219 | 14 / 16 | 0.32 / 0.33 | 0.61 / 0.59 | 0.765 / 0.737 | 0.518 / 0.438 |
| hyst10 | 0.426 / 0.395 | 112 / 172 | 14 / 16 | 0.32 / 0.34 | 0.62 / 0.59 | 0.706 / 0.684 | 0.529 / 0.453 |
| hyst15 | 0.400 / 0.371 | 100 / 158 | 14 / 16 | 0.32 / 0.34 | 0.62 / 0.59 | 0.681 / 0.662 | 0.533 / 0.460 |
| debounce2 | 0.510 / 0.475 | 102 / 149 | 9 / 10 | 0.12 / 0.08 | 0.80 / 0.86 | 0.790 / 0.748 | 0.910 / 0.905 |

The effective number of states of the plain chain is 6.3 (BTC_USDT) and 6.7 (ETH_USDT) of 15. Changes of the mid
that leave the plain shape as it was: 35,490 and 47,965 in the census hours, 0.983 and 0.984 of them at a spread
of one or two ticks.

Predictions:

- **F1 holds.** With `hyst10` the returns are 0.426 and 0.395, inside 0.30 to 0.45.
- **F2 holds.** With `hyst15` they are 0.400 and 0.371, inside 0.25 to 0.42 and below those of `hyst10`.
- **F3 fails.** With `debounce2` the returns are 0.510 and 0.475, not below 0.30.
- **F4 holds, and means less than it says.** At 200 moves with `debounce2` 0.12 and 0.08 of the pairs are crossed
  once and 0.80 and 0.86 in both directions. The number of pairs fell from 14 and 16 to 9 and 10 per 300 s while
  the moves stayed about the same, so each pair is crossed more often because there are fewer pairs, not because
  the graph is richer.
- **F5 holds.** 6.3 and 6.7 effective states, at most 8.

Verdict (the reading rules): F1 and F2 hold, so a hysteresis takes out part of the returns (eight to eleven points
of fifty) and a large rest remains: 0.37 to 0.43 of the moves still go back at once, and that rest is not a
threshold effect. F3 fails, so the rest is not one-step excursions either: a debounce that deletes every
one-step excursion leaves the share of returns where it was (0.51 and 0.48), so the returns are of two steps and
longer. The first guess in this plan (a quote taken and refilled within a step or two) is not supported as the
whole story and is not tested. F5 holds, so the state space is in practice one coordinate: a cycle needs a second
one that varies. Nothing about circulation was estimated.

Not taken as a result: the account of the physics behind the returns (re-quoting within some milliseconds, a
parallel shift of the book by market makers) is not measured here. What is measured is that 98% of the changes of
the mid that leave the shape unchanged happen at a spread of one or two ticks; with a spread that is one tick in
99% of the steps this is almost a consequence of the definition.

## Step 4: a second coordinate from the depth of the book (registered 2026-12-30)

**Why.** The chain of shapes is one coordinate (step 3c, F5) and a chain whose moves are between neighbouring
values of one ordered coordinate is reversible, so it cannot carry a cycle. A second coordinate that varies is
needed before any cycle can be looked for. The candidate taken here is the imbalance of the summed sizes on
levels 2 to 5 of each side. It was proposed with a story of delayed reaction of the deep levels to a market order
and of an elliptic loop in the plane of the two imbalances; the story is not tested here and not assumed. The
other candidate (the sign of the last change of the mid) was not taken: a change of the mid happens in about one
step in five, so as a coordinate it would be mostly zero.

**State.** The pair of the imbalance at the best price (the five bins of step 3, edges from the fit hours) and the
deep imbalance (bid minus ask over bid plus ask of the sizes on levels 2 to 5, zero where both are empty; five bins
with equal frequency, edges from the fit hours). 25 states, 300 undirected pairs. The spread is not in the
state. The chain is read at its moves. Same hours, same development months and same tick as steps 3 to 3c;
`vortex_depth` reads the book at every 100 ms slot as `vortex_census` does and adds the sums of levels 2 to 5.

**Readings.** `plain` bins, and `hyst10`: the hysteresis of 0.04 of step 3c on both imbalances. Counted as in 3b:
windows of 60, 300 and 900 seconds and of 100, 200, 400 and 800 moves, the pairs, the shares crossed once, twice
and five times or more and crossed both ways, the share of returns, the shares of moves inside the L1 and the Linf
rule, the effective number of states, and which coordinate a move changes (the best, the deep, both).

**Added, without a prediction.** The correlation between the 100 ms changes of the two imbalances at lags from -10
to +10 steps, per hour, averaged over the census hours, with the number of hours in which it is positive. This
measures whether one coordinate leads the other; it does not say anything about circulation.

**Not done, and why.** No area, no flux and no test of circulation is computed. A significance claim needs a null
that is calibrated at the counts per pair that this graph gives, and steps 1 and 2 found that the nulls tried are
not calibrated at short windows. A step that registers the null comes first.

## Predictions (step 4)

Written before the run, for both markets, on the `plain` reading. G1 to G6 are my guesses; G7 and G8 are the
guesses of the second assistant's reply that proposed this step, scored as written.

- **G1.** The share of returns is between 0.30 and 0.50: a second coordinate does not remove them.
- **G2.** The distinct pairs in a window of 300 s are between 20 and 60 (14 and 16 in step 3b).
- **G3.** The share of moves that change the deep bin is between 0.15 and 0.60: the second coordinate moves, and
  is not frozen.
- **G4.** The effective number of states is at least 10 of 25.
- **G5.** At most 0.15 of the moves change both coordinates at once.
- **G6.** At least 0.55 of the moves are inside the L1 rule.
- **G7.** The share of returns falls below 0.25.
- **G8.** The distinct pairs in a window of 300 s are at least twice those of step 3b (28 and 32).

## Reading rules (step 4)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- If G3 fails (the deep coordinate hardly moves) the state space is still one coordinate, and a third candidate
  is needed before anything else.
- If G3 holds and G1 holds with returns still above 0.30, the two coordinates move, but most moves still go back;
  that says the plane is explored by noise around a point and not by an orbit, or that a different time scale is
  needed. It does not say there is no circulation.
- If G7 holds the returns were mostly the effect of having one coordinate, and the next step registers a null at
  the counts per pair of this graph.
- If G8 holds and G2 holds, the graph is richer; if only G2 holds with G3 failing, the pairs come from the best
  imbalance alone.
- The lag correlations are read as a description. A peak away from lag 0 says which coordinate follows the other
  and by how many steps; its absence says that the delayed-reaction story is not visible at 100 ms.
- Whatever the outcome, this step says nothing about whether the book circulates.

## Result of step 4 (run 2026-12-30, a25430c; real books, development months)

`results/mftda/vortex_depth.json`, 277 seconds, the same 129 and 133 hours, none skipped. The deep imbalance was
never exactly zero. BTC_USDT / ETH_USDT, plain bins unless stated.

| | BTC_USDT | ETH_USDT |
|---|---|---|
| effective states of 25 | 23.5 | 23.5 |
| stays | 0.827 | 0.797 |
| moves per 300 s | 486 | 536 |
| distinct pairs per 300 s of 300 (step 3b: 14 and 16 of 105) | 82 | 100 |
| at 200 moves: pairs; once; both ways | 60; 0.48; 0.45 | 69; 0.51; 0.41 |
| returns | 0.401 | 0.330 |
| returns with `hyst10` | 0.360 | 0.273 |
| moves inside the L1 rule | 0.707 | 0.670 |
| moves that change the best bin / the deep bin / both | 0.376 / 0.744 / 0.120 | 0.481 / 0.691 / 0.172 |

Predictions:

- **G1 holds.** Returns 0.401 and 0.330, inside 0.30 to 0.50.
- **G2 fails, upwards.** 82 and 100 pairs per 300 s, above 20 to 60.
- **G3 fails, upwards.** 0.744 and 0.691 of the moves change the deep bin, above 0.15 to 0.60. The reading rule
  for G3 covered only a frozen deep coordinate; this is the opposite case and the rule did not cover it.
- **G4 holds.** 23.5 effective states, at least 10.
- **G5 fails on ETH_USDT.** 0.120 (holds) and 0.172 (above 0.15) of the moves change both coordinates.
- **G6 holds.** 0.707 and 0.670 inside the L1 rule, at least 0.55.
- **G7 fails.** Returns 0.401 and 0.330, not below 0.25 (the second assistant's guess).
- **G8 holds.** 82 and 100 pairs against 28 and 32 (the second assistant's guess).

Lag correlations of the 100 ms changes of the two imbalances (mean over 64 and 66 hours): 0.058 and 0.127 at lag
0, which is the largest, and 0.041 and 0.062 at lag 1. The antisymmetric part, c(k) - c(-k), the part that a
rotation would raise, is 0.002 to 0.005 at lags 1 to 5 for BTC_USDT and between -0.005 and +0.006 for ETH_USDT with
a sign that changes from lag to lag. The correlation at lag 0 alone does not decide anything about circulation (a
circular orbit has zero correlation between its coordinates); the antisymmetric part is the one that does, and it
is not visible here at 100 ms.

Verdict (the reading rules): the deep coordinate moves (G3 failed upwards, not downwards), and the graph is richer
by a factor of six, so a null can be calibrated on it for the first time. G1 holds with the returns still at 0.33 to
0.40, so the plane is entered but the moves still go back about a third of the time. The deep coordinate is the
busier one (it changes in 70% of the moves, the best one in 40% to 50%); the sum of four levels changes with almost
any event and crosses the edges of its bins often. Many of the new pairs are probably moves back and forth along
the deep axis; this is a reading, not measured. A rich graph is not circulation. Nothing about circulation was
estimated.

## Step 5: a calibration of two statistics on the real graph (registered 2026-12-30)

**Why.** Steps 1 and 2 found the tests tried not calibrated on synthetic chains that were far from the real
graph. The graph of step 4 is the first on which a calibration at the real counts per window makes sense: 25
states, about 100 pairs, about 500 moves in 300 s. This step estimates nothing in any real window.

**Data read.** The fit hours only (65 and 67, development months), to count the moves between the 25 states with
the plain bins of step 4 and the edges fitted on those hours; the first minute of every hour is left out. The
pooled counts and the counts of each hour are saved in `results/mftda/vortex_counts.json`, so that the
calibration can be run again without the data. No census hour is read.

**Chains.** The null chain is the reversible chain of the symmetrised pooled counts, P_uv = Nbar_uv / sum_v Nbar_uv
with Nbar = (N + N^T) / 2. It has the support of the real graph and no circulation. A cycle of strength a is
planted on the four states around the centre of the grid, bins (2,2), (3,2), (3,3), (2,3) of (best, deep): the
four moves along the cycle are multiplied by (1 + a), the four against it by (1 - a), and the rows are renormalised.
At a = 1 the reverse moves are removed, the true entropy production is infinite and is stored as null. The
strengths are 0, 0.01, 0.03, 0.07, 0.1, 0.25, 0.5 and 1.0; the first four are those proposed in the reply that
asked for this step, the others are added because a change of 7% on four edges cannot be seen in 500 moves.

**Window.** 500 moves, the rounded median of the moves of a real window of 300 s (486 and 536).

**Statistics.**
- `epr`: the plug-in entropy production of the counts of the window, the sum over observed pairs of
  (n_uv - n_vu) ln((n_uv + 1/2) / (n_vu + 1/2)).
- `area`: the absolute enclosed area of the path of states closed from its last state to its first (shoelace),
  with the bins as coordinates centred on the middle bin. The area of an open path depends on its origin; the
  closed polygon does not.

**Thresholds and what is measured.** (1) `pooled`: the 95th percentile of the statistic on 20,000 windows of the
pooled null chain. The share of windows rejected is measured on 2,000 windows of that chain (homogeneous truth), on
about 3,900 windows drawn equally from the reversible chains of the single fit hours (a truth that varies from hour
to hour), and on 2,000 windows of each planted chain (power). (2) `self`: a parametric bootstrap on the chain
fitted to the window itself, 200 windows, rejected if the p-value is at most 0.05, on 1,000 windows, for a = 0,
0.25 and 1.0. The corridor for a rate of rejection at a nominal 5% is 3% to 7%.

**Not done.** The chains are of first order and the windows are drawn from them, so a dependence of the real moves
on more than the last state is not tested; real windows are not read, and a calibration that holds here does not
say that the statistics are calibrated on the market. Circulation is not estimated.

**Taken from, and not taken from, the reply that proposed this step.** Taken: the window of about 500 moves, the
symmetrised null, the two statistics, a four-cycle in the centre, a corridor of 3% to 7%. Not taken: the 95th
percentile "of a bootstrap of the null model" is made precise above, and a second procedure (`self`) and a
check against hour-to-hour variation are added, because a threshold from a pooled chain is the first thing a
heterogeneous market breaks. Not taken as stated: that high-frequency arbitrage is over within 5 ms (not
measured), that more than 70% of the moves are directed motion on the plane (a move that is not an immediate
return is not thereby directed; the returns are 0.33 to 0.40, and 0.27 is ETH_USDT with a hysteresis only), and
that the lack of a correlation at lag 0 is no evidence (the antisymmetric part of the lag correlation, which is
the part that matters, was checked above and is near zero).

## Predictions (step 5)

Written before the run, for both markets, my guesses; "the corridor" is 0.03 to 0.07.

- **H1.** With the pooled threshold and a truth that is the pooled null chain, the share rejected is inside the
  corridor for both statistics (this checks the code; it is true by construction up to sampling).
- **H2.** With the pooled threshold and the truth varying by fit hour, the share rejected is above 0.07 for at
  least one statistic in at least one market: a threshold from the pooled chain is anti-conservative on a
  market that varies from hour to hour.
- **H3.** With the self bootstrap at a = 0, `epr` is outside the corridor in at least one market (its bias at
  short windows was the finding of step 2) and `area` is inside it in both.
- **H4.** `area` has a power of at least 0.5 at a = 1.0 in both markets, and both statistics have a power below
  0.2 at a = 0.1 in both markets.
- **H5.** At a = 0.01, 0.03 and 0.07 the power of both statistics is at most 0.12 (no better than the rate of
  rejection plus 0.07): a change of 7% is not detectable in 500 moves.
- **H6.** At a = 0.5 the power of `area` is above that of `epr` in both markets.

## Reading rules (step 5)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- If H2 holds, a threshold fitted on pooled hours cannot be used on windows of the market; a later step has to
  fit the null window by window or hour by hour, and `self` is the procedure to examine.
- If a statistic keeps a rate inside the corridor under `self` at a = 0 and under the hour-to-hour truth, it can be
  carried to the next step; if none does, nothing is carried and the next step is about the null, not the cycle.
- The smallest strength with a power of 0.8 is the size of a cycle this window could find. If it is infinite or
  above 0.5 (a one-way cycle is a = 1.0), a window of 500 moves cannot see a cycle that is not nearly one-way, and
  a longer window, more hours pooled or a better coordinate is needed before anything is estimated on the market.
- Whatever the outcome, this step says nothing about whether the book circulates.

## Result of step 5 (run 2026-12-30, 2768486; synthetic windows on the counts of the fit hours)

`results/mftda/vortex_calib5.json`, 174 seconds, 65 and 67 fit hours, none skipped; 402,122 and 455,524 moves, all
300 pairs in the support. BTC_USDT / ETH_USDT.

| share rejected at a nominal 5% | `epr` | `area` |
|---|---|---|
| pooled threshold, the pooled null chain | 0.057 / 0.063 | 0.049 / 0.047 |
| pooled threshold, a different chain for every hour | 0.050 / 0.063 | 0.040 / 0.030 |
| pooled threshold, planted a = 0.1 | 0.056 / 0.064 | 0.053 / 0.051 |
| pooled threshold, planted a = 0.25 | 0.073 / 0.071 | 0.046 / 0.047 |
| pooled threshold, planted a = 0.5 | 0.238 / 0.207 | 0.055 / 0.044 |
| pooled threshold, planted a = 1.0 (one-way) | 0.978 / 0.939 | 0.065 / 0.062 |
| bootstrap on the window itself, a = 0 | 0.349 / 0.391 | 0.073 / 0.064 |

Predictions: **H1** and **H5** hold. **H2 fails**: the pooled threshold stays inside the corridor when the chain
differs from hour to hour. **H3 fails**, narrowly: `epr` is outside the corridor under the bootstrap on the window, as
expected, but `area` is at 0.073 in BTC_USDT, above 0.07 by less than its sampling error (0.007 at 1,000 windows).
**H4 fails**: `area` has a power of 0.065 and 0.062 at a = 1.0, not 0.5. **H6 fails**: at a = 0.5 `area` is below `epr`.

Verdict (the reading rules): the smallest strength with a power of 0.8 is a = 1.0 for `epr` and none for `area`, so a
window of 500 moves cannot see a cycle that is not nearly one-way. More hours pooled are needed before anything is
estimated on the market.

## Step 6: the net flow over all hours, and the path after a trade (registered 2026-12-30)

**Why.** Step 5 closed the search in single windows. Two channels are left: the sum over all hours (branch A) and the
moments after a trade (branch B, proposed in the reply that followed step 5: a circulation that lives only for
some moves after an aggressive order).

**Data read.** The census hours of steps 3 to 4 (64 and 66, development months) with the edges of step 4, the counts of
the fit hours saved in step 5, and the monthly files of the futures trades for the census hours. The antisymmetric
part of the counts has not been looked at before this registration, in the fit hours or in the census hours. The
antisymmetric part of a lag correlation of the census hours was looked at (step 4); it was near zero.

**Branch A.** J_h is the matrix of net flows N_uv - N_vu of hour h, N the pooled counts, and
Q = sum over pairs of (sum_h J_h)^2 / (N_uv + N_vu). In a book that is reversible in time J_h and -J_h have the same
law, whatever the memory of the chain and however the hours differ from each other. The null law of Q is therefore
obtained by flipping the sign of whole hours at random (9,999 times), with no model of the book; the hours are taken
as independent (they are at least 60 good hours apart). Reported with it: the root mean square of
(N_uv - N_vu) / (N_uv + N_vu) above the null, an effect size that does not grow with the number of moves, and the
correlation over the 300 pairs of the standardised net flows of the census hours with those of the fit hours.

**Branch B.** A shock is a 100 ms slot whose traded size is above the median of the traded slots of its hour. C(tau) is
the area swept about the centre of the grid in the tau = 10, 25, 50 moves after it. C differs from zero after a shock
in a reversible book too: the two imbalances return to their centres at different speeds, and a path that starts away
from the centre sweeps area on its way back. So every shock is compared with the slots of the same hour that have
no trade and the same pair (state before, state after); D is the mean difference (pairs with fewer than 5 such slots
and hours with fewer than 30 matched shocks are left out). The test is on the hourly means, with the largest |t| over
the three tau and the signs of whole hours flipped. C is reported beside what the reversible chain of the fit hours
gives from the same states.

**What D can say.** D different from zero says that a trade changes the path of the book beyond the pair of states it
leaves behind. It is not a circulation of the book: trades come before refills by construction, so the pair (trades,
book) has an arrow of time even where the book alone has none. Only branch A tests a circulation of the book.

**The level** is 0.025 for each branch, and a branch counts only if both markets pass.

**Calibration, done before this registration** (`results/mftda/vortex_shock_calib.json`; synthetic hours from the
symmetrised counts of each fit hour, 400 repetitions; no real path and no antisymmetric count was used).
BTC_USDT / ETH_USDT, share rejected at 0.025:

| planted strength | A | rms asymmetry (A) | B, the test of C against zero | B, the test of D |
|---|---|---|---|---|
| 0 (reversible) | 0.020 / 0.015 | 0.003 / 0.003 | **0.985 / 0.738** | 0.025 / 0.022 |
| 0.03 | 0.163 / 0.147 | 0.007 / 0.006 | | |
| 0.05 | 0.613 / 0.605 | 0.011 / 0.011 | | |
| 0.1 | 1.000 / 1.000 | 0.023 / 0.022 | | |
| 0.25 | 1.000 / 1.000 | 0.058 / 0.056 | 0.998 / 0.970 | 0.062 / 0.037 |
| 0.5 | | | 1.000 / 1.000 | 0.065 / 0.115 |
| 1.0 | | | 1.000 / 1.000 | 0.292 / 0.425 |

In branch A the cycle is planted in every move, in branch B in the 25 moves after a shock; in branch B half of the moves
into the two corners (best and deep imbalance at opposite ends) and 5% of the others are shocks. The test of C
against zero reports a circulation in a reversible book, so it is not used. The test of D keeps its level and is weak
against the planted cycle: a D that is not different from zero will not say that there is no effect.

**Taken from, and not taken from, the reply that proposed this step.** Taken: both branches, the shocks above the
median size, tau = 10, 25, 50, the split into buys and sells, and the point that a p-value on 450,000 moves must not be
read without an effect size. Not taken:

- That any asymmetry of 0.05% would be significant on that many moves. A planted asymmetry sixty times larger (3%, on
  four pairs) is found in 15% of the repetitions.
- That the standard deviation of the area grows as the length of the window. It does for a free Brownian path; on the
  25 states it grows as the square root (reversible chain, BTC_USDT: 6.1, 18.8 and 54.5 at 50, 500 and 4,000
  moves).
- That the direction of the turn depends on the side of the trade. Exchanging bid and ask changes the sign of both
  imbalances and leaves the area as it is, so a book that treats the sides alike turns the same way after a buy and
  after a sell (K5).
- That C(tau) decays. C is a sum over the moves; when the turning ends it stays at its value (K9 is scored as
  proposed).

## Predictions (step 6)

Written before the run, for both markets. K1 to K7 are mine; K8 and K9 are those of the reply.

- **K1.** Branch A rejects reversibility (p at most 0.025 in the census hours, in both markets).
- **K2.** The rms asymmetry in the census hours is below 0.05: a small effect.
- **K3.** The net flows of the census hours and of the fit hours have a correlation above 0.2 over the pairs.
- **K4.** C differs from zero after shocks (p at most 0.025). This is expected without any circulation.
- **K5.** C(25) has the same sign after buys and after sells.
- **K6.** The reversible chain gives at least half of C(25) from the same states.
- **K7.** D is not significant in at least one of the two markets.
- **K8.** Over all slots the area swept is not different from zero (p above 0.025).
- **K9.** |C(50)| is below |C(25)|.

## Reading rules (step 6)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- If K1 fails, there is no evidence of circulation of these 25 states at the size that the calibration can find (a
  cycle of strength 0.1 on four pairs), and the search on these coordinates ends.
- If K1 holds and K3 fails, the hours have an arrow of time that is not the same flow from one set of hours to the
  other; no flow is described as a property of the book.
- If K1 and K3 hold, the flow is a property of the book in these months. Its size is then the result: with K2 it is
  small, and whether it is a rotation (a cycle around the grid) or an exchange between few states is a question for a
  registered Hodge decomposition, not for this step.
- If D is significant in both markets, a trade changes the path of the book beyond the state; what it changes is
  read from its sign and from the three tau, and it is not called a vortex.
- None of this says that the flow predicts anything. A use for prediction is a separate hypothesis on data that were
  not read, and there are none at present (see below).

## Result of step 6, branch A (run 2026-12-30, 005366f; real books, development months)

`results/mftda/vortex_shock.json`, 64 and 66 census hours, none skipped.

| | BTC_USDT census | BTC_USDT fit | ETH_USDT census | ETH_USDT fit |
|---|---|---|---|---|
| moves | 391,078 | 402,122 | 473,318 | 455,524 |
| Q; mean of the null | 2440; 494 | 1874; 417 | 1929; 508 | 2187; 486 |
| p (the smallest possible is 0.0001) | 0.0001 | 0.0001 | 0.0001 | 0.0001 |
| rms asymmetry above the null | 0.071 | 0.060 | 0.055 | 0.061 |

The correlation of the net flows of the census hours with those of the fit hours over the 300 pairs is 0.880 and 0.844.

- **K1 holds.** Reversibility is rejected in both markets.
- **K2 fails, upwards.** The rms asymmetry in the census hours is 0.071 and 0.055, not below 0.05.
- **K3 holds.** 0.880 and 0.844, above 0.2.

Verdict (the reading rules): K1 and K3 hold, so the net flow is a property of the book in these months, at the
resolution of 100 ms and on these 25 states. A stationary net flow has no sources, so it is made of cycles; this does not
make it a rotation of the plane.

Looked at after the run, not registered, a hypothesis only: the largest net flows leave the extreme states by one bin
at a time and return to them by jumps of several bins, on both coordinates, and also along the edges of the grid
where only one imbalance changes. That is the pattern of a ratchet (a sudden displacement and a gradual return). The
flow and its mirror under the exchange of bid and ask have a correlation of 0.94 in both markets. The signed area of the
flow is 0.57 (BTC_USDT) and 0.17 (ETH_USDT) of the sum of the absolute areas in the census hours. One candidate cause is the
relabelling of the levels when the best price moves. It is not tested here.

## Step 6, branch B: the first run is void, and is repeated (2026-12-30)

**What went wrong.** The reader of the monthly trade files stopped at the first line later than the last wanted hour. This
is right for a file in time order. The order had been checked in stage 1 on files of October 2026 only. A check of
all files of the census months (run after the result was seen) found that the files from August 2021 to November 2022
run from the end of the month to its start, but for ETH_USDT 2022-08; from December 2022 all run forwards. The reader found no
trade in 44 of the 64 hours of BTC_USDT and 42 of the 66 of ETH_USDT, although every hour has trades in its file. The guard
of the run counted the files that were read, not the hours with trades, and did not see it.

**What the void run gave** (20 and 24 hours, all but two of them from December 2022 on): p of C 0.44 and 0.86, p of D
0.86 and 0.041, all slots 0.29 and 0.86. By the letter K5, K7 and K8 held and K4, K6 and K9 failed. These are not counted.

**What changes.** The whole file is read whatever its order, and an hour without any trade no longer counts as an hour with
trades. Nothing else changes: the statistic, the thresholds, the random seed, the predictions K4 to K9 and their
bands are those of the registration. The author of the correction had seen the numbers above. The result goes to
`results/mftda/vortex_shock_rerun.json`; the first file is kept. Branch A is computed again with the same seed and has to
give the same numbers. The scores of K4 to K9 are those of the second run.

## Result of step 6, branch B (second run 2026-12-30, 57357cb; real books, development months)

`results/mftda/vortex_shock_rerun.json`, 233 seconds. All 64 and 66 hours have trades; 56,131 of 65,437 shocks of
BTC_USDT and 86,369 of 100,152 of ETH_USDT found controls. Branch A gave the same numbers as in the first run. Area
in units of one bin, at 10, 25 and 50 moves, with the p-value over the three:

| | BTC_USDT | p | ETH_USDT | p |
|---|---|---|---|---|
| C, after a shock | 0.264, 0.743, 1.475 | 0.005 | 0.138, 0.343, 0.661 | 0.24 |
| all slots | 0.258, 0.638, 1.267 | 0.006 | 0.094, 0.205, 0.399 | 0.39 |
| D, shock minus matched slots without a trade | 0.040, 0.103, 0.174 | 0.010 | 0.066, 0.143, 0.247 | 0.0015 |
| reversible chain from the same states | -0.180 at all three | | -0.102 at all three | |

- **K4 fails.** C differs from zero in BTC_USDT only.
- **K5 holds.** C(25) after buys and after sells: 0.757 and 0.730, 0.404 and 0.283. The turn has the same direction.
- **K6 fails.** The reversible chain gives an area of the opposite sign.
- **K7 fails.** D is significant in both markets.
- **K8 fails.** Over all slots the area differs from zero in BTC_USDT (it does not in ETH_USDT).
- **K9 fails.** |C(50)| is about twice |C(25)|.

Verdict (the reading rules): D is significant in both markets, so a trade changes the path of the book beyond the pair of
states it leaves. The effect is 0.10 and 0.14 of one bin's area over 25 moves. It is a difference between slots with and
without a trade, which also differ in how busy the market is, so it is not shown to be caused by the trade. The proposal
behind this branch, a circulation that is born with a trade and dies out within 50 moves, is not what the data show: the
area over all slots is 0.86 (BTC_USDT) and 0.60 (ETH_USDT) of that after a shock, and it grows in proportion to the number
of moves up to 50. In BTC_USDT the turning is a steady background.

## Step 7: does the net flow pass through the moves of the price? (registered 2026-12-30)

**Why.** The net flow of step 6 looked, after the run, like a ratchet: long jumps away from the centre of the grid and
short steps back. One candidate cause is mechanical: when the best price moves, the levels are relabelled, both
imbalances jump at once, and then come back step by step. This step tests the ratchet on hours that no step of this plan
has read, and asks how much of the flow needs a change of price to close.

**Data read.** The good development hours at offsets 0 and 30 of every 60 (130 and 133 hours; steps 3 to 6 read
offsets 15 and 45), with the edges of step 4. No trades.

**The split.** A move between two states is a price move if in the same 100 ms slot the mid changed or the spread changed
its class (one tick, two, three or more); otherwise it is quiet. A price that moves and comes back inside one slot is
not seen. J = J_price + J_quiet, per hour and pair.

**What is computed.**

- Q, its p-value and the rms asymmetry as in step 6, and the correlation with the net flow of the fit and census hours
  together (the template).
- The share of the new flow along the template that price moves carry, in the metric 1 / N. The template comes from other
  hours, so the share is not inflated by the noise of these.
- J_quiet split into a gradient part, N_uv (phi_u - phi_v), and a cyclic part without sources (a Hodge decomposition on the
  graph of the quiet moves, metric 1 / N_quiet). The whole flow has no sources, so what the quiet moves carry from state
  to state on balance is brought back by price moves: this is the gradient part. The cyclic part turns with the price
  unchanged. Energies are taken above the mean of the flipped hours.
- The ratchet: per hour, the mean length (sum of the changes of both bins) of the moves that leave the centre, less that of
  the moves that approach it. The distance from the centre is the sum of the two absolute bin coordinates.
- The signed area of the flow per 1,000 moves.

Each of these changes sign when time is reversed, also for the price moves alone, so each p-value comes from 9,999 random
sign flips of whole hours. On synthetic reversible hours (the chains of the fit hours, longer moves labelled as price moves
more often, 200 repetitions) the six tests reject in 0.010 to 0.035 of the cases at the level 0.025.

**Known before this registration**, from the fit hours: the ratchet is +0.048 (BTC_USDT) and +0.069 (ETH_USDT), p 0.0001
in both; the area is +25.6 (p 0.001) and +13.2 (p 0.17) per 1,000 moves. So L1, L2 and L6 are replications, not
discoveries. Nothing is known about the split by price.

## Predictions (step 7)

For both markets unless stated.

- **L1.** Reversibility is rejected (p at most 0.025) and the correlation with the template is above 0.7.
- **L2.** The ratchet is positive with p at most 0.025.
- **L3.** Price moves carry a larger share of the flow than their share of the moves.
- **L4.** At least half of the energy of the quiet flow is gradient: it closes only through price moves.
- **L5.** The cyclic part of the quiet flow is not zero (p at most 0.025).
- **L6.** In BTC_USDT the area is positive with p at most 0.025.

## Reading rules (step 7)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- If L1 fails, the flow of step 6 is not a property of the book in these months, and the line stops.
- If L4 holds, most of the flow of the quiet moves is the way back after a price move. The flow is then described as a
  relaxation after a change of price, and not as a vortex.
- If L4 fails and L5 holds, most of the quiet flow turns with the price unchanged; the relabelling of the levels does not
  explain it, and what drives it is the next question.
- If L5 fails, no turning is seen without a change of price.
- L3 alone does not decide the mechanism: a price move is longer than a quiet one and can carry more flow for that reason.
- None of this says that the flow predicts anything.

## Result of step 7 (run 2026-12-30, 01039a4; real books, development months)

`results/mftda/vortex_price.json`, 368 seconds, 130 and 133 hours not read before, none skipped.

| | BTC_USDT | ETH_USDT |
|---|---|---|
| moves; share with a change of price | 834,988; 0.110 | 983,054; 0.153 |
| whole flow: Q, mean of the null, p | 3939, 467, 0.0001 | 3815, 511, 0.0001 |
| rms asymmetry | 0.065 | 0.058 |
| correlation with the flow of step 6 | 0.924 | 0.911 |
| share of the flow in moves with a change of price | 0.684 | 0.689 |
| quiet flow: share of its energy that is gradient | 0.704 | 0.491 |
| cyclic part of the quiet flow: rms asymmetry, p | 0.032, 0.0002 | 0.054, 0.0001 |
| ratchet, p | +0.050, 0.0001 | +0.073, 0.0001 |
| area per 1,000 moves, p | +24.5, 0.0001 | +10.1, 0.17 |

**L1, L2, L3, L5 and L6 hold. L4 fails**: the gradient share is 0.491 in ETH_USDT, below 0.5.

Verdict (the reading rules): the flow and its ratchet are properties of the book in these months. In BTC_USDT most of the
quiet flow closes through moves of the price; in ETH_USDT about half of it does. L5 holds: a part turns while the best prices
are the same at both ends of the slot.

Looked at after the run, a hypothesis only: in that part the quiet moves that change both imbalances at once are 0.10 and
0.13 of the quiet moves and carry 0.60 and 0.48 of its energy; its signed area is near zero in BTC_USDT (+2 per 1,000 quiet
moves) and negative in ETH_USDT (-35). It looks like the same ratchet, and not like a rotation common to both markets.

## Step 8: the flow at an unchanged price on a fixed grid of prices (registered 2026-12-30)

**Why.** Two mechanical causes are open for the part that turns at an unchanged price. (1) The levels 2 to 5 are ranks: when a
level appears or empties among them, the others are renumbered and a size from further away comes in. (2) The price can move
and come back inside one 100 ms batch. This step removes both and is the last one of this line on these states.

**The fixed band.** The deep imbalance is taken over the sizes at 1 to W ticks behind the best price of each side, the best
price left out. While both best prices stand still, the band is the same set of prices. W is the smallest of 3, 6, 10, 20, 50
and 100 ticks that reaches the median distance of level 5 in the fit hours (offset 15), so that the band holds about the
same part of the book as the levels 2 to 5. Two bands are reported beside it and not scored: 1 to 3 and 4 to 6 ticks. Edges
of the five bins from the fit hours; the edges of the best imbalance are those of step 4. An empty band counts as 0 and its
share is reported.

**Hidden moves of the price.** The rows of a batch are in the order of the update ids (an hour with a break in the ids is
skipped). The two best prices are followed row by row. A slot is `price` if a best price differs between its two ends,
`hidden` if not but a best price left its place at some row, `clean` otherwise. A row that merges several updates can still hide a
move; the archive does not show it.

**Data read.** Hours at offsets 7, 22, 37 and 52 of every 60 (about 260 per market; steps 3 to 7 read 0, 15, 30 and 45),
development months only. No trades. The levels 2 to 5 are computed on the same hours, so the two readings are compared on the
same data.

**The statistic.** The cyclic part (step 7) of the net flow of the clean moves on the fixed band, with 9,999 sign flips of
whole hours. `kept` is its rms asymmetry over that of the quiet moves (hidden and clean) on the levels 2 to 5. The verdict, per
market:

| p on the fixed band, clean moves | kept at least 0.5 | kept below 0.5 |
|---|---|---|
| at most 0.01 | V | R with a remainder |
| above 0.01 | undecided | R |

V: the flow at an unchanged price belongs to the liquidity itself. R: it was made by the numbering of the levels and by hidden
moves of the price. The bar on p is that of the proposal; the bar on `kept` is added because on this many moves a small rest can
be significant, and because a p-value above 0.01 alone does not show that nothing is left. If the quiet cyclic part does not
repeat on the levels 2 to 5 (p above 0.025) there is nothing to explain.

**What V would not mean.** A cyclic flow at a fixed price is not by itself a vortex: a sudden cancellation and a gradual refill
at the same prices give a ratchet and also a cyclic flow. The ratchet of the clean moves is reported for this.

## Predictions (step 8)

For both markets.

- **M1.** The cyclic part of the quiet flow repeats on the levels 2 to 5 (p at most 0.025).
- **M2.** At least 3% of the quiet moves are hidden.
- **M3.** Leaving out the hidden moves lowers the rms asymmetry of the cyclic part on the levels 2 to 5.
- **M4.** On the fixed band less than half of it is kept.
- **M5.** What is left on the fixed band is still not zero (p at most 0.01).
- **M6.** The whole flow on the fixed band rejects reversibility (p at most 0.025).
- **M7.** The ratchet on the fixed band is positive (p at most 0.025).

M4 and M5 together say: R with a remainder.

## Reading rules (step 8)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- The same verdict in both markets is the result of the line. Different verdicts are reported per market and no common
  mechanism is claimed.
- R, or R with a remainder: the line is closed with "a ratchet, mostly made by moves of the price and by the numbering of the
  levels".
- V: the line is closed with "the liquidity at fixed prices is irreversible in time"; whether the clean moves have a
  ratchet decides if this is again a sudden change and a gradual return. The word vortex is not used for it.
- M6 or M7 failing on the fixed band means that the ratchet itself depended on the numbering of the levels, which would change
  the reading of steps 6 and 7.
- None of this says that the flow predicts anything, nor that it holds outside two contracts of one venue in 2021 to 2023.

## Result of step 8 (run 2026-12-30, 0c292c9; real books, development months)

`results/mftda/vortex_fixed.json`, 1,578 seconds, 259 and 265 hours not read before, none skipped. Level 5 lies at 18.5
ticks (BTC_USDT) and 5.0 ticks (ETH_USDT) in the fit hours, so the band is 1 to 20 and 1 to 6 ticks. It is empty on both sides
in 0.011 and 0.002 of the slots.

| rms asymmetry (p) | BTC_USDT, levels 2 to 5 | BTC_USDT, band | ETH_USDT, levels 2 to 5 | ETH_USDT, band |
|---|---|---|---|---|
| whole flow | 0.070 (0.0001) | 0.048 (0.0001) | 0.066 (0.0001) | 0.060 (0.0001) |
| cyclic part, price unchanged | 0.0333 (0.0001) | 0.0402 (0.0001) | 0.0483 (0.0001) | 0.0584 (0.0001) |
| cyclic part, clean moves | 0.0334 (0.0001) | **0.0403 (0.0001)** | 0.0483 (0.0001) | **0.0584 (0.0001)** |
| share of the flow in price moves | 0.725 | 0.530 | 0.693 | 0.460 |
| ratchet, all moves | +0.053 (0.0001) | +0.019 (0.0086) | +0.072 (0.0001) | +0.043 (0.0001) |
| ratchet, clean moves | +0.017 (0.0001) | +0.022 (0.0001) | +0.022 (0.0001) | +0.022 (0.0001) |

**Verdict: V in both markets** (p 0.0001; kept 1.21 and 1.21).

- **M1, M5, M6 and M7 hold.**
- **M2 fails.** 0.0024 and 0.0029 of the quiet moves on the levels are hidden, not 0.03.
- **M3 fails.** Leaving them out changes nothing in the third decimal.
- **M4 fails.** All of the asymmetry is kept, not less than half. The expected verdict, R with a remainder, was wrong.

Reading (the rules fixed before the run): the line is closed with "the liquidity at fixed prices is irreversible in time".
The clean moves have a ratchet, so it is again a sudden change and a gradual return, and not called a vortex. The value 1.21 is
not a sign that the flow is stronger on fixed prices: the two readings have different states and different numbers of moves.

The numbering of the levels was not without effect: on the band the ratchet of all moves is smaller (0.35 of its size in BTC_USDT,
0.60 in ETH_USDT) and price moves carry about half of the flow instead of 0.7. In steps 6 and 7 part of what was carried by moves
of the price was this renumbering. On the two narrow bands of BTC_USDT (1 to 3 and 4 to 6 ticks, empty in about a third of the
slots) the ratchet of all moves is not significant (p 0.33 and 0.65); that of the clean moves is (p 0.0001).

Looked at after the run, a description only: on the band the clean moves that change both imbalances at once are 0.10 and 0.12 of
the clean moves and carry 0.57 and 0.44 of the energy of the cyclic part. The largest flows leave the states in which both
imbalances point to the same side, one bin and one coordinate at a time. The flow equals its mirror under the exchange of bid
and ask (correlation 0.97 in both markets), and the two markets have a correlation of 0.69 over the pairs. Its signed area is near
zero in BTC_USDT (-2 per 1,000 moves) and -26 in ETH_USDT. So the book tips to one side at once, near the price and behind it, and
levels out in steps.

What stays open: what tips the book (large orders, or many cancellations at once), whether a row that merges updates hides moves
of the price, and whether any of this helps to predict a price. No data are clean for the last question.

## Step 9: other contracts (registered 2026-12-31)

**Why.** Step 8 rests on two contracts. This step repeats it, with the same statistic and the same bars, on contracts whose
books this line has not read. No new claim about the mechanism is tested.

**Related work found after step 8** (a search of 2026-12-31, not exhaustive). Yeo, Cha and Hwang (arXiv 2610.16151, October
2026) measure the irreversibility of order book paths of Nasdaq stocks with a neural classifier. So the irreversibility of a book is
not claimed as new here; the form of the flow, its part at unchanged best prices and the fixed grid of prices were not found
there. Both this paper and Choi (Frontiers in Physics 2026, daily bars of cryptocurrencies) were read through an automatic
summary, not in full.

**Probe of the archive before this registration** (2026-12-31; availability and integrity only, no state of a book was
counted). Ten hours drawn at random from the development months, the same for all contracts. The book file exists in 10 of 10
hours for SOL, DOGE, XRP and 14 further contracts; the slices exist in none of these hours for any contract but BTC_USDT and
ETH_USDT. (This is why step 8 of gatebook-plan.md found nothing: its probe asked for both files.) Hours that replay clean, are
complete and link to the next hour: SOL_USDT 9 of 10, DOGE_USDT 10, XRP_USDT 10.

**Contracts.** Main: SOL_USDT, DOGE_USDT, XRP_USDT, named before the probe as the most liquid after BTC and ETH. Wide: BNB_USDT,
AVAX_USDT, DOT_USDT, FIL_USDT, MATIC_USDT, NEAR_USDT, which had book files in the probe and are not among the nine contracts of step
8 of gatebook-plan.md. The other eight of those nine stay unread. XRP_USDT is one of the nine: from here on its development
months are read, for the flow only and not for prices or labels.

**A good hour without slices.** An hour is good if its replay is clean, its last row comes at least 50 minutes after the snapshot,
and the book at its end equals the snapshot of the next hour level by level with the same update id. On the development hours of BTC_USDT and
ETH_USDT in the survey of gatebook-plan.md 1,306 hours pass this rule, and the slices confirm 1,305 of them. A contract enters if
at least 70% of its fit hours and of its test hours are good.

**Hours.** From 2021-08-01 to 2023-08-31: every 71st hour from the tenth (258 test hours, all hours of the day), every 284th from
the 45th (65 fit hours), without overlap, the same for every contract. The contracts are therefore not independent of each
other, and the number of contracts that repeat is a description and not a test.

**The statistic** is that of step 8: 25 states, the band of 1 to W ticks, moves split into price, hidden and clean, the cyclic part of
the net flow of the clean moves, 9,999 sign flips of whole hours. The edges of both imbalances and W are fitted per contract on
its fit hours. The tick is the one found in the snapshot of each hour; the ticks met are reported.

**A contract repeats the result** if its verdict is V (p at most 0.01 on the fixed band, and at least half of the rms asymmetry of the
quiet moves on the levels 2 to 5 kept) and the ratchet of its clean moves is positive with p at most 0.01.

| outcome | main contracts | wide contracts |
|---|---|---|
| repeats | all three | at least 4 of 6 |
| repeats on part of the contracts | two, or three with fewer than 4 of the wide | any |
| does not repeat | none or one | any |
| not tested | fewer than two of the main enter | any |

## Predictions (step 9)

- **N1.** The whole flow on the fixed band rejects reversibility in the three main contracts (p at most 0.01).
- **N2.** The verdict is V in the three main contracts.
- **N3.** The ratchet of the clean moves is positive in the three main contracts (p at most 0.01).
- **N4.** The cyclic flow of the clean moves of each main contract has a correlation above 0.5 with that of BTC_USDT and ETH_USDT
  together (0.69 between those two).
- **N5.** The verdict is V in at least 4 of the 6 wide contracts.
- **N6.** At least 4 of the 6 wide contracts repeat the result in full.

## Reading rules (step 9)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- "Repeats" is stated as: on eleven contracts of one venue in 2021 to 2023, with the numbers per contract. It is not a law of
  the market; another venue is a separate step.
- "On part of the contracts": the contracts that fail are named, and what sets them apart (tick, spread, number of moves) is a
  hypothesis for a later step.
- "Does not repeat": the result of step 8 is described as one of BTC_USDT and ETH_USDT on this venue.
- A contract with few moves can fail for lack of power; a p-value above 0.01 is reported with the rms asymmetry and the number of
  moves and is not read as the absence of a flow.
- None of this says why the book tips, nor that the flow predicts anything.

## Result of step 9 (run 2026-12-31, cabeb12; real books, development months)

`results/mftda/vortex_wide.json`, 1,830 seconds. All nine contracts enter: 237 to 246 of 258 test hours are good (eight hours are
missing for every contract), 59 to 62 of 65 fit hours. Every p-value of the clean cyclic flow is 0.0001, the smallest possible.

| contract | spread of one tick | band, ticks | clean cyclic flow, rms | kept | ratchet of clean moves (p) | like BTC and ETH | repeats |
|---|---|---|---|---|---|---|---|
| SOL_USDT (main) | 0.22 | 100 | 0.077 | 2.42 | +0.000 (0.95) | 0.18 | no |
| DOGE_USDT (main) | 0.53 | 20 | 0.058 | 2.79 | +0.002 (0.60) | 0.11 | no |
| XRP_USDT (main) | 0.87 | 6 | 0.055 | 1.24 | +0.021 (0.0001) | -0.16 | yes |
| BNB_USDT | 0.37 | 100 | 0.044 | 1.74 | +0.006 (0.089) | 0.17 | no |
| AVAX_USDT | 0.04 | 50 | 0.109 | 2.34 | +0.030 (0.0001) | 0.14 | yes |
| DOT_USDT | 0.16 | 20 | 0.070 | 2.02 | +0.009 (0.057) | 0.09 | no |
| FIL_USDT | 0.47 | 6 | 0.035 | 1.09 | +0.011 (0.0086) | 0.07 | yes |
| MATIC_USDT | 0.05 | 20 | 0.103 | 2.49 | +0.019 (0.0020) | 0.22 | yes |
| NEAR_USDT | 0.01 | 20 | 0.072 | 2.43 | +0.009 (0.053) | 0.18 | no |

**Outcome: does not repeat.** One of the three main contracts and three of the six wide ones pass both bars.

- **N1, N2 and N5 hold.** The whole flow rejects reversibility in the three main contracts; the verdict is V in all nine.
- **N3 fails.** The ratchet of the clean moves is zero in SOL_USDT and DOGE_USDT.
- **N4 fails.** The clean cyclic flow of the main contracts has a correlation of 0.18, 0.11 and -0.16 with that of BTC_USDT and
  ETH_USDT, not above 0.5.
- **N6 fails.** Three of the six wide contracts repeat in full, not four.

Verdict (the reading rules): the ratchet of step 8 is described as a result of BTC_USDT and ETH_USDT on this venue. What holds on all
eleven contracts is weaker: with the best prices unchanged and on fixed prices the liquidity is irreversible in time. Its form is not
the same everywhere. The contracts share the venue and the hours, so nine rejections are not nine independent tests. `kept` above 1
compares two different sets of states and is not a gain.

Looked at after the run, a hypothesis only:

- Seven of the nine (SOL, DOGE, BNB, AVAX, DOT, MATIC, NEAR) have flows like each other: the 21 correlations between them are 0.43 to
  0.83. XRP_USDT is opposite to them (-0.28 to -0.56).
- In these seven the clean cyclic flow has a signed area of one sign, -30 to -107 per 1,000 clean moves (BNB -30, DOT -37, DOGE -54,
  NEAR -64, SOL -70, MATIC -93, AVAX -107); BTC_USDT has -2, ETH_USDT -26, FIL_USDT +9, XRP_USDT +48. The sign says that the
  imbalance at the best price moves towards that of the band behind it, and the band turns later. In XRP_USDT the order is reversed.
- The area seems to go with the spread: the two contracts with the spread most seldom at one tick after NEAR (AVAX, MATIC) have the largest
  negative area, and the contract with the spread most often at one tick among the nine (XRP) the largest positive one.
- No p-value was computed for the area of the clean flow. This is a rotation in the sense that steps 7 and 8 did not find in
  BTC_USDT, and it needs hours not read before.
- On the levels 2 to 5 the ratchet of the clean moves has p at most 0.01 in eight of the nine (not BNB_USDT); on the band it is gone in
  SOL_USDT and DOGE_USDT. There the numbering of the levels did make it.

## Step 10: does the flow at fixed prices turn, and which way? (registered 2026-12-31)

**Why.** After step 9 the clean cyclic flow had a negative signed area in seven contracts (SOL, DOGE, BNB, AVAX, DOT, MATIC, NEAR) and a
positive one in XRP_USDT. That was seen on the same hours that gave the idea and had no p-value. This step measures it on new
hours, with the sign of each contract fixed in advance.

**The area** is that of the cyclic part of the net flow of the clean moves on the fixed band, in units of one bin, per 1,000 clean
moves; the coordinates are (best, band). A negative area means that the band moves first and the imbalance at the best price follows;
a positive one the reverse. It is a statement about order in time and not about who trades or why. Exchanging bid and ask leaves it
as it is. It changes sign when time runs backwards, so its p-value (two-sided) comes from 9,999 sign flips of whole hours. The null
is exact for hours that are independent and reversible, whatever the memory inside an hour.

**Data read.** Every 71st development hour from the 40th (257 hours), the same for the eleven contracts. Step 9 read other hours of
the nine contracts. For BTC_USDT and ETH_USDT the hours that steps 3 to 8 read are taken out (249 and 247 are left). A good hour is
that of step 9. The states, the bands and the edges are those of step 8 (BTC, ETH) and step 9 (the nine); nothing is fitted.

**The spread.** The share of the slots with a spread of one tick is compared with the area in two ways.

- Across the eleven contracts: a rank correlation. In steps 8 and 9 it was +0.77. New hours are not new contracts, so finding it again
  is not new evidence for a law, and it has no p-value.
- Across the hours of each contract: the rank correlation of the two hourly series, averaged over the contracts. Its null law comes from
  all circular shifts of one series against the other, which keeps the memory of both and the common hours of the contracts
  (one-sided, positive; an hour needs 200 clean moves). This is the test of the idea that a tight spread changes the turn.

**Outcome.**

| outcome | |
|---|---|
| the turn is confirmed | at least 6 of the 7 negative with p at most 0.01, and XRP_USDT positive with p at most 0.01 |
| confirmed in part | at least 4 of the 7 negative with p at most 0.01 |
| not confirmed | otherwise |

## Predictions (step 10)

- **O1.** The area is negative with p at most 0.01 in all seven.
- **O2.** It is positive with p at most 0.01 in XRP_USDT.
- **O3.** It is near zero in BTC_USDT, ETH_USDT and FIL_USDT: the 95% interval (area and 1.96 standard errors) lies inside -30 to +30, the
  size of the smallest of the seven in step 9. (Proposed with the step; O4 speaks against it for ETH_USDT.)
- **O4.** It is negative with p at most 0.01 in ETH_USDT (-26 in step 8).
- **O5.** The rank correlation across the contracts is above 0.5.
- **O6.** The mean rank correlation over the hours is positive with p at most 0.05.

## Reading rules (step 10)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- "Confirmed": in these contracts the flow at fixed prices turns, with the band ahead of the best price in the seven and behind it in
  XRP_USDT. It may be called a rotation in the plane of the two imbalances.
- O6 holds: inside a contract the turn goes with the spread, which speaks for the tick as a part of the cause. O5 without O6: the
  contracts differ in the spread and in the turn, and in much else; no cause is named.
- Two separate regimes, a ratchet for a tight spread and a rotation for a wide one, are not what step 9 shows: AVAX_USDT and MATIC_USDT
  have the largest areas and also a ratchet, and DOGE_USDT turns with a spread of one tick in half of the slots. The ratchet is
  reported beside the area for each contract. A smooth relation would not be a phase transition.
- Who moves the band is not observed. Large traders, market makers or anyone else are not identified by these data.
- None of this says that the flow predicts a price.

## Result of step 10 (run 2026-12-31, 1e12946; real books, development months)

`results/mftda/vortex_turn.json`, 2,018 seconds. All eleven contracts enter, with 212 to 245 good hours.

| contract | area per 1,000 clean moves (se) | p | step 8 or 9 | ratchet (p) | spread of one tick |
|---|---|---|---|---|---|
| AVAX_USDT | -112 (12) | 0.0001 | -107 | +0.017 (0.016) | 0.04 |
| MATIC_USDT | -92 (9) | 0.0001 | -93 | +0.015 (0.011) | 0.05 |
| SOL_USDT | -67 (8) | 0.0001 | -70 | -0.001 (0.85) | 0.22 |
| NEAR_USDT | -63 (9) | 0.0001 | -64 | +0.024 (0.0001) | 0.01 |
| DOGE_USDT | -55 (6) | 0.0001 | -54 | +0.008 (0.087) | 0.52 |
| DOT_USDT | -45 (5) | 0.0001 | -37 | -0.002 (0.65) | 0.15 |
| BNB_USDT | -33 (4) | 0.0001 | -30 | +0.008 (0.035) | 0.39 |
| XRP_USDT | +47 (5) | 0.0001 | +48 | +0.021 (0.0001) | 0.85 |
| ETH_USDT | -38 (8) | 0.0001 | -26 | +0.026 (0.0001) | 0.99 |
| BTC_USDT | -3 (7) | 0.74 | -2 | +0.026 (0.0001) | 0.99 |
| FIL_USDT | -0 (4) | 0.95 | +9 | +0.008 (0.040) | 0.48 |

**Outcome: the turn is confirmed** (7 of 7 negative, XRP_USDT positive).

- **O1, O2, O4, O5 and O6 hold.** The rank correlation of the area with the share of one-tick spread is +0.74 across the contracts and
  +0.150 on average over the hours, p 0.0040 (the smallest possible with 247 shifts).
- **O3 fails**, by ETH_USDT: its area is not near zero. BTC_USDT and FIL_USDT pass the bar.

Verdict (the reading rules): taken over the two years, in seven contracts and in ETH_USDT the flow at fixed prices turns with the band
ahead of the best price, and in XRP_USDT with the band behind it. It may be called a rotation in the plane of the two imbalances. O6
holds, which speaks for the spread as a part of the cause, but weakly (see below). The rotation is a property of the average flow;
no single path was followed around a loop.

Looked at after the run, not registered. **The turn is not constant in time.** Means of the hourly area:

| contract | 2021-08 to 2022-01 | 2022-02 to 2022-07 | 2022-08 to 2023-01 | 2023-02 to 2023-08 |
|---|---|---|---|---|
| BTC_USDT | -74 | +22 | +19 | +20 |
| ETH_USDT | -108 | -3 | 0 | -24 |
| SOL_USDT | -70 | -62 | -71 | -30 |
| DOGE_USDT | -110 | -74 | -11 | +9 |
| XRP_USDT | +118 | +21 | +18 | +34 |
| BNB_USDT | -97 | -44 | +10 | +8 |
| AVAX_USDT | -181 | -100 | -58 | -22 |
| DOT_USDT | -55 | -69 | -24 | -23 |
| FIL_USDT | -58 | -23 | +17 | +46 |
| MATIC_USDT | -142 | -95 | -63 | -20 |
| NEAR_USDT | -52 | -36 | -58 | -18 |

- In most contracts the size is largest in the first half-year and much smaller in the last period, at the same time. That is a change of the
  venue or of the market as a whole, and the spread of a contract does not explain it. "Near zero" in BTC_USDT and FIL_USDT is the sum of
  a negative and a positive part.
- FIL_USDT is the clearest case for the spread: the share of one-tick spread rose from 0.11 to 0.91 and the area went from -58 to +46. But
  DOGE_USDT and BNB_USDT lost their turn without such a rise.
- The relation over the hours rests in part on this common drift. With the mean of each calendar month taken out of both series the mean
  rank correlation is 0.059 (p 0.008), with a quadratic trend taken out 0.070 (p 0.028); without FIL_USDT it is 0.108, without
  FIL_USDT and MATIC_USDT 0.079 (p 0.004 in both).

So a statement for a paper has to name the period. A test on another venue whose books start in 2023 has to be compared with these
contracts in 2023, where the turn is weak, and not with the average of the two years.

## Step 11: a second venue (registered 2026-12-31)

**Why.** Steps 3 to 10 read one venue. Two statements are taken to another one: at unchanged best prices the liquidity is irreversible
in time (eleven contracts of Gate), and the flow turns, with a sign that belongs to the contract (step 10).

**Data.** The public daily book files of Bybit for linear contracts (quote-saver.bycsi.com): 500 levels a side, a snapshot and then a
message about every 100 ms. The terms of use were left to the owner of this repository to check; the files are read and
deleted, and none is passed on. One file (XRPUSDT, 2023-08-15) was opened before this registration to learn the format; no state was counted. It has
667,688 deltas without a break in the counter `u` and a snapshot at the end of the day. The archive starts in January 2023. That day
is one of the 25 test days; it stays, because only its format was seen.

**Days.** From 2023-01-20 to 2023-08-31 every ninth day (25 test days) and every 45th from the fifth (5 fit days, Bybit only), the same
for the eleven contracts. A Bybit day is good if `u` has no break, every later snapshot equals the replayed book exactly, and 23 hours are
covered. On Gate eight hours of each test day (01, 04, ... 22) are read with the rule of step 9; some of them were read in earlier steps, which is
of no matter here because Gate is the reference and not the test. A contract enters on a venue with at least 70% of the days or hours.

**What is measured.** The 25 states of step 8, with the bin edges and the band fitted on the fit days for Bybit and those of steps 8 and 9 for
Gate. A Bybit message does not show the order of its changes, so a price that left and came back inside it is not seen; on both venues all
moves with the same best prices before and after are taken (in steps 8 and 9 the hidden ones were 0.2% to 2% of these and changed
nothing). The cyclic part of their net flow, its signed area per 1,000 moves, and the correlation of the flow between the venues. All tests flip the
sign of whole days (9,999 times), which needs no independence of the hours of a day.

**The reference signs** are those of the turn on Gate from 2023-02 to 2023-08 in step 10, for the seven contracts with a |t| above 3 there: BTC,
XRP and FIL positive; ETH, SOL, DOT and NEAR negative. DOGE, BNB, AVAX and MATIC had no clear sign in those months and are reported only.

**Outcome for the turn.**

| outcome | |
|---|---|
| not tested | fewer than 9 contracts enter on Bybit |
| no reference | Gate shows fewer than 5 of its 7 signs on these days (p at most 0.01) |
| carries over | at least 5 of the 7 signs on Bybit with p at most 0.01, and at most one opposite |
| is reversed | at least 5 opposite signs with p at most 0.01 |
| does not carry over | otherwise |

## Predictions (step 11)

- **Q1.** On Bybit the cyclic flow at unchanged best prices has p at most 0.01 in at least 9 of the 11 contracts.
- **Q2.** The flow of a contract on Bybit has a correlation above 0.5 with that on Gate in at least 6 of the 11.
- **Q3.** The turn carries over: at least 5 of the 7 signs, at most one opposite.
- **Q4.** Gate repeats at least 5 of its 7 signs on these days.

Q1 is the one expected with some confidence. Q2 and Q3 are close to a guess: the tick sizes and the spreads of the two venues differ, and step
10 found that the turn changes with time and, weakly, with the spread.

## Reading rules (step 11)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- Q1 holds: irreversibility at unchanged best prices is stated for two venues. It is not a law of all markets.
- "Carries over": the direction of the turn belongs to the contract and not to the venue.
- "Is reversed" or "does not carry over": the turn is a property of the book of one venue, and a paper says so.
- "No reference": nothing is said about the turn on Bybit; its numbers are reported.
- The two venues trade the same coins at the same time, so agreement does not make two independent samples of the market.

## Result of step 11 (run 2026-12-31, 87be228; real books, 25 days of 2023)

`results/mftda/vortex_venue.json`, 2,813 seconds. All eleven contracts enter on both venues. On Bybit 274 of 275 test days are whole: the
replayed book equals every closing snapshot exactly; one day of FIL is left out because of an order at a price outside the range of the
reader. The p-value of the cyclic flow is 0.0001 everywhere but SOL_USDT on Gate (0.0005).

| contract | Bybit rms | Bybit area (p) | Bybit spread of one tick | Gate rms | Gate area (p) | Gate spread of one tick | alike |
|---|---|---|---|---|---|---|---|
| BTC_USDT | 0.051 | +7 (0.3281) | 1.00 | 0.068 | +28 (0.0044) | 1.00 | +0.60 |
| ETH_USDT | 0.053 | +7 (0.1975) | 1.00 | 0.077 | -21 (0.1322) | 1.00 | +0.66 |
| SOL_USDT | 0.093 | +67 (0.0001) | 1.00 | 0.035 | -3 (0.4415) | 0.19 | -0.12 |
| DOGE_USDT | 0.112 | +80 (0.0001) | 1.00 | 0.060 | +41 (0.0001) | 0.52 | +0.49 |
| XRP_USDT | 0.089 | +48 (0.0001) | 1.00 | 0.077 | +46 (0.0001) | 0.98 | +0.87 |
| BNB_USDT | 0.063 | +30 (0.0001) | 1.00 | 0.049 | +17 (0.0294) | 0.41 | +0.19 |
| AVAX_USDT | 0.073 | +38 (0.0001) | 1.00 | 0.047 | -10 (0.2107) | 0.05 | -0.18 |
| DOT_USDT | 0.124 | +87 (0.0001) | 1.00 | 0.049 | +4 (0.3873) | 0.20 | -0.09 |
| FIL_USDT | 0.106 | +86 (0.0001) | 0.99 | 0.076 | +54 (0.0001) | 0.88 | +0.85 |
| MATIC_USDT | 0.090 | +66 (0.0001) | 1.00 | 0.051 | -6 (0.2760) | 0.08 | -0.23 |
| NEAR_USDT | 0.042 | -17 (0.0001) | 1.00 | 0.039 | -20 (0.0001) | 0.01 | +0.15 |

- **Q1 holds.** The cyclic flow at unchanged best prices has p 0.0001 in all eleven contracts on Bybit.
- **Q2 fails.** The flow of a contract is alike on the two venues (above 0.5) in four of eleven: BTC, ETH, XRP and FIL.
- **Q3 fails.** Of the seven signs three are found on Bybit (XRP, FIL, NEAR) and two are opposite (SOL, DOT).
- **Q4 fails.** Gate shows four of its seven signs on these days (BTC, XRP, FIL, NEAR).

**Outcome for the turn: no reference.** By the reading rules nothing is said about whether the turn carries over. The reference was chosen
badly: the signs came from means over hours without weights, over a period in which the turn of Gate is weak, and SOL, DOT and ETH do not keep
them when moves are pooled over days.

Verdict (the reading rules): irreversibility at unchanged best prices is stated for two venues. The two trade the same coins at the same
time and are not two independent samples.

Looked at after the run, a hypothesis only:

- **On Bybit eight contracts have one common flow.** The 28 correlations between SOL, DOGE, XRP, BNB, AVAX, DOT, FIL and MATIC are 0.86 to 0.97
  (median 0.91), and all eight turn the same way, +30 to +87 with p 0.0001, that is with the band behind the best price. In all eight the
  spread is one tick in 0.99 of the time or more. BTC and ETH are partly like them (0.28 to 0.71) and do not turn. NEAR is the exception: a
  spread of one tick too, but another flow (-0.05 to 0.31) and a turn of -17.
- **On Gate a contract is like its Bybit self the more, the tighter its spread is on Gate.** The rank correlation of the share of one-tick
  spread on Gate with the likeness is 0.83 over the eleven contracts (permutation p 0.003, not registered, contracts not independent). XRP
  and FIL, with 0.98 and 0.88, have 0.87 and 0.85; AVAX, MATIC, SOL and DOT, with 0.05 to 0.20, have -0.23 to -0.09. NEAR and ETH do not fit
  well.
- So the coin does not carry the form of the flow; the tightness of the spread may. The same coin on the same days has another flow where its
  tick is small. The relation of the spread with the area alone is weaker (0.44, p 0.18).

This needs contracts that were not used to find it.

## Step 12: one common flow where the spread is tight? (registered 2026-12-31)

**Why.** After step 11 eight contracts of Bybit had nearly the same cyclic flow at unchanged best prices (correlations 0.86 to 0.97), and Gate
was like them where its spread is tight. That was found by looking. Here it is tested on contracts and days that were not used to find it.

**The template** is the mean of the flows of SOL, DOGE, XRP, BNB, AVAX, DOT, FIL and MATIC on Bybit in step 11, each scaled to length one. It is
computed from the committed file and is not changed.

**Contracts.** ADA, LINK, LTC, ETC, BCH, TRX, EOS, XLM, ATOM, UNI, AAVE, OP, APT, SAND, GALA and ALGO against USDT, linear contracts of Bybit.
Their ticks and spreads were not looked up. On Gate the first eight stay unread.

**Days.** Every ninth day from 2023-01-22 (25 days, none of them read in step 11). The fit days (edges and band, per contract) are the five
of step 11. The reader, the rule of a good day, the states and the tests are those of step 11: day sign flips, 9,999 times.

**Tight** means a spread of one tick for at least 0.95 of the time. The known cases against the idea are kept in mind: of the eleven
contracts of step 11, all tight on Bybit, eight belong to the common flow and BTC, ETH and NEAR do not. So the bar is two thirds and not all.

**Outcome**, over the tight contracts that enter; a contract counts if its flow has a correlation above 0.7 with the template and its area
is positive with p at most 0.01.

| outcome | |
|---|---|
| not tested | fewer than 8 tight contracts |
| a common flow is confirmed | at least two thirds count |
| common to a part of the contracts | at least one third |
| no common flow | fewer |

## Predictions (step 12)

- **R1.** The cyclic flow has p at most 0.01 in at least 85% of the contracts that enter.
- **R2.** At least two thirds of the tight contracts have a correlation above 0.7 with the template.
- **R3.** At least two thirds of the tight contracts have a positive area with p at most 0.01.
- **R4.** Over all contracts the rank correlation of the share of one-tick spread with the likeness to the template is positive with p at most
  0.05 (permutation, one-sided). It is tested only if at least 4 contracts are not tight; otherwise it is reported as not testable.

## Reading rules (step 12)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- "Confirmed": where the spread is one tick, the liquidity of most contracts of Bybit in 2023 has the same irreversible flow at unchanged
  best prices, with the best price ahead of the band. The contracts that do not belong are named, with those of step 11.
- If R4 is not testable, nothing new is said about what happens where the spread is wide; what steps 10 and 11 show on Gate stays a
  hypothesis for that.
- "Part" or "no": the likeness of the eight is described as a finding on those eight.
- The contracts trade in the same market on the same days, so their number is a description and not a count of independent tests.
- None of this says why the flow has this form, nor that it predicts a price.

## Result of step 12 (run 2026-12-31, 3fc8efc; Bybit, 25 days of 2023)

`results/mftda/vortex_common.json`, 793 seconds. All sixteen contracts enter with 25 whole days (BCH 23; two days are left out for an order
at a price outside the range of the reader). The cyclic flow has p 0.0001 in all sixteen.

| contract | like the common flow | area per 1,000 quiet moves (p) | rms asymmetry | spread of one tick | counts |
|---|---|---|---|---|---|
| ADA_USDT | +0.92 | +26 (0.0001) | 0.064 | 1.000 | yes |
| LINK_USDT | +0.97 | +76 (0.0001) | 0.107 | 0.998 | yes |
| LTC_USDT | +0.94 | +86 (0.0001) | 0.115 | 0.998 | yes |
| ETC_USDT | +0.94 | +29 (0.0001) | 0.062 | 0.999 | yes |
| BCH_USDT | +0.94 | +75 (0.0001) | 0.087 | 0.998 | yes |
| TRX_USDT | +0.86 | +68 (0.0001) | 0.096 | 0.995 | yes |
| EOS_USDT | +0.19 | -9 (0.0011) | 0.031 | 0.999 | no |
| XLM_USDT | +0.37 | -7 (0.6721) | 0.043 | 0.999 | no |
| ATOM_USDT | +0.89 | +103 (0.0001) | 0.132 | 0.996 | yes |
| UNI_USDT | +0.91 | +73 (0.0001) | 0.097 | 0.989 | yes |
| AAVE_USDT | +0.91 | +66 (0.0001) | 0.090 | 0.992 | yes |
| OP_USDT | +0.89 | +116 (0.0001) | 0.143 | 0.988 | yes |
| APT_USDT | +0.90 | +70 (0.0001) | 0.090 | 0.989 | yes |
| SAND_USDT | +0.93 | +73 (0.0001) | 0.097 | 0.992 | yes |
| GALA_USDT | +0.96 | +43 (0.0001) | 0.070 | 0.998 | yes |
| ALGO_USDT | +0.28 | -7 (0.0780) | 0.031 | 0.998 | no |

**Outcome: a common flow is confirmed.** 13 of the 16 tight contracts count; the bar was two thirds.

- **R1, R2 and R3 hold** (16 of 16, 13 of 16, 13 of 16).
- **R4 is not testable.** The spread is one tick for at least 0.988 of the time in all sixteen.

Verdict (the reading rules): where the spread is one tick, the liquidity of most contracts of Bybit in 2023 has the same irreversible flow at
unchanged best prices, with the best price ahead of the band. EOS, XLM and ALGO do not belong to it, nor did NEAR, BTC and ETH in step 11. Over
both steps 21 of 27 contracts of Bybit belong, eight of which made the template. The contracts share the market and the days.

Looked at after the run, a hypothesis only:

- **The size of the tick relative to the price sorts the contracts, and the spread does not.** With prices of mid-2023 taken from memory, good
  to an order of magnitude and not measured: the 21 contracts that belong have a tick of about 0.5 to 3.5 basis points of the price. The four
  with about 5 or more (ALGO, XLM, NEAR, EOS) do not belong, and neither do BTC and ETH with less than 0.1. On Gate XRP and FIL, at about 2,
  are like the common flow (0.90 and 0.79); of the nine others, all below 0.6, only BTC is above 0.7. Inside the group the area falls as the
  tick grows.
- This could be one reason for three things: the exceptions on Bybit, the difference between the venues for the same coin, and the change with
  time on Gate (prices fell, so the same tick grew). None of it is tested. BTC on the two venues and NEAR on Gate do not fit.
- The form of the common flow: with the band on one side the best price jumps to the opposite extreme, the band follows it, and then the
  best price eases back first.

Several contracts of Bybit changed their tick early in 2023 (SOL, DOT, FIL, ATOM, AAVE, OP, APT, ALGO, BTC). The same coin before and after such a
change is a test of the tick that no comparison of coins can give.

## Step 13: does the tick set the form of the flow? (registered 2027-01-01)

**Why.** After step 12 the tick relative to the price seemed to sort the contracts with and without the common flow. Different coins differ in
much else. Bybit made the tick of many contracts 5 to 20 times smaller in February 2023: the same coin on the same venue, a day apart.

**Probe before this registration** (2027-01-01; the tick and the mid price of the first snapshot of a day, no flow): 27 contracts read before and
40 never read, daily from 2023-01-18 to 2023-03-31 and twice a month to August. Ticks changed on two days, 2023-02-04 and 2023-02-25. The
measured ticks correct the prices from memory in step 12: the 21 contracts with the common flow lie, with the ticks they had after
the changes, between 0.3 and 4.9 basis points (bp) of the price, and the four without it at the upper end between 3.3 and 15.7 (XLM 3.3 to 6.5, NEAR 3.7 to 8.5, ALGO 3.9 to 9.1 after
its change, EOS 7.6 to 15.7). The two groups overlap between about 3.3 and 5, so the rule leaves a gap.

**The rule.** A tick of at most 3.5 bp: the common flow is there. At least 7 bp: it is not. Between: nothing is said. The tick of a period is the
median over its days of the tick over the median mid price. Ticks below 0.3 bp (BTC, ETH) are not tested here.

**Contracts that change** (never read in this line, out of the rule before and in after by the probe): THETA, ICP, KAVA, WAVES, NEO, STX, ROSE and
IMX on 2023-02-04; FTM, LRC and MASK on 2023-02-25. These eleven decide. HBAR, MANA, AXS, DYDX and ONE changed too, but lie near a bound; they
are reported only.

**Contracts that do not change:** APE, VET, EGLD, ZIL, 1INCH, COMP, MKR, SNX, DASH, ZEC, XMR, XTZ, CHZ, LDO, ENS, RUNE, IOTA, KSM, GRT, CRV, GMT,
SUSHI, JASMY and CELO.

**Periods** of 16 days: from 2023-01-18 and 2023-02-05 around the first change, from 2023-02-08 and 2023-02-26 around the second, without the
day of the change and the day before. The contracts that do not change are read from 2023-01-18 and from 2023-02-26, across both. In every
period four days fit the edges and the band, twelve are tested; so the states are fitted again after the change and the band is counted in
the new ticks. Reader, states and tests are those of step 11; the template is the one written by step 12 and does not change.

**Like the common flow:** the correlation of the cyclic flow of a period with the template. The form appears in a contract if it is below 0.5
before and above 0.7 after.

**Outcome.**

| outcome | |
|---|---|
| not tested | fewer than 8 of the 11 enter with ticks that obey the rule |
| the tick sets the form | the form appears in at least 8, and S2 holds |
| the tick sets the form in part | it appears in 5 to 7, and S2 holds |
| the tick does not set the form | otherwise |

## Predictions (step 13)

- **S1.** The form appears in at least 8 of the 11 contracts that change.
- **S2.** The likeness rises more in them than in the contracts that do not change (difference of means, permutation of the contracts,
  one-sided, p at most 0.01). This is against a drift of the whole market.
- **S3.** Among the contracts that do not change, the rule gives the right answer in at least 75% of the periods in each class: above 0.7 where
  the tick is at most 3.5 bp, not above 0.7 where it is at least 7 bp (at least 3 periods in each).
- **S4.** After the change the area is positive with p at most 0.01 in at least 8 of the 11.

## Reading rules (step 13)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- "The tick sets the form": the same coin has the common irreversible flow after its tick was made smaller and not before, and coins without a
  change do not show this. The venue chose the contracts and the days, so this is a natural experiment and not a random one. What the venue
  changed on the same days besides the tick (size of orders, fees, limits) is not known here and is named as a limit.
- S1 without S2: the market moved, and the tick is not shown to matter.
- S3 failing with S1 and S2 holding: the change of the tick matters, and its level does not sort different coins.
- "Does not": the sorting seen after step 12 is reported as found by looking and not confirmed.
- Nothing is said on ticks below 0.3 bp, nor on prediction.

## Result of step 13 (2027-01-01, f548a02)

**Outcome: not tested.** 4 of the 11 contracts are valid (ICP, ROSE, FTM, MASK), 8 were needed. S1, S2, S3 and S4 are scored as failed.

**The cause is an error of the reader.** It gave up a day when one order stood above twice the highest price of the first snapshot. Such asks
are common in small coins (KAVA at 929, NEO at 1999.998). They cost 107 days, and 22 of the 80 periods did not enter. The other losses are
24 days that are not complete and 31 with a stream that starts again, mostly one common day each. The same reader was used in steps 11 and
12; it lost days there too and is not known to have changed a day it kept.

What the 58 periods that entered show:

| | before | after |
|---|---|---|
| FTM | 9.7 bp, +0.10 | 2.5 bp, +0.91 |
| MASK | 13.0 bp, -0.27 | 3.0 bp, +0.92 |
| ICP | 17.1 bp, -0.38 | 1.8 bp, +0.47 |
| ROSE | 18.3 bp, -0.46 | 1.3 bp, +0.20 |
| MANA (reported only) | 7.2 bp, +0.02 | 1.7 bp, +0.94 |
| HBAR (reported only) | 5.8 bp, +0.11 | 1.6 bp, +0.84 |
| AXS (reported only) | 4.8 bp, +0.51 | 1.1 bp, +0.94 |
| DYDX (reported only) | 18.2 bp, +0.21 | 4.1 bp, +0.64 |
| ONE (reported only) | 20.2 bp, -0.28 | 5.2 bp, +0.67 |

(the tick, then the likeness to the common flow). Labels among the contracts that do not change: 18 of 18 right at 7 bp or more, 7 of 11 at
3.5 bp or less; the second is below the 75% of S3.

**Found by looking, not predicted.** The likeness rose in all nine contracts of the table, by 0.78 on average, against 0.06 in the twelve
unchanged contracts with both periods. And where the tick is small but the spread is often wider than one tick the common flow is missing:
STX (one tick 0.06 of the time), ROSE (0.63), JASMY (0.74), KAVA (0.88). Over the 21 periods at 3.5 bp or less the rank correlation of the
likeness with that share is 0.80 (several periods share a contract, so no p-value is given). So the flow may need two things: a tick small
against the price and a spread that stays at one tick. GRT (0.86 of the time, likeness 0.82) does not fit a sharp bound.

## Step 13B: the same test with the reader corrected (registered 2027-01-01)

An ask above the range is now kept apart: it counts in the exact comparison with the snapshots and never becomes the best price. A bid above
the range still ends the day. A test holds that such orders change nothing else in a day.

Contracts, days, periods, template, seed, predictions S1 to S4 and the table of outcomes are those of step 13, unchanged. The result goes to
a file of its own, and the first one stays.

**This run is not blind.** The flow of 58 periods has been seen. After the change KAVA (0.52)
and WAVES (0.697) were read whole, so they stay below 0.7; ICP, ROSE and STX were below it with 10 or 11 of 12 days read. S1 (at least 8
of 11) could hold only if two of these three crossed it with a day or two more: it is expected to fail. What is open is whether the form appears in
at least 5 of the 11 with S2, "in part", or not. Of the contracts that decide, THETA, NEO, IMX and LRC have not been seen after the change and KAVA,
WAVES, STX, IMX and LRC not before it. The second condition, a spread of one tick, was found on these data; whatever this run shows on it is not a
test, and it needs days of its own.

## Result of step 13B (2027-01-01, a5b1349)

**Outcome: the tick does not set the form.** All 80 periods entered and all 11 contracts are valid. The form of step 12 appears in 3 of the 11
(FTM, MASK, LRC; LRC at 0.704 against the bound of 0.7, WAVES misses it at 0.697). The 40 periods whose days were all read in the first run
gave the same counts again.

| prediction | result | |
|---|---|---|
| S1 the form appears in at least 8 of 11 | 3 | failed |
| S2 the likeness rises more than in the unchanged contracts, p at most 0.01 | +0.43 more, p 0.0011 | holds |
| S3 the rule is right in at least 75% of each class | 26 of 26 at 7 bp or more, 7 of 13 at 3.5 bp or less | failed |
| S4 positive area with p at most 0.01 after the change in at least 8 of 11 | 7 | failed |

| contract | tick before, bp | like, area before | tick after, bp | like, area after | one-tick spread after |
|---|---|---|---|---|---|
| FTM | 9.74 | +0.10, -16.6 | 2.46 | +0.91, +30.5 | 0.999 |
| MASK | 13.04 | -0.24, -13.3 | 3.01 | +0.92, +60.1 | 0.992 |
| LRC | 12.11 | +0.25, -7.6 | 3.05 | +0.70, +25.4 | 0.976 |
| ICP | 17.05 | -0.38, -33.2 | 1.75 | +0.45, +27.2 | 0.966 |
| WAVES | 21.21 | +0.08, -16.7 | 1.92 | +0.70, +89.2 | 0.960 |
| THETA | 9.56 | -0.07, -19.3 | 0.87 | +0.56, +29.6 | 0.934 |
| KAVA | 9.76 | -0.04, -24.5 | 1.06 | +0.52, +13.7 | 0.876 |
| IMX | 14.74 | -0.47, -60.0 | 0.95 | +0.10, +3.9 | 0.748 |
| NEO | 12.28 | +0.08, -19.5 | 1.12 | -0.30, -11.1 | 0.624 |
| ROSE | 18.33 | -0.46, -65.2 | 1.36 | +0.20, +7.2 | 0.620 |
| STX | 36.30 | -0.31, -17.4 | 1.62 | -0.05, -1.1 | 0.065 |

What may be said: making the tick smaller changes the flow (S2), and a tick of 7 bp or more goes without the common form in every period read. A
small tick alone does not bring it. By the reading rule of step 13, the sorting seen after step 12 is not confirmed as a rule.

**Found by looking, not predicted.**

- *The flow does not go away at a large tick; it turns the other way.* The cyclic flow is irreversible in all 80 periods (p at most 0.0019).
  At 7 bp or more the area is negative with p at most 0.01 in 32 of 40 periods and positive in none: the band moves first. At 3.5 bp or less it is
  positive in 20 of 27 and negative in one (NEO): the best price moves first. Between, 4 are positive and 6 negative.
- *In all 16 contracts whose tick was changed the area rose*, by about 51 on average, against 4 in the 24 that did not change.
- *The spread.* At 3.5 bp or less the area is positive with p at most 0.01 in 16 of 16 periods with the spread at one tick at least 0.95 of the
  time, and in 2 of 9 with it there less than 0.9. The likeness is above 0.7 in 11 of 16 and 1 of 9.

Periods of one contract are not independent, so these counts are not tests. They are the ground for a step on days not read before, with the
sign of the area as the thing predicted.

## Step 14: do the tick and the spread set the direction of the flow? (registered 2027-01-01)

**Why.** Step 13B did not confirm that the tick brings the common form, but it showed, without a prediction, that the sign of the area goes
with the tick. Here the sign is said in advance, contract by contract.

**The rule**, as it was seen in step 13B:

| tick relative to the price | spread | said |
|---|---|---|
| at least 7 bp | any | area negative: the band moves first |
| at most 3.5 bp | one tick at least 0.95 of the time | area positive: the best price moves first |
| all else | | nothing |

The tick and the spread are measured on four days of a contract that are not tested. So the sign is fixed before the flow of a tested day is
counted.

**Contracts.** The forty of step 13 on days not read before; and forty that no step of this plan has read: BAT, ZRX, YFI, ENJ, KNC, COTI,
IOST, LINA, LIT, LPT, MTL, OGN, ONT, QTUM, SFP, WOO, XEM, BAND, BEL, C98, CELR, FLOW, GTC, ICX, KLAY, PEOPLE, REEF, ALICE, ALPHA, AR, ANKR,
AUDIO, BSV, INJ, MINA, MAGIC, TWT, RSR, STORJ and RVN. The new list was written from memory: neither the files nor the ticks and prices of
these contracts were looked at. One without files does not enter and is not replaced.

**Days.** 2023-05-06 to 2023-05-29: four to fit, twenty to test. Reader, states and tests are those of step 13B. A contract enters with at
least three fit days, 70% of the test days whole, and one tick.

**The distance of the band.** In step 13B the band was six ticks wide in every period. At a large tick it therefore also reached further in
price, and the sign might go with that distance. So every day is counted again with a band of 20 ticks: at a tick of 2 bp it reaches 40 bp,
about as far as six ticks of 7 bp.

**Outcome.**

| outcome | |
|---|---|
| not tested | fewer than 10 contracts in one of the two classes |
| the tick and the spread set the direction | T1, T2 and T3 hold |
| the direction goes with the tick and the spread in part | T1 holds, T2 or T3 does not |
| the tick and the spread do not set the direction | T1 does not hold |

## Predictions (step 14)

- **T1.** In each class the area has the sign said in at least 85% of the contracts.
- **T2.** In each class it has that sign with p at most 0.01 in at least 70%.
- **T3.** Among the contracts never read before it has the sign said in at least 80% of each class (at least 5 in each).
- **T4.** Over all contracts with the spread at one tick at least 0.9 of the time the rank correlation of the area with the tick is at most
  -0.5, permutation p at most 0.01.
- **T5.** With the band of 20 ticks the area stays positive with p at most 0.01 in at least 70% of the class with the small tick.

## Reading rules (step 14)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- All contracts are read on the same days, so a move of the whole market is common to them. It cannot by itself give both signs.
- T1 to T3 without T5: the sign may go with the distance of the band in price and not with the tick; then only "the direction differs between
  contracts with a small and a large tick at a band of six ticks" is said.
- The rule orders contracts. Cause is argued only from the same contracts before and after the change of their tick (step 13B), where the sign
  was not predicted.
- Who places the orders is not seen in the data, and no account of queues or market makers is tested here.
- Nothing is said on prediction of the price, nor on other venues: on Gate the signs of step 10 differ.

## Result of step 14 (2027-01-01, 41bf726)

**Outcome: "the tick and the spread set the direction", with the limit that T5 puts on these words.** 79 of 80 contracts entered (the tick
of XEM changed within the days). For 54 of them a sign was said in advance.

| prediction | small tick, one-tick spread | large tick | |
|---|---|---|---|
| T1 sign right, at least 85% | 23 of 23 | 30 of 31 (LINA +0.9, p 0.85) | holds |
| T2 right with p at most 0.01, at least 70% | 22 of 23 | 26 of 31 | holds |
| T3 never read before, sign right, at least 80% | 5 of 5 | 15 of 16 | holds |
| T4 rank correlation of area and tick at most -0.5 | -0.84 over 72 contracts, p 0.00001 | | holds |
| T5 band of 20 ticks still positive, at least 70% | 15 of 23 | | failed |

No contract has the sign against the rule with p at most 0.01. The class of new contracts with a small tick is at its least size, five. The
median area is +65 in the first class and -16.5 in the second.

**What may be said, by the reading rule.** T1 to T3 hold without T5: the direction differs between contracts with a small and a large tick
at a band of six ticks, and this was said in advance for contracts and days not read before. It is not shown that the tick itself is what
matters and not the distance in price at which the band lies.

**Found by looking, not predicted.**

- *The distance matters.* With 20 ticks the 23 contracts with a small tick are positive with p at most 0.01 in 15, negative in 3 (LRC,
  JASMY, RSR), and the median falls from +65 to +13. In all eight that miss the band
  ends 38 bp away or further.
- *At an equal distance the two bands come closer but do not agree.* Where the band ends 40 to 60 bp away the area is positive in 5 of 7
  contracts at 20 ticks and in 2 of 6 at 6 ticks; at 60 to 90 bp in 3 of 12 and 0 of 11. In a fit of the area to the logarithm of the tick
  and the width of the band the width has 0.56 of the effect it would have if only the distance counted. So both may matter.
- *The condition on the spread is not needed here.* Nine contracts have a small tick and a wider spread; 6 are positive with p at most 0.01
  and none negative. In step 13B it was 2 of 9 and one negative.
- The cyclic flow is irreversible in all 79 contracts (p at most 0.0026).

**Next.** The tick and the distance are to be separated by bands that end at the same distance in price in contracts with a small and with a
large tick, on days not read before.

## Step 15: the tick, or the distance of the band? (registered 2027-01-01)

**Why.** In step 14 the direction went with the tick at a band of six ticks. Six ticks reach 9 bp from the best price at a tick of 1.5 bp
and 60 bp at a tick of 10. With 20 ticks the contracts with a small tick lost much of their area. So the sign may belong to the distance and
not to the tick.

**Two comparisons**, each holding one of the two still. Every day is counted with bands of 3, 6, 10, 20, 50 and 100 ticks.

- *At an equal distance, between contracts.* For a distance of 30 and of 60 bp each contract takes the band that ends nearest to it, if it
  ends within a factor of 1.4. At 30 bp that is mostly 20 ticks for a small tick and 3 ticks for a large one. Small is at most 3.5 bp, large
  at least 7, as in step 14, from the days that are not tested. The spread is not a condition any more; it is reported.
- *At an equal tick, within a contract.* The area at a near band less the area at a far one: 6 and 20 ticks for a small tick, 3 and 10 for a
  large one.

**Contracts.** The 80 of step 14 and 40 that no step has read: AGLD, API3, ARPA, BICO, CFX, CHR, CKB, CTSI, CVC, CVX, DAR, DENT, DODO, DUSK,
FLM, FXS, GAL, GLMR, GMX, HIGH, HNT, HOOK, HOT, ILV, JST, LQTY, NKN, OMG, PHB, RLC, RNDR, SC, SCRT, SKL, SLP, SSV, STG, SXP, TRB and ZEN.
The new list was written from memory, without a look at files, ticks or prices; one without files does not enter.

**Days.** 2023-07-03 to 2023-07-26, four to fit and twenty to test, not read before for any of these contracts. All else is as in step 14.

**What was seen before.** On the days of step 14: the small tick at 6 and 20 ticks and the large at 6 and 20. So U3 for the small tick and
the 60 bp of the large one are repeats on new days. The band of 3 ticks at a large tick, on which the 30 bp and U3 for the large tick rest,
was never looked at on Bybit, nor were 10, 50 and 100 ticks.

## Predictions (step 15)

- **U1.** At 30 bp the sign stays as at six ticks: positive with p at most 0.01 in at least 70% of the contracts with a small tick, negative
  with p at most 0.01 in at least 70% of those with a large one.
- **U2.** The tick counts at an equal distance: the mean area is larger with the small tick at 30 and at 60 bp (permutation of the
  contracts, one-sided, p at most 0.01 in both).
- **U3.** The distance counts at an equal tick: the near band has the larger area, in both classes (random signs of the contracts,
  one-sided, p at most 0.01 in both).

**Outcome.**

| outcome | |
|---|---|
| not tested | fewer than 10 contracts in a class of a comparison |
| the tick and the distance both count | U2 and U3 hold |
| the tick counts and the distance is not seen to | U2 holds, U3 in neither class |
| the distance accounts for the direction | U3 holds, U2 at neither distance, and at both distances at most a quarter of the difference at six ticks is left |
| not separated | all else |

U1 is not in the table. It decides the words: only with U1 is it said that the sign itself differs at an equal distance. U2 alone says that
the area differs.

## Reading rules (step 15)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- A band that ends at the same distance holds 20 prices at a small tick and 3 at a large one. An effect of the number of prices cannot be
  told from an effect of the tick here; this is named as a limit.
- Contracts with a small and a large tick differ in more than the tick. Cause is argued only together with the change of the tick in step
  13B.
- The contracts are read on the same days; the permutations treat them as exchangeable, and a move of the whole market is common to them.
- No distance at which the sign turns is claimed from this run. The areas at all widths are reported, and a bound would need a step of its
  own.
- Who places the orders is not seen in the data. Nothing is said on prediction of the price nor on other venues.

## Result of step 15 (2027-01-01, f80a225)

**Outcome: not separated.** All 120 contracts entered with all twenty days: 48 with a small tick, 28 between, 44 with a large one. U2 holds;
U1 and U3 fail, both on the contracts with a large tick.

| prediction | small tick | large tick | |
|---|---|---|---|
| U1 sign at 30 bp, p at most 0.01, at least 70% | positive in 34 of 43 | negative in 11 of 20, positive in 5 | failed |
| U3 near band less far band, p at most 0.01 | +28.1, 38 of 48, p 0.00001 | +6.5, 28 of 44, p 0.027 | failed |

| U2, mean area with a small tick less that with a large one | 30 bp | 60 bp | |
|---|---|---|---|
| at an equal distance | +35.6, p 0.00003 | +31.3, p 0.00001 | holds |
| the same contracts at six ticks | +73.5 | +74.1 | |
| part left at an equal distance | 0.48 | 0.42 | |

**What may be said.** At bands that end equally far from the best price the area is larger in contracts with a small tick, by a little less
than half of the difference at six ticks. So the distance is not all of it. With a small tick the area falls as the band is made wider. With
a large tick that is not shown. That the sign itself differs at 30 bp is not said, as U1 failed: of the 20 contracts with a large tick five
are positive there (COMP, LINA, BAND, FLOW, ENS), four of them with a tick near 7 to 8 bp.

**The rule of step 14 on these days.** It was not a prediction of this step, but it was fixed before. At six ticks the sign said from the
tick and the spread is right in 54 of 59 contracts, with p at most 0.01 in 50; one is against it with p at most 0.01 (ALICE, +4.4). Among
the forty new contracts it is right in 12 of 13. The condition on the spread leaves only 15 contracts with a small tick, as the spread was
wider in July.

**Found by looking, not predicted.**

- *A jump where the band ends about 1% from the best price.* With a small tick the median area falls with the distance, from +79 at 3 to 6
  bp to +4 at 60 to 75 bp, then it rises to +65 at 100 to 120 bp and falls again to +10 beyond 180 bp. It is at 50 ticks for ticks of 2 to 3
  bp and at 100 ticks for ticks of 1 to 1.3 bp, so it goes with the distance in price and not with the number of ticks. A cause is not
  known; many orders placed at a round distance of 1% would be one way to get it. It is a reason not to read the area at a wide band as a
  smooth law.
- The rank correlation of the area with the tick is between -0.66 and -0.78 at each of the six widths, over all 120 contracts.

## Step 16: does the quicker one lead? (registered 2027-01-02)

**Why.** Steps 13 to 15 found a rule and no reason. This step tests a reason that could have been wrong before the data were read.

**The picture.** A hidden pressure z acts on the imbalance at the best price (x) and on the imbalance in the band (y). Each follows it at a
speed of its own and is shaken by noise of its own:

    dz = -g z dt + noise,   dx = kx (a z - x) dt + noise,   dy = ky (b z - y) dt + noise.

For z of variance one the mean area swept in unit time is

    a b g kx ky (kx - ky) / ((kx + ky) (kx + g) (ky + g)),

whatever the two noises are. So the quicker one leads, and with equal speeds nothing turns. The formula was checked against the stationary
covariance of the system. If a long queue is renewed more slowly than a short one, a large tick would make the best price the slower; that
is the possible link to steps 13 to 15.

**The speeds are found without the answer.** They come from the autocorrelations of x and of y and from the symmetric part of their
cross-correlation. None of these changes when a day is read backwards; the area changes its sign. They are taken from the four fit days, the
area from the twenty others. x and y are the classes of the imbalances, -2 to 2, of the best price and of the band of six ticks, on a grid
of 100 ms; only pairs of moments with no change of a best price between them are used, at lags of 0 to 50 s.

**Which estimate decides** was chosen on synthetic systems before any data, 150 of them with random speeds and noises: the fit of the whole
picture to the three correlations gave the right sign in all with exact correlations and in 97% with an error of 1%; one over the integral
of the autocorrelation in 86%, and the speed of an AR(1) at one second in 85%, since both mix the speed of a queue with that of the
pressure. The fit decides. The other two and the turnover (volume added and taken away over volume standing) are reported.

**Contracts** are the 120 of step 15. **Days:** 2023-06-05 to 2023-06-28, not read before for any of them. The flow of these contracts on
other days is known, so the sign of most is no surprise; what has never been looked at is whether the speeds say it.

**Outcome**, over the contracts with an area of p at most 0.01:

| outcome | |
|---|---|
| not tested | fewer than 10 contracts with a positive or with a negative area |
| the quicker one leads | V1, V2 and V3 hold |
| the quicker one leads in part | not all three, but right in at least 70% on the average of the two groups |
| the speeds do not tell who leads | less than that; the picture is given up |

## Predictions (step 16)

- **V1.** The sign of kx - ky is the sign of the area in at least 85% of the contracts with a positive area and in at least 85% of those
  with a negative one.
- **V2.** Between 3.5 and 7 bp, where the rule of the tick says nothing, it is right in at least 75% (at least 10 contracts).
- **V3.** The speeds say more than the tick: the partial rank correlation of log(kx/ky) with the area, given the tick, is at least 0.3,
  permutation p at most 0.01.
- **V4.** kx/ky falls as the tick grows: rank correlation at most -0.5. It does not enter the outcome.

## Reading rules (step 16)

A prediction that fails is reported as failed; nothing is changed after the run to make it hold.

- If another estimate does better than the one that decides, this is a remark for a later step and not a result of this one.
- "Leads" means: changes earlier on average. A hidden pressure is a part of the picture and is not seen.
- V1 without V3: speed and tick go together, and it is not shown which of them counts.
- The picture is linear and has one pressure. That its sign is right does not make it true; the size of the area is the matter of a later
  step.
- One venue and one month. Gate, where the signs differ, is kept for the last test of the picture.

## Result (step 16, run 2027-01-02)

**Outcome: "the quicker one leads in part". V2 holds; V1, V3 and V4 fail.** All 120 contracts entered, 97 have an area of p at most 0.01 (52
positive, 45 negative).

| | needed | found | |
|---|---|---|---|
| V1, positive areas | 85% | 46 of 52 (88%) | |
| V1, negative areas | 85% | 25 of 45 (56%) | fails |
| V2, 3.5 to 7 bp | 75% | 18 of 21 (86%) | holds |
| V3, beyond the tick | 0.3, p 0.01 | 0.06, p 0.24 | fails |
| V4, kx/ky against the tick | -0.5 | -0.35 | fails |

The average of the two groups is 72%, just above the 70% at which the picture would have been given up.

**The text and the code did not say the same.** V1 above was written for the sign of kx - ky. The code scores the sign of a b (kx - ky), as
the formula has it, and the two differ when the fit gives loads of opposite sign (28 contracts, 25 of them with a large tick). By the letter
of the text V1 is 46 of 52 and 31 of 45 (69%), V2 is 16 of 21 (76%), the average 79%. Each prediction and the outcome come out the same in
both readings. The table gives the reading of the code.

**V2 is weak evidence.** 15 of its 21 areas are positive, so a rule that always says "positive" is right in 71%.

### Seen after the run (step 16)

None of this was predicted.

- **With a large tick there is no common pressure to be seen.** The correlation of the two imbalances at the same moment has a median of
  0.30 with a small tick, 0.18 between and -0.01 with a large one, where it is negative in 25 of 45 contracts. The picture needs it: both
  imbalances follow z. Yet the flow of these contracts turns. So the picture fails there for a reason and not for want of precision, and the
  speeds fitted to those contracts mean little.
- The simple estimates did better than the fit: the integral is right in 51 of 52 and 29 of 45, the AR(1) in 50 of 52 and 31 of 45. Their
  ratio of speeds goes with the size of the area beyond the tick (partial rank correlation 0.46 and 0.48); within the small ticks alone the
  rank correlation is 0.63 and 0.56, between 0.50 and 0.54, within the large ones 0.22 and 0.25. The fit won on synthetic systems that
  obeyed the picture; real books do not.
- The turnover says "the best price is the quicker" nearly everywhere and is of no use for the sign.
- Of the speeds tried, none separates the signs as well as the tick does.

**What is left of the picture.** With a small tick the two imbalances move together and the quicker one goes first. With a large tick they
are not correlated at the same moment and still follow each other in a circle. Two quantities can do that if each acts on the other and the
two actions have opposite signs. Whether they do is the matter of a later step.

## Step 17: which link does the tick change? (registered 2027-01-02)

**Two links.** x is the class of the imbalance at the best price, y that of the band of six ticks, both from -2 to 2. While the best prices
stand, the mean change per move is regressed on both:

    E dx = .. x + beta y,    E dy = alpha x + .. y.

beta says how the best price follows the band, alpha how the band follows the best price, in classes per 1,000 moves.

**What was seen before this was written.** beta and alpha were computed from the published counts of steps 13B, 14, 15 and 16. Medians over
the contracts:

| tick | May: beta, alpha | June: beta, alpha | July: beta, alpha |
|---|---|---|---|
| at most 3.5 bp | 18, 62 | 14, 48 | 22, 54 |
| between | 17, 21 | 17, 23 | 17, 15 |
| at least 7 bp | 17, -3 | 16, -6 | 15, 0 |

The rank correlation with the tick is -0.17, 0.05 and -0.18 for beta and -0.60, -0.66 and -0.61 for alpha. In the 16 contracts whose tick
was made smaller in February 2023 alpha rose in 15 and beta in 8; in the 24 contracts that kept theirs, in 14 and 11. Before the cut alpha
was below zero (median -25 in the eleven contracts that crossed both bounds), and not near it. An idea of step 16, that with a large tick
the two links have opposite signs, is not borne out: they do in 12 of 31, 26 of 45 and 20 of 44.

**What is new and what is not.** The area is the difference of the two links, up to the spread of x and y, so that alpha minus beta falls
with the tick is known since step 13 and is no finding. That all of the fall is in alpha and none in beta is.

**Days:** 2023-04-03 to 2023-04-26, not read before for any of the 120 contracts of steps 15 and 16. Four days fix the classes and the
width, twenty are the test.

**By orders.** The change of an imbalance (b - a)/(b + a) is exactly 2 (a0 db - b0 da)/(s0 s1), so it splits into a part by added and a part
by removed volume. Both are regressed on the imbalances before the message, the own side also in its cube. Removed means cancelled or
traded. A message covers about 100 ms and shows the net change of a level; on a synthetic book with one or two orders a message the right
part holds 95% of beta, and with eight about 75%, so the netting blurs the answer and does not turn it.

**By age.** If the best price follows the band and nothing comes back, the two should grow alike while the price stands. That they are not
correlated with a large tick (step 16) is then the work of the changes of price. So the correlation is taken by the time since the last
change of a best price: under 1 s, to 10 s, to 60 s, and over.

## Predictions (step 17)

- **W1.** beta is positive in at least 80% of the contracts of each class of the tick, and its rank correlation with the tick is between
  -0.25 and 0.25.
- **W2.** alpha falls with the tick (rank correlation at most -0.5); with a large tick its median is at most half of that of beta in size;
  and there the two have opposite signs in fewer than two thirds of the contracts.
- **W3.** beta is made by added volume: the added part is the larger one in at least 70% of all contracts and in more than half of each
  class.
- **W4.** With a large tick the correlation of x and y is higher over 60 s after a change of price than within 1 s of it, in at least 70% of
  the contracts with 600 s of each.

| outcome | |
|---|---|
| not tested | fewer than 10 contracts with a small or with a large tick |
| the tick changes one link | W1 and W2 hold |
| the tick changes the link from the best price to the band, and not only as said | alpha falls as said, something else of W1 or W2 fails |
| the picture of one link fails | alpha does not fall as said |

W3 and W4 have verdicts of their own and do not enter the outcome. If the removed part is the larger one in 70% of the contracts and in more
than half of each class, beta is made by removed volume; else by both, or it is not clear.

## Reading rules (step 17)

- "Follows" is a regression and not a cause. In a synthetic book with a common pressure and no links beta and alpha both come out positive.
  So a large alpha with a small tick can be the common pressure of step 16, and W3 does not tell the two apart.
- Classes per move and not per second. A link that is the same per move need not be the same in time.
- A correlation near zero with 120 contracts says that beta does not change much with the tick, not that it is a constant.
- In W4 the prices that stand longer are not the same moments as those just changed. A correlation that grows fits the explanation and does
  not prove it.
- Nothing here says who sends the orders.
- The check on the 16 contracts of February was made before this was written. It supports the picture and is not a prediction.

## Result (step 17, run 2027-01-02)

**Outcome: "the tick changes the link from the best price to the band, and not only as said". W3 holds; W1, W2 and W4 fail.** 119 of 120
contracts entered (there are no files for PHB).

| | needed | found | |
|---|---|---|---|
| W1, beta above zero, small tick | 80% | 59 of 64 (92%) | |
| W1, between | 80% | 17 of 18 (94%) | |
| W1, large tick | 80% | 25 of 37 (68%) | fails |
| W1, beta against the tick | -0.25 to 0.25 | -0.43 | fails |
| W2, alpha against the tick | at most -0.5 | -0.63 | |
| W2, medians with a large tick | alpha at most half of beta in size | alpha -13, beta 6 | fails |
| W2, opposite signs with a large tick | fewer than 2/3 | 11 of 37 | |
| W3, more by added volume, all | 70% | 92 of 119 (77%) | |
| W3, by class | over half | 53 of 64, 14 of 18, 25 of 37 | holds |
| W4, correlation grows with age | 70% | 25 of 37 (68%) | fails |

**The idea of one link is not borne out.** beta looked the same at every tick in May, June and July. It does not in April, where it falls
with the tick too. What had been seen in the old months was written down as a prediction, and new days did not bear out its main part.

### Seen after the run (step 17)

None of this was predicted.

- **alpha is not a clean measure.** With a large tick it goes with the plain correlation of the two imbalances over the contracts (rank
  correlation 0.93 in April, 0.90 to 0.92 in the other months). Where the two stand against each other for long, as in BAT, GTC and ALICE,
  the regression gives the band a large negative alpha with a standard error of 8 to 24, and the area of these contracts is no larger than
  that of others. So the minus of alpha before the cut of February may say no more than that.
- **Without the correction for the own side** the picture is steadier. E dy x / E x^2 with a large tick has the medians -1.2, -0.2, -1.2 and
  0.6 (April to July), and E dx y / E y^2 has 12, 16, 16 and 19, positive in 35 of 37, 28 of 31, 43 of 45 and 40 of 43 contracts. So with a
  large tick the turn comes nearly all from the moves of the best price towards the band. With a small tick both take part: the band goes
  towards the best price and the best price away from the band. The difference of the two is the area by construction; only how it is shared
  is new, and it has been looked at in all four months.
- **The rule of the tick holds in a fourth month.** With an area of p at most 0.01 the sign is as the rule of step 14 says in 22 of 22
  contracts with a large tick and in 29 of 30 with a small one and the spread at one tick at least 0.95 of the time (tick and spread of the
  test days; IOST is against). The areas of April agree in rank with those of May, June and July at 0.82, 0.74 and 0.71; beta only at 0.36,
  0.19 and 0.25.
- With a small tick the correlation grows with the age of the price, from 0.18 under 1 s to 0.31 after 10 s, higher over 60 s than under 1 s
  in 55 of 64 contracts. With a large one it is below zero at every age. So the changes of price are not what keeps it down there.

**Where this leaves the search for a reason.** Three pictures have been tried: a common pressure (step 16), two links of opposite sign
(given up before it was registered) and one link that the tick switches (this step). None passes its own test. The direction of the flow and
its dependence on the tick stand in every month. All three describe the two imbalances by a few coefficients that are fitted to them; the
next one should start from the orders, and get the flow without having seen it.

## What these steps do not decide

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
    python -m mmlab.mftda.vortex sparse --workers 18 --out results/mftda/vortex_sparse.json
    python -m mmlab.mftda.vortex_census --root data/raw/gate_vortex --workers 8 --out results/mftda/vortex_census.json
    python -m mmlab.mftda.vortex_shape --root data/raw/gate_vortex --workers 8 --out results/mftda/vortex_shape.json
    python -m mmlab.mftda.vortex_filter --root data/raw/gate_vortex --workers 8 --out results/mftda/vortex_filter.json
    python -m mmlab.mftda.vortex_depth --root data/raw/gate_vortex --workers 8 --out results/mftda/vortex_depth.json
    python -m mmlab.mftda.vortex_calib5 --root data/raw/gate_vortex --workers 8 --counts-out results/mftda/vortex_counts.json --out results/mftda/vortex_calib5.json
    python -m mmlab.mftda.vortex_shock calibrate --workers 8 --out results/mftda/vortex_shock_calib.json
    python -m mmlab.mftda.vortex_shock run --root data/raw/gate_vortex --workers 8 --out results/mftda/vortex_shock_rerun.json
    python -m mmlab.mftda.vortex_price --root data/raw/gate_vortex --workers 8 --out results/mftda/vortex_price.json
    python -m mmlab.mftda.vortex_fixed --root data/raw/gate_vortex --workers 8 --out results/mftda/vortex_fixed.json
    python -m mmlab.mftda.vortex_wide --root data/raw/gate_vortex --workers 8 --parts data/raw/gate_vortex_parts9 --out results/mftda/vortex_wide.json
    python -m mmlab.mftda.vortex_turn --root data/raw/gate_vortex --workers 8 --parts data/raw/gate_vortex_parts10 --out results/mftda/vortex_turn.json
    python -m mmlab.mftda.vortex_venue --root data/raw/gate_vortex --workers 8 --parts data/raw/gate_vortex_parts11 --out results/mftda/vortex_venue.json
    python -m mmlab.mftda.vortex_common --root data/raw/gate_vortex --workers 8 --parts data/raw/gate_vortex_parts12 --out results/mftda/vortex_common.json
    python -m mmlab.mftda.vortex_tick --root data/raw/gate_vortex --workers 8 --parts data/raw/gate_vortex_parts13 --out results/mftda/vortex_tick.json
    python -m mmlab.mftda.vortex_tick --root data/raw/gate_vortex --workers 8 --parts data/raw/gate_vortex_parts13b --out results/mftda/vortex_tick_rerun.json
    python -m mmlab.mftda.vortex_sign --root data/raw/gate_vortex --workers 8 --parts data/raw/gate_vortex_parts14 --out results/mftda/vortex_sign.json
    python -m mmlab.mftda.vortex_reach --root data/raw/gate_vortex --workers 8 --parts data/raw/gate_vortex_parts15 --out results/mftda/vortex_reach.json
    python -m mmlab.mftda.vortex_speed --root data/raw/gate_vortex --workers 8 --parts data/raw/gate_vortex_parts16 --out results/mftda/vortex_speed.json
    python -m mmlab.mftda.vortex_link --root data/raw/gate_vortex --workers 8 --parts data/raw/gate_vortex_parts17 --out results/mftda/vortex_link.json
