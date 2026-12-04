# The shape lab: is there a task on which topology beats strong statistics?

Registered 2026-12-04, before any run. After the MF-TDA study and the test of Gidea and Katz, both
negative, this lab asks where topology should win, on synthetic data whose answer is known.

## Why these tasks

Every earlier test asked about volatility, tails, memory or direction of returns. There, loops in a
cloud of returns only restate scale, and statistics of the same window measure it better. Topology has a
reason to win only where data have a shape: a cycle whose form a spectrum smears over harmonics, phase
relations that a spectrum cannot see, or the geometry of a deterministic attractor.

## Design (`python -m mmlab.mftda.shapes`)

Three binary tasks; every window is standardised, so variance tells nothing.

| task | class 1 | class 0 | what a spectrum sees |
|---|---|---|---|
| periodic | a 3-harmonic cycle of random shape, period 8–32 steps drifting by up to 30%, plus noise | Gaussian noise | the difference |
| shape | a sawtooth, a pulse train or a square wave (drifting period), plus noise | an IAAFT surrogate of such a window: the same spectrum and values, the shape lost | nothing |
| chaos | the logistic map (r = 4), the Henon map or the Lorenz flow, plus observation noise | an IAAFT surrogate of such a window | nothing |

Each at window lengths 128 and 256 and noise of 0.5, 1 and 2 times the signal's standard deviation: 18
cells. 500 windows per class to fit and 500 more, from other seeds, to test (seed 20261216).

Features:

- **Strong statistics (21):** the 11 statistics of target 1 without the standard deviation; 4 of the
  periodogram (largest share, its frequency, spectral entropy, flatness); time-reversal asymmetry at lags
  1, 2, 4 and 8; skewness and kurtosis of the increments; the log error of a 5-nearest-neighbour
  forecast in a 3-dimensional embedding, the standard test for determinism.
- **Topology (16):** for delays 1, 2, 4 and 8 of a 3-dimensional delay embedding, the total H0
  persistence (minimum spanning tree) and the total, longest and entropy of the H1 Rips bars.
- **Reported:** the 16 framework features of the 2025 description.

Models: ridge logistic regression; each model's penalty is chosen from 0.001, 0.01, 0.1, 1 and 10 by
5-fold cross-validation on its training windows only.

## Rule (fixed before the run)

In a cell, topology helps if statistics plus topology lower the test log loss of the statistics alone by
at least 0.02 nats, with the lower end of the 1 − 0.05/18 interval (2,000 resamples of test windows
within classes) above 0. The niche is the set of such cells. Reported, not deciding: AUC of every model,
topology alone against the statistics, the framework added to the statistics.

## What follows

- A niche: look for the same shape in real data (candidates: the 8-hour funding cycle of perpetuals,
  the perpetual-spot basis, spreads of related pairs), check first that the shape is there at all, then
  register a hypothesis and test it on data not used to choose it.
- No niche: topology adds nothing to strong statistics even where data have a shape, and the question
  of where it is "super" is closed for this feature set.

## Findings (2026-12-04)

From `results/mftda/shapes.json` [синтетика], run once (commit b9244e1; the rule was pushed in 3f045eb
before it). Log-loss gain of statistics + topology over the statistics, 99.72% interval, and AUC of the
statistics → both:

| cell | noise 0.5 | noise 1 | noise 2 |
|---|---|---|---|
| periodic 128 | +0.0004 [−0.0006, +0.0014]; 1.000 → 1.000 | −0.0021 [−0.0096, +0.0038]; 1.000 → 1.000 | +0.0018 [−0.0133, +0.0144]; 0.939 → 0.939 |
| periodic 256 | +0.0014 [+0.0005, +0.0028]; 1.000 → 1.000 | −0.0027 [−0.0121, +0.0025]; 1.000 → 1.000 | −0.0095 [−0.0234, +0.0085]; 0.986 → 0.985 |
| shape 128 | **+0.1825 [+0.1370, +0.2291]**; 0.924 → 0.983 | +0.0195 [−0.0073, +0.0430]; 0.755 → 0.777 | −0.0071 [−0.0160, +0.0019]; 0.603 → 0.584 |
| shape 256 | **+0.1270 [+0.0833, +0.1726]**; 0.969 → 0.994 | **+0.0297 [+0.0040, +0.0559]**; 0.788 → 0.816 | +0.0015 [−0.0030, +0.0063]; 0.618 → 0.619 |
| chaos 128 | **+0.1401 [+0.0925, +0.1902]**; 0.922 → 0.972 | +0.0133 [−0.0020, +0.0297]; 0.770 → 0.776 | −0.0081 [−0.0185, +0.0022]; 0.617 → 0.619 |
| chaos 256 | **+0.1017 [+0.0596, +0.1442]**; 0.982 → 0.997 | +0.0092 [−0.0116, +0.0307]; 0.859 → 0.864 | +0.0020 [−0.0021, +0.0057]; 0.650 → 0.654 |

The niche is five cells: topology adds to strong statistics in telling a nonlinear shape or a chaotic
attractor from a surrogate with the same spectrum and values, when the noise is at most half the signal
(and for shapes in windows of 256 at equal noise). It adds nothing to the detection of a cycle in noise,
where the periodogram already sees everything, and nothing once the noise matches the signal. Alone,
topology is weaker than the statistics in every cell: its value is that it sees something else.

Reported, not deciding, and so exploratory: the 16 features of the 2025 framework added to the
statistics gain at least 0.02 nats with the interval above 0 in nine cells, every shape and chaos cell
at noise 0.5 and 1 and chaos 256 at noise 2 (+0.0226 [+0.0087, +0.0359]); in the five cells of the niche
by +0.13 to +0.16. Where MF-DFA meets a surrogate that keeps the spectrum and the values, h(q) away from
q = 2 measures exactly what the surrogate removes. This needs its own test on new seeds before it counts.

Why returns gave nothing: their structure is far weaker than their noise, and the nonlinearity they have
(volatility clustering) is caught by autocorrelations of |returns|.

## Confirmation, registered before its run (2026-12-04)

The framework's nine cells were found by a reported, not a deciding, comparison; the topology niche was
decided once. Both are tested again on new seeds (20261217, every window and every fold new), and on
systems the lab never saw (`python -m mmlab.mftda.shapes --confirm`).

- **Replication:** the nine cells (shape and chaos at lengths 128 and 256 and noise 0.5 and 1; chaos
  256 at noise 2), 500 windows per class to fit and 500 to test, the same features, models and penalty
  choice.
- **Generalisation:** a task "novel": the van der Pol relaxation oscillator (μ from 1 to 5), the Rössler
  attractor and the Mackey–Glass delay equation (τ = 17), each sampled at 8–32 points per cycle, plus
  noise, against IAAFT surrogates; lengths 128 and 256, noise 0.5 and 1 (four cells).
- **Rule:** in a cell, the framework (topology) helps if statistics plus the framework (topology) lower
  the test log loss of the statistics by at least 0.02 nats with the lower end of the 1 − 0.05/22
  interval above 0 (22 tests: 9 + 5 replications, 4 + 4 on the new systems).
- **Claims:** the framework's niche is replicated if it helps in at least 7 of the 8 cells at noise
  ≤ 1; the topology niche if it helps in at least 4 of its 5 cells; either generalises if it helps in
  at least 3 of the 4 new cells.

## Confirmation: findings (2026-12-04)

From `results/mftda/shapes_confirm.json` [синтетика], run once (commit af8329a; registered in 731de87
before it). Gain over the statistics alone, 1 − 0.05/22 interval:

| cell | + topology | + framework |
|---|---|---|
| shape 128, noise 0.5 | **+0.1331 [+0.0799, +0.1823]** | **+0.1332 [+0.0911, +0.1806]** |
| shape 128, noise 1 | +0.0099 [−0.0084, +0.0317] | **+0.0739 [+0.0375, +0.1063]** |
| shape 256, noise 0.5 | **+0.0993 [+0.0634, +0.1394]** | **+0.0923 [+0.0565, +0.1318]** |
| shape 256, noise 1 | **+0.0474 [+0.0145, +0.0794]** | **+0.0836 [+0.0498, +0.1148]** |
| chaos 128, noise 0.5 | **+0.1273 [+0.0811, +0.1663]** | **+0.1703 [+0.1235, +0.2133]** |
| chaos 128, noise 1 | +0.0031 [−0.0155, +0.0216] | **+0.0477 [+0.0264, +0.0723]** |
| chaos 256, noise 0.5 | **+0.0964 [+0.0599, +0.1369]** | **+0.1149 [+0.0769, +0.1646]** |
| chaos 256, noise 1 | −0.0019 [−0.0197, +0.0138] | **+0.0708 [+0.0311, +0.1113]** |
| chaos 256, noise 2 | −0.0037 [−0.0139, +0.0076] | −0.0014 [−0.0117, +0.0093] |
| novel 128, noise 0.5 | **+0.0330 [+0.0011, +0.0672]** | +0.0047 [−0.0073, +0.0163] |
| novel 128, noise 1 | +0.0022 [−0.0142, +0.0190] | +0.0099 [−0.0022, +0.0220] |
| novel 256, noise 0.5 | **+0.0474 [+0.0081, +0.0817]** | −0.0055 [−0.0164, +0.0062] |
| novel 256, noise 1 | −0.0036 [−0.0196, +0.0116] | +0.0004 [−0.0104, +0.0113] |

Claims, as registered:

- **The framework's niche is replicated**: it helps in 8 of the 8 cells at noise ≤ 1 (needed 7).
- **The topology niche is replicated**: 5 of 5 (needed 4).
- **Neither generalises**: on the van der Pol, Rössler and Mackey–Glass systems the framework helps in
  0 of 4 cells and topology in 2 of 4 (needed 3); topology's two are the cells at noise 0.5.

Reading, not a test: the systems where the framework helps have sharp features, the jumps of a
sawtooth or a square wave, narrow pulses, the folds of the logistic and Henon maps; the new systems are
smooth flows. MF-DFA measures local singularities, and an IAAFT surrogate smooths them away; that would
explain both halves. It is a hypothesis for a separate registered test, not a finding.

## Mechanism test, registered before its run (2026-12-04)

The confirmation suggested that the framework sees sharp features (jumps, narrow pulses, folds) that a
linear surrogate smooths away, and not smooth nonlinear dynamics. Here the same signals are tested with
their sharp features intact and smoothed away (`python -m mmlab.mftda.shapes --mechanism`, seed
20261218):

- **sharp:** a sawtooth, a pulse train or a square wave (as in the lab), or the van der Pol oscillator
  deep in relaxation (μ from 5 to 10), whose jumps are near discontinuities; one of the four at random.
- **smoothed:** the same draws convolved with a Gaussian of 1.5 samples, which removes features narrower
  than about two samples and keeps the cycles (8–32 samples long), their asymmetry and their pulses.
- Each plus noise of 0.5 or 1, against IAAFT surrogates, at lengths 128 and 256: eight cells, 500
  windows per class to fit and 500 to test; features, models and penalty choice as in the lab.
- **In a cell**, the framework (topology) helps if it adds at least 0.02 nats to the statistics with the
  lower end of the 1 − 0.05/20 interval above 0. **Contrast**, for each length and noise: the
  framework's (topology's) gain in the sharp cell minus its gain in the smoothed cell, from independent
  resamples of the two test sets, same level.
- **The mechanism is supported** for the framework (topology) if it helps in at least 3 of the 4 sharp
  cells, in at most 1 of the 4 smoothed cells, and the contrast is above 0 in at least 3 of the 4 pairs.
- **Validity:** the smoothed cells must still hold structure the statistics find, AUC ≥ 0.6 in at least
  3 of 4; otherwise the test cannot tell "no singularities" from "no structure", and is inconclusive.

## Mechanism test: findings (2026-12-04)

From `results/mftda/shapes_mechanism.json` [синтетика], run once (commit 17c6224; registered in 6099258).
Gain over the statistics alone, 1 − 0.05/20 interval:

| length, noise | framework, sharp | framework, smoothed | sharp − smoothed | topology, sharp | topology, smoothed |
|---|---|---|---|---|---|
| 128, 0.5 | +0.1130 [+0.0747, +0.1521] | +0.0323 [+0.0057, +0.0603] | **+0.081 [+0.033, +0.134]** | +0.1006 | +0.0781 |
| 128, 1 | +0.0885 [+0.0546, +0.1232] | +0.0347 [+0.0131, +0.0570] | **+0.054 [+0.011, +0.094]** | +0.0057 | +0.0055 |
| 256, 0.5 | +0.1119 [+0.0724, +0.1486] | +0.0359 [+0.0139, +0.0592] | **+0.076 [+0.033, +0.120]** | +0.1100 | +0.0623 |
| 256, 1 | +0.0583 [+0.0295, +0.0811] | +0.0267 [+0.0086, +0.0460] | +0.032 [−0.000, +0.064] | +0.0231 | +0.0060 |

The smoothed cells are informative: the statistics reach AUC 0.725–0.977 in all four.

Claims, as registered:

- **Framework: not supported.** It helps in 4 of 4 sharp cells and its contrast is above 0 in 3 of 4
  pairs, but it also helps in 4 of 4 smoothed cells, where the rule allowed at most 1.
- **Topology: not supported.** It helps in 2 of 4 cells of each kind (the noise-0.5 cells), and no
  contrast is above 0: its gain does not depend on sharp features.

What the numbers say: smoothing the singularities away cuts the framework's gain by 54–71% (from
+0.06–0.11 to +0.03–0.04 nats), so sharp features carry most of it but not all; the strict mechanism,
"only singularities", is rejected. The framework's niche stays as confirmed: non-sinusoidal cycles and
chaotic maps against linear surrogates at noise up to the signal, strongest where the signal has sharp
features.
