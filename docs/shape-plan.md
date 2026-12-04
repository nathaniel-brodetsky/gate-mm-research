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
