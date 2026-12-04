# H-004: Adding the multifractal-topological features to boosted trees on window statistics lowers the log loss of forecasting a 20% fall of a Binance USD-M perpetual within 7 days

- **Status:** rejected
- **Registered:** 2026-12-04 (after target 8 of `docs/mftda-plan.md` on 2020–2025, commit 6985045;
  before any kline of 2026 was downloaded)
- **Decided:** 2026-12-04, on 2026-01 to 2026-11 (see Results)

## Economic rationale

Every linear test of the framework found nothing (`docs/mftda-plan.md`, targets 1–7). Target 8 fitted
gradient-boosted trees, as the 2025 framework did. In one of its ten cells (4h windows, a fall of at
least 20% within 7 days) the statistics plus the framework beat the statistics alone by +0.0055 nats of
log loss, 99.5% month-block interval +0.0001 to +0.0123, just past the registered bar of 0.005. The
cell was picked among ten, so that result is not evidence; the hypothesis is tested only on data not
used to pick it.

What acceptance would and would not show, fixed now:
- in this cell boosted trees on the statistics alone are weak (AUC 0.561; early stopping kept 1 and 5
  trees in 2021 and 2022), and ridge logistic regression on the statistics alone beats both boosted
  models (log loss 0.3011 against 0.3148 with the framework). Acceptance would say that the features
  help boosted trees here, not that they give the best forecast of such falls;
- in the cell of 1d windows and a 5% fall within 1 day the framework made boosted trees
  worse (−0.0041, interval −0.0073 to −0.0013).

## Mathematical formulation

Decision i: contract s, time t_i (a 4h bar ending at 00:00 UTC). y_i = 1 if the lowest hourly low in
(t_i, t_i + 7 d] is at most 0.8 times the close at t_i. p_S,i and p_SF,i are the probabilities of the
boosted model on the statistics and on the statistics plus the framework;
ℓ(p, y) = −y ln p − (1 − y) ln(1 − p).

G = mean over the test decisions of ℓ(p_S,i, y_i) − ℓ(p_SF,i, y_i).

- H-004: G > 0.
- H0: G ≤ 0.

## Data

Universe B-001 (`configs/universe_B001.json`): hourly klines of Binance USD-M perpetuals from the
public archive (data.binance.vision), each monthly file checked against its SHA-256 checksum. The
months 2026-01 to 2026-11 are downloaded with `--open-holdout H-004` only after this file is committed
and pushed. A contract with no 2026 data (EOS, delisted in 2025) gives no test decision.

## Features

As in `mmlab.mftda.binance_explore`: the trailing 256 log returns of 4h bars; only windows of 257
complete bars, and none with more than 10% zero returns. S: the 13 statistics (11 of target 1, EWMA
volatility with λ = 0.94, the gap of the last log close to the window's mean). F: the 16 framework
features (H1 total, longest bar and entropy of the Rips filtration of the delay embedding; h(q) for
q = −5…5; Δα; α0).

## Target variable

y_i as above, only for decisions with every hour of the 7 days present and t_i + 7 d ≤ 2026-12-01.

## Forecast horizon

7 days from the decision.

## Baseline

XGBoost 3.4.1 on S alone, fitted and tuned exactly as the model on S + F (`binance_boost.fit`: the
last 20% of the training decisions validate, depth from {2, 3, 4} and rounds by early stopping with
patience 50 at learning rate 0.03, then refitted on the whole training set; minimum child weight 20,
leaf L2 1, no sampling). Training: every decision of 2020–2025 with t_i + 7 d ≤ 2026-01-01. Reported
beside, not deciding: ridge logistic regression on S at ridge 0.1, the best ridge of this cell in
2021–2025.

## Metric

G, in nats per decision.

## Success criterion (fixed before the experiment)

One-sided p = (1 + #{b : Ḡ*_b ≤ 0}) / (B + 1), from B = 10,000 resamples of the calendar months of
the test (all contracts of a month together), seed 20261214. H-004 is accepted if p ≤ α, with α fixed
by the lab below on development data before the download and committed in
`results/mftda/h004_lab.json`. Nothing else decides: AUC, the linear comparison and the gain by month
are reported only. The test runs once (`python -m mmlab.mftda.h004 test`); its result is final.

## Lab check of the decision rule (D-002)

D-002 governs hypotheses about the edge of quoting; this one borrows its way of fixing the level.

- Generator: calendar months. `python -m mmlab.mftda.h004 lab` rebuilds the per-decision differences
  ℓ_S − ℓ_SF of this cell over the 60 months of 2021–2025 (target 8's walk-forward) and draws 4,000
  synthetic periods of 11 whole months with replacement.
- Level α: the largest of 0.5%, 1%, 1.5%, 2%, 2.5% and 5% at which the rule accepts in at most 5% of
  periods with the differences centred on 0. With only 11 months the percentile bootstrap accepts too
  often at its nominal level, which is why the level is calibrated.
- Size, and power at the development effect and at half of it: in `results/mftda/h004_lab.json`,
  committed before the download, and copied into Results.
- Main limitation, stated before the test: with 11 months against 60, power is expected well below 50%.
  A rejection will not show that the features are useless to boosted trees, only that 2026 does not
  confirm it.

## Periods

- Development: 2020-01 – 2025-12 (training; target 8 picked the cell on the test years 2021–2025).
- Validation: none.
- Untouched holdout (opened once): 2026-01 – 2026-11, decisions whose 7-day label ends by 2026-12-01.

## Variants tested (all, including failed ones)

| # | Date | Variant | Result | Commit |
|---|---|---|---|---|
| 1 | 2026-12-03 | Targets 2 and 7: ridge logistic regression, S against S + F, 10 cells, 2021–2025 | no gain in any cell | 5b88622, 7f41722 |
| 2 | 2026-12-03 | Probes: E(D) / Δα, entropy weighting | nothing | 7bbf00c, 7a29e3f |
| 3 | 2026-12-04 | h(2) structure rule for direction, 8 cells | no candidate | 99bbf91 |
| 4 | 2026-12-04 | Target 8: XGBoost, S against S + F, the same 10 cells, 2021–2025 | 1 candidate: this cell, +0.0055 (+0.0001, +0.0123) | 6985045 |

## Results

**Lab** (`results/mftda/h004_lab.json`, commit b7f85bb, pushed before the download): the development
gain is reproduced, +0.0055 nats over 19,341 decisions in 60 months. α = 5%, the largest level of the
grid: size 3.1% with the differences centred on 0; power 35.8% at the development effect and 10.7% at
half of it.

**Test** (`results/mftda/h004_test.json`, commit 4e3af05), run once: 3,280 decisions of 10 contracts in
11 months, 147 falls of at least 20% within 7 days (4.5% of decisions, against 10.0% in 2021–2025).

| | log loss | AUC |
|---|---|---|
| boosted trees, statistics (S) | 0.1815 | 0.608 |
| boosted trees, S + framework | 0.1842 | 0.556 |
| ridge, S (reported only) | 0.1910 | 0.388 |

G = −0.0027 nats; one-sided p = 0.72 > α. **H-004 is rejected.** The gain is positive in 5 of 11
months (May to September) and negative in the other 6, worst in February (−0.042). Both boosted models
chose depth 2 (218 and 252 rounds).

The framework's one development candidate does not hold in 2026: the point estimate has the wrong
sign. With a power of 36% a rejection alone would not rule an effect out, but nothing in 2026 points to
one. Reported only: in 2026 the ridge model on the statistics ranked falls worse than chance (AUC 0.388),
so the cell's best development model was the worst one here.
