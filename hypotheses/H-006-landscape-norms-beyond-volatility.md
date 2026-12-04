# H-006: Persistence landscape norms of the BTC-ETH-LTC-XRP cloud add to realized volatility in forecasting a 20% fall of their index within 30 days

- **Status:** rejected
- **Registered:** 2026-12-04 (before any landscape norm or forecast of this hypothesis was computed; see
  Periods for what these data were used for before)
- **Decided:** 2026-12-04 (see Results)

## Economic rationale

Landscape norms are proposed as early warnings of crashes (Gidea and Katz 2018; Gidea et al. 2018), and
they move with volatility (Rudkin, Qiu and Dlotko, arXiv:2110.00098; Akingbade, arXiv:2602.00383). A
warning is useful only if it adds to what volatility already says. This hypothesis asks exactly that, out
of sample, with a forecast of a large fall of the market of the four assets.

## Mathematical formulation

Daily decisions t (00:00 UTC) on the equal-weight index I of BTCUSDT, ETHUSDT, LTCUSDT and XRPUSDT
(H-005). y_t = 1 if the lowest index close of the 30 days after t is at most 0.8 times the close at t.
Model V: ridge logistic regression (penalty 0.1 on standardized columns) on log σ10 and log σ50, the
standard deviations of the index's daily log returns over the last 10 and 50 days. Model V+N: the same
plus log N1_t and log N2_t, the L1 and L2 norms of the landscape of the 50-day cloud (H-005).
Walk-forward by calendar year 2021–2026: each test year is fitted on the decisions whose 30-day label
ends by its first day. ℓ(p, y) = −y ln p − (1 − y) ln(1 − p). G = mean over the test decisions of
ℓ(p_V, y) − ℓ(p_VN, y).

- H-006: G > 0.
- H0: G ≤ 0.

## Data

As H-005: hourly klines 2020-01 to 2026-11, daily closes of the days on which all four contracts are
complete; a decision needs all 30 days of its label.

## Features

V: log σ10, log σ50. N: log N1, log N2 of the 50-day cloud.

## Target variable

y_t as above.

## Forecast horizon

30 days.

## Baseline

Model V. Reported, not deciding: the norms alone, AUC of each model, G by year.

## Metric

G, in nats per decision.

## Success criterion (fixed before the experiment)

One-sided p = (1 + #{b : Ḡ*_b ≤ 0}) / (B + 1), from B = 10,000 resamples of whole calendar quarters of
the test decisions, seed 20261215. H-006 is accepted if p ≤ 2.5%; H-005 and H-006 share a family level of
5%. The test runs once (`python -m mmlab.mftda.landscapes`); its result is final.

## Lab check of the decision rule (D-002)

D-002 governs hypotheses about the edge of quoting; this rule was not calibrated. Stated before the test:
one index gives about 24 quarters, and with so few blocks a percentile bootstrap accepts somewhat more
often than its nominal level; quarters rather than months are resampled because a 30-day label reaches
into the next month.

## Periods

- Decisions: from the first day with 50 days of returns (about 2020-02) to the last with a full label
  (about 2026-10-31); test years 2021–2026.
- No development or holdout split: the specification is fixed in this file before any of it is
  computed.
- Disclosure: as H-005.

## Variants tested (all, including failed ones)

| # | Date | Variant | Result | Commit |
|---|---|---|---|---|
| 1 | 2026-12-04 | as registered | rejected, p = 0.39 | 6634c40 |

## Results

Run once (`results/landscapes/gk_crypto.json`, commit 6634c40): 2,064 decisions in 2021–2026, 367 with
a fall of 20% within 30 days (17.8%).

| model | log loss | AUC |
|---|---|---|
| V: realized volatility | 0.5265 | 0.346 |
| V + N: volatility and landscape norms | 0.5179 | 0.370 |
| N: norms alone (reported only) | 0.5082 | 0.373 |

G = +0.0086 nats; one-sided p = 0.39 > 2.5%. **H-006 is rejected.** G by year: 2021 +0.113, 2022 −0.072,
2023–2026 between −0.005 and +0.002; the whole gain is one year.

Every model ranks the falls worse than chance. Post hoc, not a test: the rank correlation of 50-day
volatility with a fall ahead changes sign from year to year (−0.33 in 2026, +0.33 in 2023), so a model
fitted on earlier years points the wrong way; within a year the AUC of model V runs from 0.26 to 0.55.
