# H-005: Before crash onsets of a BTC-ETH-LTC-XRP index, the 250-day trend of the low-frequency spectral density of persistence landscape L1 norms is higher than on other days

- **Status:** rejected
- **Registered:** 2026-12-04 (before any landscape norm, index crash date or indicator of this
  hypothesis was computed; see Periods for what these data were used for before)
- **Decided:** 2026-12-04 (see Results)

## Economic rationale

Gidea and Katz (Physica A 491, 820–834, 2018; arXiv:1703.04385) built point clouds of 50 daily log
returns of four US indices, took the L1 and L2 norms of the H1 persistence landscape of each, and
reported that the low-frequency spectral density of the norms, in a 500-day rolling window, rose over
the 250 trading days before the crashes of 2000 and 2008 (Kendall tau 0.89 and 1.00). Gidea et al.
(arXiv:1809.00695) report early warnings in Bitcoin, Ethereum, Litecoin and Ripple before the crash of
2018. Neither reports how often such a trend appears on ordinary days. A 500-day rolling indicator is
smooth, so a 250-day Kendall tau near ±1 may be common, and Mann–Kendall tests on such series inflate
false alarms (Gamot, Thibeau-Sutre and Van Dooren, arXiv:2604.15230). If the signature warns of
crashes, it must be higher before crash onsets than on other days.

## Mathematical formulation

Daily log returns r_t in R^4 of the Binance USD-M perpetuals BTCUSDT, ETHUSDT, LTCUSDT and XRPUSDT
(closes at 00:00 UTC). Cloud C_t = {r_(t−49), …, r_t}. λ_t: the persistence landscape (all layers) of the
H1 diagram of the Vietoris–Rips filtration of C_t, Euclidean distance on raw returns. N_t = ||λ_t||_1,
computed exactly as the sum over bars of length l of l²/4. S_t: the mean periodogram of N over the 500
days ending at t, over the lowest eighth of the positive frequencies (after Guttal et al. 2016, whom
Gidea and Katz follow). τ_t: Kendall tau of (S_(t−249), …, S_t) against time.

Index: the equal-weight index of the four, rebalanced daily. Crash onset c: a day whose index close is at
least 25% below the highest close of the 30 days before it, and at least 90 days after the previous
onset. Score of an onset: τ on the day before it. R: the mean, over scored onsets, of the share of all
scored days whose τ is lower.

- H-005: R is higher than when the onset dates are unrelated to τ.
- H0: every circular shift of the onset dates among the scored days is as likely as the observed one.

## Data

Hourly klines of the four contracts from data.binance.vision, each monthly file checked against its
SHA-256 checksum, 2020-01 to 2026-11 (`data/processed/B001_1h_h004`, built for H-004). A day enters only
if every contract has all 24 hours of it and of the day before.

## Features

N_t, S_t and τ_t as above. Reported, not deciding: the L2 norm (sum of l³/12, square root); the variance
and lag-1 autocorrelation of the norms in the same 500-day window; the same three indicators of the
index's 30-day realized volatility, which stands in for the VIX of Gidea and Katz; clouds of 100 days.

## Target variable

The crash onsets defined above.

## Forecast horizon

The 250 days before an onset, as in Gidea and Katz.

## Baseline

The distribution of R over all circular shifts of the onset dates among the scored days. Reported: the
same test with τ of the volatility indicator, and the share of scored days with τ ≥ 0.89, the smaller
value Gidea and Katz report.

## Metric

R and its p.

## Success criterion (fixed before the experiment)

p = the share of the L circular shifts of the onsets among the L scored days (the observed one
included) whose R is at least the observed R. H-005 is accepted if p ≤ 2.5%; H-005 and H-006 share a
family level of 5%. If no onset can be scored, H-005 is not tested and is not accepted. The test runs
once (`python -m mmlab.mftda.landscapes`); its result is final.

## Lab check of the decision rule (D-002)

D-002 governs hypotheses about the edge of quoting. Here the null is a permutation null: under H0 the
observed shift is one of L equally likely, so P(p ≤ α) ≤ α exactly, whatever the autocorrelation of τ.
Main limitation, stated before the test: with the scoring needing 799 days of history, onsets can be
scored only from about 2022-03, and only a few are expected; power is low, and a rejection would say the
signature is not unusual before these onsets, not that it can never warn.

## Periods

- Scored days: from the first day with 799 days of history (about 2022-03) to 2026-11-30.
- No development or holdout split: every choice comes from Gidea and Katz or is fixed in this file
  before any statistic of it is computed.
- Disclosure: these klines were used before, by the MF-TDA study (single-contract windows, 2020–2025)
  and by H-004 (single-contract falls, 2026). No multi-asset cloud, landscape norm, index crash date or
  indicator of this hypothesis has been computed on them.

## Variants tested (all, including failed ones)

| # | Date | Variant | Result | Commit |
|---|---|---|---|---|
| 1 | 2026-12-04 | as registered | rejected, p = 0.92 | 6634c40 |

## Results

Run once (`results/landscapes/gk_crypto.json` and `gk_crypto_series.csv`, commit 6634c40; registration
7fa15a2 pushed before it). 2,509 days from 2020-01-12; τ is scored on 1,712 days, from 2022-03.

| onset | 2022-05-10 | 2022-11-10 | 2025-03-11 | 2025-11-05 | 2026-02-03 | 2026-06-06 | 2026-11-15 |
|---|---|---|---|---|---|---|---|
| τ the day before | −0.81 | −0.71 | +0.85 | −0.71 | −0.58 | −0.49 | −0.54 |

Six earlier onsets (2020-03-01 to 2022-01-22) fall before scoring can start. R = 0.311; p = 0.92 > 2.5%.
**H-005 is rejected.**

Reported only: the signature of Gidea and Katz (τ ≥ 0.89) appears on 1.5% of scored days and before none
of the seven onsets; τ ≥ 0.85 on 3.6% of days. The same test with the spectral density of realized
volatility: R = 0.430, p = 0.85; with clouds of 100 days: R = 0.474, p = 0.66. Post hoc, not a test: the
lower tail of the same null gives p = 0.084; before six of the seven onsets the spectral density of the
norm was falling, not rising.
