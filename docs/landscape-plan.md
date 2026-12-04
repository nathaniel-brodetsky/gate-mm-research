# Landscapes of crashes on crypto: a pre-registered test of Gidea and Katz (2018)

Opened 2026-12-04, after the MF-TDA study (`mftda-plan.md`) ended. That study tested an unpublished
framework; this one tests the most cited claim of topological data analysis in finance.

## The claim

Gidea and Katz (Physica A 491, 820–834, 2018; arXiv:1703.04385): point clouds of w = 50 daily log
returns of four US indices (d = 4), Vietoris–Rips H1 persistence landscapes, their L1 and L2 norms; in a
500-day rolling window the variance, lag-1 autocorrelation and low-frequency spectral density of the
norms; over the 250 trading days before the crashes of 2000 and 2008 the spectral density rose with
Kendall tau 0.89 and 1.00. No null distribution of tau and no forecast compared with volatility were
reported. Gidea et al. (arXiv:1809.00695) applied the method to Bitcoin, Ethereum, Litecoin and Ripple.

## What is tested

The same construction on BTCUSDT, ETHUSDT, LTCUSDT and XRPUSDT (Binance USD-M), daily closes at
00:00 UTC, 2020-01 to 2026-11. Two hypotheses, registered before any statistic of them was computed,
sharing a family level of 5%:

- **H-005** (`hypotheses/H-005-landscape-crash-warning.md`): their signature, with a null. Is the 250-day
  Kendall tau of the spectral density of the L1 norm higher before crash onsets of the equal-weight
  index than on other days? p from every circular shift of the onset dates.
- **H-006** (`hypotheses/H-006-landscape-norms-beyond-volatility.md`): practical value. Do the norms add
  to two realized volatilities in forecasting a 20% fall of the index within 30 days, walk-forward by
  year 2021–2026? p from resampling whole quarters.

Reported beside them, deciding nothing: the share of all days on which the signature (tau ≥ 0.89)
appears; the same indicators for realized volatility in place of the VIX; the L2 norm; clouds of 100
days.

## Choices made here, not by Gidea and Katz

- The low-frequency band: the lowest eighth of the positive frequencies of the periodogram.
- Raw (not standardized) returns, all landscape layers; norms computed exactly from the bar lengths.
- Crash onsets: the index closes 25% below its highest close of the 30 days before, at least 90 days
  after the previous onset.
- H-006: target, horizon, volatility features, ridge penalty 0.1, quarter blocks.

## How it is run

`python -m mmlab.mftda.landscapes data/processed/B001_1h_h004 --out results/landscapes/gk_crypto.json
--series results/landscapes/gk_crypto_series.csv`; the command refuses to run unless H-005 and H-006 are
registered. It runs once.

## What either answer means

- Signature unusual before onsets and norms useful beyond volatility: a replicated early warning, with
  the evidence standard the original lacked.
- Signature as common on ordinary days and no forecast gain: the published evidence does not separate
  crashes from ordinary days on crypto, and the norms carry nothing that volatility does not.

## Results (2026-12-04)

Run once, commit 6634c40; both hypotheses are rejected (details in their files).

- **H-005**: before the seven crash onsets that can be scored (2022-05 to 2026-11) the 250-day Kendall
  tau of the spectral density of the L1 norm was −0.81, −0.71, +0.85, −0.71, −0.58, −0.49 and −0.54;
  p = 0.92 against every circular shift of the onsets. The signature of Gidea and Katz (tau ≥ 0.89)
  appears on 1.5% of days and before none of the onsets. Post hoc: the indicator tended to fall, not
  rise, before onsets (lower-tail p = 0.084).
- **H-006**: the norms add +0.0086 nats to two realized volatilities in forecasting a 20% fall within 30
  days, p = 0.39, all of it in 2021. No model ranks the falls better than chance out of sample: the sign
  of the link between volatility and a fall ahead changes from year to year.

On crypto, the landscape signature of crashes is rare, absent before the crashes it should precede, and
of no use beyond volatility.
