# A confirmation on unread prices: Binance spot, 2017 to 2019

Status: step 1 (coverage of the archive) registered 2026-12-20. No price is read in step 1.

## Why

The steps on 5-minute bars ([sources-plan.md](sources-plan.md), [factor-plan.md](factor-plan.md),
[activity-plan.md](activity-plan.md)) all read the same windows of the 11 perpetual contracts of B-001,
2020 to 2025. Their two periods replicate each other, but nothing was predicted before it was seen. The
prices of 2026-01 to 2026-11 were read by H-004 to H-006, and bars from 2026-12-01 accumulate at one
window per 57 days.

The public archive also holds spot klines from 2017-08. No step of this repository has read a spot price
or any price before 2020. A step whose statistics, windows and numerical predictions are fixed before those
files are opened would be a test, not a description.

Exchange-rate data were considered first. The terms of use of the one source with a published comparable
study (Dukascopy) forbid automated access and the building of a database without written consent (read in
full on 2026-12-20), so no exchange rate is downloaded.

## Step 1: what the archive holds (registered 2026-12-20)

The file listing of the archive, not the files: for every USDT-quoted spot symbol, the months from the
first to 2019-12 that have a 5-minute kline file. Names and dates of files only; no zip is downloaded and
no price is read.

    python -m mmlab.data_ingestion.binance_spot_coverage --until 2019-12 \
        --out results/binance/spot_5m_coverage.csv

The universe, the period and the predictions of the confirmation are registered in step 2, after this
listing and before any download. Fixed already, so that the listing cannot shape them:

- the windows, the weekly rhythm, the statistics and the estimators are those of the three steps above,
  unchanged;
- the universe will be a rule on the listing alone (USDT-quoted, not a stablecoin or a leveraged token,
  a file for every month of the period), never a choice of names;
- the period ends 2019-12-31, so that no bar overlaps the perpetual contracts' data;
- spot and perpetual contracts are different instruments and the market of 2017 to 2019 was younger and
  thinner: a prediction that fails may mean a different market and not an error, and the step will say
  which predictions it treats as properties of the instrument.

## Result of step 1

Not run yet.
