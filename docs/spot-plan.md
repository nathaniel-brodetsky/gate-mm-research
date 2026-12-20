# A confirmation on unread prices: Binance spot, 2017 to 2019

Status: step 1 (coverage of the archive) run 2026-12-20 (38a6d79). Step 2 (universe, period, predictions,
download) registered 2026-12-20, before any spot file was downloaded.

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

## Result of step 1 (run 2026-12-20, 38a6d79)

`results/binance/spot_5m_coverage.csv`: 92 USDT-quoted spot symbols have a 5-minute file up to 2019-12.
BTCUSDT and ETHUSDT start in 2017-08. A file for every month to 2019-12 exists for 5 symbols from 2018-01,
16 from 2018-06, 18 from 2018-07 and 23 from 2019-01. One symbol (VENUSDT) has a month without a file.

## Step 2: universe, period, predictions, download (registered 2026-12-20)

**Universe S-001** (`configs/universe_S001.json`), by `binance_spot_coverage.universe` on the table of
step 1: a 5-minute file for every month from 2018-06 to 2019-12, bases pegged to a currency left out. 15
symbols: ADA, BNB, BTC, EOS, ETC, ETH, ICX, IOTA, LTC, NEO, ONT, QTUM, TRX, XLM, XRP against USDT. Of the
16 with every month, TUSDUSDT is left out as an exchange rate near 1.

**Period**: 2018-06-01 to 2019-12-31. Starting in 2018-01 would give 12 calendar windows but 5 symbols,
fewer than the 6 a calendar window needs in the factor and activity steps; 2018-06 gives 10 calendar
windows of 16,384 five-minute returns and 15 symbols. The choice was made on the listing alone.

**What is unchanged**: the windows (the calendar grid starting one bar after the period, a window whole
only if every bar is present and at most 10% of its returns are zero), the statistics, the estimators,
the bootstrap over calendar windows (2,000 draws), the planted checks, `top` = 0.154 and the noise cell of
`results/mftda/calibration.json`.

**What differs, and why**: there are no exploration years on spot, so the weekly rhythm of each symbol is
estimated on the whole period, 2018-06 to 2019-12, and divided out of the same bars. It is a nuisance
scale with 2,016 values against 166,000 bars a symbol.

**Predictions.** Each is a statement about the spot windows written from what the perpetual contracts
showed in 2020 to 2025 (in brackets). Intervals are the 95% bootstrap intervals of the steps.

Sources (sources-plan.md):

- **P1.** The median `gauss` width lies between 0.16 and 0.23. (0.191, 0.207)
- **P2.** median(real - shuffle) has its interval above 0. (+0.101, +0.081)
- **P3.** median(real - iaaft) has its interval above 0. (+0.118, +0.080)
- **P4.** median(real - gauss) has its interval above 0. (+0.267, +0.273)
- **P5.** The distribution is the main source: the interval of (order part - distribution part) is
  below 0. (-0.160, -0.198)

Factor (factor-plan.md):

- **P6.** At least half of the own-part windows are above `top`. (0.68, 0.72)
- **P7.** The median over calendar windows of factor minus own part is within 0.04 of 0.
  (+0.018, -0.005)
- **P8.** The median correlation between the absolute own parts is at least 0.10. (0.22, 0.18)

Activity (activity-plan.md):

- **P9.** median(own - after) has its interval above 0. (+0.042, +0.034)
- **P10.** More than 10% of the `after` windows are above `top`: the verdict is "partly". (0.39, 0.49)
- **P11.** The removed fraction lies between 0.20 and 0.60. (0.42, 0.37)

Reported and not scored, as properties of the instrument and the years: the share of variance the factor
explains, the `raw` widths, the widths read as shares.

**Scoring.** Each prediction passes or fails; nothing is averaged. The picture of 2020 to 2025 is
*confirmed on spot* if P1 to P6, P8, P9 and P10 all pass; P7 and P11 are quantitative and reported
beside. If any of P2, P4, P5 fails, the account of the sources does not carry over; if P6, P8, P9 or P10
fails, the account of the two layers does not. A planted check that fails makes its group not
interpreted, as before. P1 to P5 need no minimum of symbols; P6 to P11 use the calendar windows with at
least 6 whole symbols, and are *not testable* if fewer than 4 calendar windows qualify.

**Breaks in the bars.** Spot trading was halted for maintenance several times in these years, and a
break inside a window drops the window by the unchanged rule. How many windows survive is not known
before the download. This step therefore ends with a count made from open times alone
(`mmlab.mftda.spot windows`): bars, breaks, and whole calendar windows per symbol. If too few survive for
the predictions to be testable, the window rule may be amended once, on that count and before any
statistic is computed, and the amendment is recorded here with its reason.

    python -m mmlab.data_ingestion.binance_archive download configs/universe_S001.json \
        data/raw/binance_spot_5m --market spot --interval 5m --start 2018-06 --end 2019-12
    python -m mmlab.data_ingestion.binance_archive build configs/universe_S001.json \
        data/raw/binance_spot_5m data/processed/S001_5m --interval 5m --summary results/binance/S001_5m_summary.csv
    python -m mmlab.mftda.spot windows data/processed/S001_5m --out results/binance/S001_5m_windows.csv

## Result of step 2

Not run yet.
