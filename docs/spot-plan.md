# A confirmation on unread prices: Binance spot, 2017 to 2019

Status: step 1 (coverage of the archive) run 2026-12-20 (38a6d79). Step 2 (universe, period, predictions,
download) registered 2026-12-20, before any spot file was downloaded, and run the same day (a49c631): 4
of the 10 calendar windows are whole, for all 15 symbols. Step 3 (the predictions scored) registered
2026-12-20 with no amendment, run the same day (1646614): not confirmed, P5, P6 and P10 failed.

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

Run 2026-12-20 at 384a194, committed as a49c631 (`results/binance/S001_5m_summary.csv`,
`results/binance/S001_5m_windows.csv`). 285 monthly files, every checksum verified.

- Eleven symbols have 166,042 bars from 2018-06-01; ETC, ICX, ONT and TRX start between 2018-06-08 and
  2018-06-13. No bar is off the 5-minute grid.
- Twelve symbols have 11 breaks and 710 missing bars; ETC, ICX and ONT have 10 and 590. The breaks of
  ADA, the one symbol printed, are of 12 to 120 bars (1 to 10 hours), on 2018-06-26, 06-27, 07-04, 10-19,
  11-14 and 2019-03-12, 05-15, 06-07, 08-15, 11-13, 11-25. Equal counts and equal whole windows across
  symbols point to halts of the exchange; the break times of the other symbols were not compared.
- Whole calendar windows: numbers 1, 3, 5 and 8 of 10, and each of them for all 15 symbols. 60 windows.

| window | first return | last return |
|---|---|---|
| 1 | 2018-07-27 21:25 | 2018-09-22 18:40 |
| 3 | 2018-11-18 16:05 | 2019-01-14 13:20 |
| 5 | 2019-03-12 10:45 | 2019-05-08 08:00 |
| 8 | 2019-08-30 02:45 | 2019-10-26 00:00 |

Six windows are lost to halts of a few hours. The count used the open times of the bars and no price.

## Step 3: the predictions scored

Registered 2026-12-20, before any statistic of a spot price was computed.

**No amendment.** The rule of step 2 allows the window rule to be changed only if too few windows survive
for the predictions to be testable, and "not testable" was defined as fewer than 4 calendar windows with
at least 6 whole symbols. Four qualify. The windows therefore stay as registered. Placing windows between
the halts instead of on the calendar grid would give 6 windows in place of 4 (counted by hand from the
break times of ADA above); that is not done, because the registered condition for it is not met.

**What 4 calendar windows can carry.** Known before the run and not a reason to change a rule:

- P1, P6, P8, P10 and P11 are medians and shares over 60 symbol-windows, or over 4 calendar windows for
  P8. They are read as registered.
- P2 to P5 and P9 ask for a bootstrap interval over calendar windows. With 4 of them a draw takes one of
  35 combinations, so the interval is coarse: it is close to the range of what the 4 windows give one by
  one. A pass says that all, or all but a rare draw, of the 4 windows agree in sign; it is weaker than the
  same pass on the 24 and 12 calendar windows of the perpetual contracts (factor step).
- P7 is the median of 4 differences.
- The 15 symbols share each window, so the 60 windows are not 60 independent observations. Nothing here
  reads a width as a share: the calibration ([calibration-plan.md](calibration-plan.md)) needs about 100
  independent windows to tell 0.618 from 0.60 or 0.64.

**What is computed** (`mmlab.mftda.spot confirm`), with the functions of the three steps unchanged:
`sources.widths` for every symbol-window, `factor.window_rows` and `activity.window_rows` for every
calendar window, the planted checks of the two steps at this module's seed, `top`, the noise mean and the
noise median from the `binomial/0.50` Gaussianised cell of `results/mftda/calibration.json`. The noise
mean in P5 is that cell's (0.0935); the sources step took it from its own 200 reference windows.

**Scoring** is that of step 2, programmed in `spot.score`: each prediction is true, false, or not scored
with its reason (a planted check that fails). The verdict is *confirmed on spot* if P1 to P6, P8, P9 and
P10 are all true, *not confirmed* with the failed ones named if any of them is false.

**What either outcome means.** Confirmed: the five statements about 5-minute crypto returns held on
prices nobody here had read, of another instrument (spot, no funding) and of earlier years, within what
4 windows can show. Not confirmed: the failed prediction names which statement does not carry over, and
the docs of that step get a dated note. In both cases this is one test on one exchange.

    python -m mmlab.mftda.spot confirm data/processed/S001_5m --workers 24 \
        --out results/mftda/spot_confirm.json

## Result of step 3

Run 2026-12-20 at 98c142e, committed as 1646614 (`results/mftda/spot_confirm.json`). [бэктест, spot
2018-06 to 2019-12, 4 calendar windows]. The planted checks of both steps hold, so every prediction was
scored. **Verdict: not confirmed; P5, P6 and P10 failed.**

**A count to correct.** Step 2 counted 60 whole windows from open times alone. The unchanged rule also
drops a window when more than 10% of its returns are zero, and that needs prices, so it could not be
counted there. 9 of the 60 fall to it, all of them in thin coins: QTUM (3 of 4 windows lost), TRX (2),
ICX, IOTA, NEO and ONT (one each). 51 symbol-windows are scored, in 4 calendar windows (15, 13, 13 and 10
symbols). Every calendar window still has at least 6 symbols, so the condition for being testable holds.
The surviving set leans towards the liquid coins.

| | prediction | spot | perpetuals 2020-25 | |
|---|---|---|---|---|
| P1 | median `gauss` width in 0.16 to 0.23 | 0.187 | 0.191, 0.207 | pass |
| P2 | real - shuffle, interval above 0 | +0.138 (+0.099, +0.185) | +0.101, +0.081 | pass |
| P3 | real - iaaft, interval above 0 | +0.160 (+0.095, +0.192) | +0.118, +0.080 | pass |
| P4 | real - gauss, interval above 0 | +0.257 (+0.200, +0.298) | +0.267, +0.273 | pass |
| P5 | order - distribution, interval below 0 | -0.047 (-0.189, +0.006) | -0.160, -0.198 | **fail** |
| P6 | own parts above `top`, at least half | 0.37 | 0.68, 0.72 | **fail** |
| P7 | factor - own within 0.04 of 0 | -0.026 | +0.018, -0.005 | pass |
| P8 | correlation of absolute own parts at least 0.10 | 0.148 | 0.22, 0.18 | pass |
| P9 | own - after, interval above 0 | +0.053 (+0.049, +0.067) | +0.042, +0.034 | pass |
| P10 | more than 10% of `after` above `top` | 0.08 | 0.39, 0.49 | **fail** |
| P11 | removed fraction in 0.20 to 0.60 | 1.08 | 0.42, 0.37 | fail, reported beside |

Medians of the widths: real 0.449, shuffle 0.285, iaaft 0.283, gauss 0.187; own part 0.142, after
division 0.091 (noise median 0.095, `top` 0.154); R^2 of the factor 0.533.

**What carries over.** The width of the real returns is mostly the width of their distribution and their
tails: removing the order (shuffle) takes it from 0.449 to 0.285, and Gaussianising takes it to 0.187, in
the band of the perpetual contracts. The three differences are above zero in the interval of 4 windows,
and the signs agree window by window (medians of real, shuffle, iaaft, gauss per calendar window: 0.430,
0.255, 0.217, 0.239; 0.429, 0.270, 0.265, 0.155; 0.458, 0.315, 0.291, 0.194; 0.475, 0.405, 0.412, 0.134).
The part of the width that a symbol shares with the others is there too (P7, P8).

**What does not.**

- **P5.** The point estimate has the registered sign and the interval ends 0.006 above zero. With 4
  calendar windows that is a miss by a hair, and it is scored as a miss. The size of the order part
  relative to the distribution part is smaller on perpetuals (-0.16, -0.20) than here (-0.047): on spot
  the distribution part is +0.191 and the order part +0.138.
- **P6.** The own part is above the noise ceiling in 37% of symbol-windows, not 68% to 72%. Its median,
  0.142, is above the noise median 0.095 and below `top` 0.154.
- **P10, P11.** Dividing by the shared hourly activity takes the own part from 0.142 to 0.091, which is
  at the noise median: nothing is left above noise (8% of windows above `top`). On perpetuals the same
  step removed about 40% and left a layer in 39% and 49% of windows. The account of "two layers" (a
  market part and a part of its own that survives the activity) does not carry over to these years: here
  the own part is, within what 4 windows show, shared activity.

**Not read from these numbers.** That the structure is smaller on spot as such: the years (2018-19, a bear
market and a different exchange population), the instrument (spot, no funding) and the set (51 windows, 4
independent calendar windows, the thin coins gone) all differ at once, and 4 windows cannot separate
them. No share of a cascade is read from a spot width. Predictions P5, P6 and P10 are not re-tried on
this data.

**What follows.** The picture of 2020 to 2025 is not confirmed as stated. Two of its five statements hold
on unread prices (the width lies in the tails and the distribution, and the sources have the registered
signs), and the two-layer statement fails. The perpetual-contract docs get a dated note pointing here.
The forward test on perpetuals from 2026-12-01 stays the next out-of-sample read; at one window per 57
days it will take a long time to gather.
