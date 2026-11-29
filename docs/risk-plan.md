# Risk: can a maker's heavy days be forecast?

Status: step 1 done 2026-11-29 (`results/risk/vol_forecast.json`); findings at the end. Stage 3 found that the losses of the liquidity on the
illiquid spot pairs come in rare heavy days (the worst day's price range is at least three times the
median in 18 of 24 pairs) and that pausing on as-of signals of unusual activity gains at most 0.69 bp
(step 3a). Volatility clusters, so the probability of a heavy day may be forecastable even when its
moment is not. This asks whether a standard volatility model sees heavy days coming better than
yesterday's or last week's volatility, and whether that is worth anything to a maker.

## Step 1 (`python -m mmlab.risk.vol_forecast`)

U-001 research pairs, exploration period 2026-08-01 – 2026-10-31 (November stays closed for H-003).
Per pair and day: realized variance of the mid every 60 s (a day with fewer than half of its changes
observable, e.g. in an archive gap, has none) and the P&L of the liquidity that traded, sum of
v × (RS(60 s) − 0.1%). Heavy days: a pair's 10% worst P&L days.

Forecasts of day d from days before d: yesterday's RV; the 7-day mean; HAR-RV (Corsi, 2009) on the log
of yesterday's RV and of the 5- and 22-day means, slopes common to all pairs and a level per pair,
fitted on 2026-08-23 – 2026-09-30 and forecasting October.

On October, per pair: QLIKE loss (all forecasts scored on the same days, those where each is positive),
AUC for heavy days, and the change in theta when the maker does not
quote on days whose forecast exceeds the 90th percentile of the pair's realized RV in the fitting days;
the same pause by the realized RV itself (ex post) is the bound.

Rule, written before the run: HAR beats the simple forecasts if its QLIKE ratio to the better of them
(lower median QLIKE) is below 1 for the median pair, with the 95% bootstrap interval over pairs below 1.
It is worth something to a maker only if pausing on it also raises the median pair's theta by at least
1 bp more than pausing on that simple forecast.

## Findings of step 1 (2026-11-29)

October 2026, 24 pairs, medians over pairs [backtest]:

| forecast | QLIKE | AUC for heavy days (20 pairs) | theta gained by pausing |
|---|---|---|---|
| yesterday's RV | 0.810 | 0.626 | +0.00 bp |
| 7-day mean | 0.688 | 0.586 | +0.00 bp |
| HAR-RV | 1.615 | 0.578 | −0.28 bp |
| realized RV (ex post) | | | +0.27 bp |

- **The rule fails on both counts.** HAR's QLIKE is 2.53 times the 7-day mean's for the median pair
  (95% interval 1.87–4.09); pausing on it loses 0.28 bp against the 7-day mean. The fit puts its
  weight on the 5-day mean (slopes 0.01, 0.67, −0.01) and pulls October towards the level of
  August–September, which October did not keep; 39 fitting days are few for these pairs.
- **No volatility forecast can help here.** Even knowing a day's realized variance in advance,
  pausing on the top-decile days gains 0.27 bp for the median pair. Volatility tells heavy days apart
  only weakly (yesterday's RV: AUC 0.63): a maker's losses are not concentrated in volatile days.
- Closed: volatility forecasting as a quoting filter for these pairs. As in stage 3, step 3a, the
  losses come from the fills themselves, not from days that could be avoided.
