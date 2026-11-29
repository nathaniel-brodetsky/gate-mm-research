# Risk: can a maker's heavy days be forecast?

Status: step 1 written 2026-11-29; not yet run. Stage 3 found that the losses of the liquidity on the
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
