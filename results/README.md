# Results

Outputs of registered tests, committed unchanged, so that every number in the hypothesis files and
reports can be traced to a file and a code commit. Reports in `docs/results/` are generated from these
files with `python -m mmlab.reporting.h001_h002_report`.

Evaluation code (`mmlab.evaluation`, `mmlab.microstructure`) is the same at 35449bd and b0881fb.

Reproducibility: rerunning a command on the same dataset gives the same integers and strings, but
floats can differ in their last bits, because polars adds in parallel and the order of additions
changes between runs. Two runs of the development evaluation differed by at most 4.1e-14 relative
(2026-11-24). Check a rerun with `python -m mmlab.evaluation.compare new.json results/<file>
--ignore role`, which accepts float differences up to 1e-12 absolute or 1e-9 relative.

| File | Command | Code commit |
|---|---|---|
| `h001_h002/development.json` | `python -m mmlab.evaluation.h001_h002 data/processed/U001 --period development` | 35449bd |
| `h001_h002/development_no_spyx.json` | the same with `--exclude SPYX_USDT` (D-001 amendment 2) | 35449bd |
| `h001_h002/validation.json` | `python -m mmlab.evaluation.h001_h002 data/processed/U001 --period validation` | b0881fb |
| `h001_h002/validation_no_spyx.json` | the same with `--exclude SPYX_USDT` | b0881fb |

`h003_explore/explore.csv` is the output of `python -m mmlab.microstructure.conditional data/processed/U001` (exploration for H-003, periods before 2026-11-01 only).

`h003/exploration_dry_run.json` is `python -m mmlab.evaluation.h003 data/processed/U001 --period exploration`: the H-003 test run on the data used to pick its threshold, to check the code before November; it decides nothing.

`lab/pools.json`, `lab/realism_empirical.json`, `lab/checks_empirical.json` and
`lab/compare_empirical.json` repeat the lab with the resampling generator (`python -m
mmlab.evaluation.lab pools`; the pools themselves stay in `data/interim/lab_pools/`).

`lab/daypools.json`, `lab/realism_days.json`, `lab/checks_days.json` and `lab/compare_days.json`
repeat it with the calendar-day generator (`python -m mmlab.evaluation.lab pools --kind days`; the
pools stay in `data/interim/lab_daypools/`). `lab/tails_days.json` is `python -m mmlab.evaluation.tails
results/lab/daypools.json --compare results/lab/compare_days.json --dataset data/processed/U001`: the
heaviest days of every pair. `lab/pooled.json`, `lab/pooled_empirical.json` and `lab/pooled_days.json`
are `python -m mmlab.evaluation.lab pooled` on `lab/calibration.json`, `lab/pools.json` and
`lab/daypools.json`: the pooled median rule of H-003 under several truths. `lab/levels.json` and
`lab/levels_days.json` are `python -m mmlab.evaluation.lab pooled --reps 4000` on `lab/calibration.json`
and `lab/daypools.json`: the same with the random-pairs null and the p-value of every period, for the
calibrated level.

`h004_explore/quote_pause.json` is `python -m mmlab.microstructure.quote_pause data/processed/U001`:
quote pauses on unusual prices or trading, exploration period, research pairs (stage 3, step 3a).
`h004_explore/state.json` is `python -m mmlab.microstructure.state_explore data/processed/U001`:
realized spread by the as-of state before the trade (stage 3, step 4a).
`h004_explore/fills.json` is `python -m mmlab.execution_simulator.fill_explore data/processed/U001`:
fills of virtual orders at the back of the queue (stage 3, step 6a).
`h004_explore/fills_grid/` holds the same with `--queue`, `--latency-ms`, `--horizon-s` and `--size-usdt`
varied (step 6b); file names give the settings.
`h004_explore/fills_improve/` holds the same with `--improve-ticks 1`: orders one tick inside the spread
(step 6c).
`h004_explore/round_trips/` holds `python -m mmlab.execution_simulator.round_trip data/processed/U001`
with entry and exit lifetimes varied: round trips of orders one tick inside the spread (step 6d).

`h004_explore/leadlag_btc.json` is `python -m mmlab.microstructure.leadlag_explore` (stage 3, step 3c)
on `data/processed/U001` with the reference grid of spot BTC_USDT (`python -m
mmlab.market_data.reference_grid`, August–October 2026): per pair, buckets of BTC's signed move before
and (ex post) after each trade with theta, the effect of not quoting above 3 bp, and the screen with
the decision of the rule written before the run.

`risk/vol_forecast.json` is `python -m mmlab.risk.vol_forecast data/processed/U001` (risk, step 1):
per pair the daily realized variance, volume and P&L of August–October 2026, the HAR fit, and on
October the QLIKE, heavy-day AUC and pause gain of each forecast, with the decision of the rule.

`topology/regime_lab.json` is `python -m mmlab.topology.regime_lab` (stage 3, step 3b): per scenario
and window, the test AUC of the baselines, of topology and of both, the gain with its 99% interval,
AUC by time since the switch, single-feature AUCs, and the decision by the rule written before the run.

`perp_archive/` holds `python -m mmlab.data_ingestion.gate_archive_map summary` on the scans of the
order book archive (stage 4, step 1): `futures_orderbooks.csv` for futures BTC_USDT and GPS_USDT,
`spot_control.csv` for spot BTC_USDT; the raw scans stay in `data/interim/archive_map/`.
`perp_universe/candidates.csv` is `python -m mmlab.data_ingestion.perp_candidates` (stage 4, step
2b-1): the USDT perpetuals listed before 2025-06-01 and available on 2025-07-01 according to
Tardis.dev's symbol list, with today's Gate fields where the contract is still listed and the size of
its June 2025 trades file; the raw answers stay in `data/raw/meta/`.

`perp_explore/markouts.json` is `python -m mmlab.microstructure.perp_explore data/processed/U002`
(stage 4, step 3b): per research contract of U-002 over July–October 2025, realized spread before and
after the two fee scenarios, by quoted half-spread, with and without the last 14 days before a
delisting; and the medians over contracts.

`perp_explore/round_trips_{pessimistic,optimistic}.json` is `python -m
mmlab.execution_simulator.perp_round_trip data/processed/U002 --queue ...` (stage 4, step 3c): per
research contract, the round trips of a new maker quoting one contract one tick inside the spread, net
bp under the two fee scenarios, with and without the last 14 days before a delisting.

`perp_explore/own_fills_pessimistic.json` is the same command with `--measure fills` (stage 4, step
3c-2): per contract, the markout of the maker's own entry fills at 60 and 300 s before any exit.

`perp_universe/activity_2025-06.csv` is `python -m mmlab.data_ingestion.perp_activity` (stage 4,
step 2b-2): per candidate with a June 2025 trades file, active days, trades, median daily trades and
contract notional, and the median daily quote volume where Gate still gives the multiplier.

`perp_archive/coverage/GPS_USDT-YYYY-MM.csv` is `python -m mmlab.orderbook.gate_coverage --biz
futures_usdt --market GPS_USDT --quiet` for one month (stage 4, step 2a): one row per hour with its
status, last row, chain to the previous hour and the ids lost at a break.

`lab/realism.json` is `python -m mmlab.evaluation.lab realism data/processed/U001` on that calibration:
real daily statistics ranked among synthetic periods.

`lab/compare.json` is `python -m mmlab.evaluation.lab compare` on the same calibration: the
candidate day tests of `mmlab.evaluation.day_tests` side by side.

`lab/calibration.json` and `lab/checks.json` are `python -m mmlab.evaluation.lab calibrate` on `data/processed/U001` (exploration period) and `python -m mmlab.evaluation.lab run` on that calibration: how the statistical methods behave on synthetic data like ours.

`ws_probe/probe-20261123T220212Z.txt` is the output of `python -m mmlab.data_ingestion.gate_ws_probe
summarize` on the 10-minute recording of 2026-11-23 (code at 58e6296); the raw recording stays in
`data/raw/ws_probe/`.

The dataset `data/processed/U001` is not committed. It was built on 2026-11-23 with
`python -m mmlab.market_data.build_dataset configs/universe_U001.json data/processed/U001 --start
2026-08-01 --end 2026-11-01`: 15 pairs before 35449bd and 9 with it (that commit changed retries and
memory use, not the output). SUKU_USDT rebuilt at 35449bd is identical to its first build (top of
book, trades and hourly checks).

`mftda/calibration_256.json` is `python -m mmlab.mftda.lab --calibrate`: the strength of each synthetic
process of target 1 ([mftda-plan](../docs/mftda-plan.md)) set on the baselines alone, before any
framework feature was computed on those processes.

`mftda/synthetic_256.json` and `mftda/synthetic_128.json` are `python -m mmlab.mftda.lab` at 256 steps
(the deciding run of target 1) and `--window 128`; `mftda/finite_size.json` is `--finite-size`: Delta
alpha of each process by window length.

`mftda/calibration_2048.json` is `python -m mmlab.mftda.long_lab --calibrate`: the strengths of target
1b (amendment 1 of [mftda-plan](../docs/mftda-plan.md)) set on the 14 statistics alone.

`mftda/long_2048.json` and `mftda/long_4096.json` are `python -m mmlab.mftda.long_lab` at 2,048 steps
(the deciding run of target 1b) and `--window 4096`.

`binance/B001_summary.csv` is `python -m mmlab.data_ingestion.binance_archive build` on the
development months (2020-01 to 2025-12) of universe B-001 (`configs/universe_B001.json`, from
`... universe`): one row per symbol with its first and last hour, rows and gaps in the hourly grid.

`mftda/binance_explore.json` is `python -m mmlab.mftda.binance_explore explore` on the features of
universe B-001, 2020-2025 (`... features`, cached in `data/interim/`): target 2 exploration.

`mftda/binance_detail.json` is `python -m mmlab.mftda.binance_explore detail` on the same features:
the framework against the statistics alone and against a constant forecast, over ridge penalties.

`mftda/binance_vol.json` and `mftda/binance_filter.json` are `python -m mmlab.mftda.binance_targets vol`
and `... filter` on the features of B-001 (2020-2025): targets 3 (volatility forecasts against HAR-RV)
and 5 (the chaos filter against a volatility filter and random filters).

`mftda/binance_direction.json` is `python -m mmlab.mftda.binance_targets direction`: target 7, three
classes of the next return. `binance_filter.json` was re-run on 2026-12-03 with the time-shifted random
filters added.

`mftda/binance_ratio.json` is `python -m mmlab.mftda.binance_ratio`: E(D) / Delta alpha on drawdown risk
and three-class direction, the latter split into sign and size.

`mftda/binance_entropy.json` is `python -m mmlab.mftda.binance_ratio --variant entropy`: log E alone
and log E with log Delta alpha as two columns, on drawdown risk and three-class direction.

`mftda/binance_hurst.json` is `python -m mmlab.mftda.binance_hurst`: the h(2) structure test of
direction (balanced accuracy by tercile of |h(2) − 0.5|).

`mftda/binance_boost.json` is `python -m mmlab.mftda.binance_boost`: target 8, XGBoost on the
statistics, the framework and both, on the drawdown and direction cells of targets 2 and 7.

`mftda/h004_lab.json` and `mftda/h004_test.json` are `python -m mmlab.mftda.h004 lab` and `test`: the
level of H-004 fixed on 2021–2025, then its one test on 2026. `binance/B001_h004_summary.csv` lists the
hourly data through 2026-11.

`landscapes/gk_crypto.json` and `landscapes/gk_crypto_series.csv` are `python -m mmlab.mftda.landscapes`:
H-005 and H-006, Gidea and Katz (2018) on BTC, ETH, LTC and XRP perpetuals, 2020–2026; the series hold
the daily index return, both landscape norms and the two tau series.

`mftda/shapes.json` is `python -m mmlab.mftda.shapes`: the shape lab, topology against strong statistics on
periodic, shape and chaos tasks (docs/shape-plan.md).

`binance/B001_5m_summary.csv` lists the 5-minute klines of B-001, 2020–2025 (docs/intraday-plan.md, step 1).

`intraday/filters.json` is `python -m mmlab.mftda.intraday filters`: step 2 of the intraday track, noise
filters on shuffled windows and real windows against IAAFT surrogates on 5- and 10-minute bars.

`networks/dev.json` is `python -m mmlab.mftda.networks`: persistent homology of the correlation network of
10 B-001 contracts against falls of their equal-weight index, walk-forward 2021–2025 (docs/network-plan.md).

`binance/B001_bookdepth_days.csv` is `python -m mmlab.data_ingestion.binance_bookdepth availability`: the
daily bookDepth files of each B-001 contract in the archive listing, nothing downloaded
(docs/orderbook-plan.md, step 1).

`binance/B001_bookdepth_quality.csv` and `binance/B001_bookdepth_bad_days.csv` are
`python -m mmlab.data_ingestion.binance_bookdepth check`: per contract and month, the cover, complete
snapshots, outward shrinking and price misses of the bookDepth minutes, and the bad days left out
(docs/orderbook-plan.md, step 2).

`orderbook/dev.json` is `python -m mmlab.mftda.orderbook`: H0 and H1 of each day's cloud of order-book
profiles against falls of the market, walk-forward 2024–2025 (docs/orderbook-plan.md, step 3).

`binance/B001_bookdepth_quality_range.csv`, `binance/B001_bookdepth_bad_days_range.csv` and
`orderbook/dev_v2.json` are step 4 of the order-book track: the quality check with the bar-range price rule,
and version 2 of `python -m mmlab.mftda.orderbook` (docs/orderbook-plan.md).

`takens/embedding.json` is `python -m mmlab.mftda.takens select`: the delay and dimension of the Takens
embedding of six hourly series of B-001, chosen from the windows of 2020–2023 with no label read
(docs/takens-plan.md, step 1).

`takens/forecast.json` is `python -m mmlab.mftda.takens forecast`: 62 Takens features of six hourly series
against 37 baselines for each contract's own falls, walk-forward 2021–2025 (docs/takens-plan.md, step 2).

`ceiling/forecast.json` is `python -m mmlab.mftda.ceiling run`: ridge regression on ROCKET features and boosted
trees on the raw 256-hour window of six hourly series against the same learners on plain statistics, for each
contract's own falls, walk-forward 2021–2025 (docs/ceiling-plan.md).

`gatebook/survey.csv` and `gatebook/survey.json` are `python -m mmlab.orderbook.gate_survey`: one drawn hour a day
of the BTC_USDT and ETH_USDT perpetual books, 2021-08 to 2024-10, replayed and checked against the hour's
slices; good, missing and chained hours by market, period and month (docs/gatebook-plan.md, step 1).

`gatebook/dataset.json` and `gatebook/dataset_hours.csv` are `python -m mmlab.orderbook.gate_dataset`: six drawn
hours a day of the development months, the checks of every hour, and the rows and label means of the
dataset by market; the rows themselves stay in data/interim/gatebook/dev.parquet (docs/gatebook-plan.md,
step 2).

`gatebook/test.json` is `python -m mmlab.orderbook.gate_test`: for each of 21 labels, 22 baselines against the
baselines plus 29 topological features of the book, walk-forward by quarter in the development months
(docs/gatebook-plan.md, step 3).

`gatebook/dataset_twin.json` and `gatebook/dataset_twin_hours.csv` are `python -m mmlab.orderbook.gate_dataset
--twin --same-as data/interim/gatebook/dev.parquet`: the hours of step 2 built again with 14 plain statistics
of the top-of-book cloud, and the row-by-row comparison of the other columns with step 2; `gatebook/test_twin.json`
is `python -m mmlab.orderbook.gate_test --twin`: the 13 candidates of step 3 against 36 baselines that include
those statistics (docs/gatebook-plan.md, step 4).

`gatebook/dataset_hold.json` and `gatebook/dataset_hold_hours.csv` are `python -m mmlab.orderbook.gate_dataset
--twin --held-out`: six drawn hours a day of the held-out months, 2023-09-01 to 2024-10-11, with the checks of
every hour; `gatebook/heldout.json` is `python -m mmlab.orderbook.gate_test --held-out`: H-007, the one test of
`spread_60` on those months (docs/gatebook-plan.md, step 5).

`gatebook/redundancy.json` is `python -m mmlab.orderbook.gate_redundancy`: for each of the 29 topological
features of the development rows, the out-of-sample share of its variance that the 14 plain statistics and the
22 baselines explain, linearly and with squares and products, by feature and by family (docs/gatebook-plan.md,
step 6; the quadratic shares failed).
`gatebook/redundancy7.json` is `python -m mmlab.orderbook.gate_redundancy --step7`: the diagnosis of the
failure of step 6 and the shares measured again with gradient-boosted trees and on normal scores
(docs/gatebook-plan.md, step 7).
`gatebook/probe8.csv` and `gatebook/probe8.json` are `python -m mmlab.orderbook.gate_survey --probe`: the
first hour of every month from 2021-08 to 2024-10 of the nine contracts of step 8, checked as in step 1, and which
contracts enter; all 351 hours are missing and none enters (docs/gatebook-plan.md, step 8).
