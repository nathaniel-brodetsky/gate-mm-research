# Topology of the correlation network against market falls (plan)

Registered 2026-12-06, before any feature is computed on the archive.

## Question

Does the persistent homology of the correlation network of B-001 contracts add to volatility and to plain
correlation statistics in forecasting a fall of the whole market?

## Why

Every earlier test put returns of one contract, or days of four, into a point cloud ([mftda-plan.md](mftda-plan.md),
[landscape-plan.md](landscape-plan.md), [intraday-plan.md](intraday-plan.md)). Here the points are the
contracts themselves and the distance between two is how little they move together, the construction of
correlation-network studies (minimum spanning trees of markets, and their persistent homology). It also
covers three things not tried before: H0 of the market as a whole, a Betti-1 curve summary, and distances
between diagrams over time. The prior is low: the length of the spanning tree is close to a function of
the mean correlation, which the baselines hold.

## Design

- **Data.** `data/processed/B001_1h`, hourly closes 2020-2025; 10 contracts: B-001 without EOSUSDT, whose
  archive ends on 2025-05-21, so every window has the same vertices. No data from 2026.
- **Decisions.** Every day at 00:00 UTC, from the trailing 7 or 30 days of hourly returns (a window needs
  90% of its hours with every contract present).
- **Network.** Pearson correlations, distances d = sqrt(2 (1 - rho)), the Vietoris-Rips filtration on the
  10 contracts, H0 and H1 (GUDHI 3.13).
- **Topology (11).** H0 total (the spanning tree's length), longest and entropy; H1 total, longest, count,
  entropy and landscape L1 norm; the Betti-1 peak (most loops alive at one distance); the Wasserstein-1
  distances of the H0 and of the H1 diagram from those of 7 days before.
- **Baselines (7).** The equal-weight index's volatility over the window and over the last 24 hours, its
  return over the window, the mean correlation, the largest eigenvalue's share, the dispersion of the
  contracts' window returns, and the mean absolute change of the correlations in 7 days.
- **Target.** The equal-weight index (rebalanced hourly) falls X below its level at the decision within H
  days: (H, X) = (1 day, 5%), (7 days, 10%), (7 days, 20%). With two windows, six cells.
- **Models.** Walk-forward by year, 2021-2025: ridge logistic regression on the baselines, on topology,
  and on both, trained on decisions whose labels end before the test year, its penalty (0.001 to 10)
  chosen on the last fifth of those decisions.

## Rule

Gain = mean test log-loss of the baselines minus that of baselines plus topology; interval from resampling
whole months at 1 - 0.05/6. A cell is a candidate if the gain is at least 0.005 nats and its interval lies
above zero. A candidate becomes a hypothesis, registered before it is tested once on data after 2026-11.
No candidate: correlation-network topology adds nothing to these baselines for market falls on B-001.
Either way the order book (Binance's public depth files) comes next, in a plan of its own.

    python -m mmlab.mftda.networks data/processed/B001_1h --out results/networks/dev.json \
        --features data/interim/networks_B001.parquet
