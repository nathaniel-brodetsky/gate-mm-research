# Documentation

Stage reports (`stageN-*.md`) and technical decision records (`decisions/`).

| Report | Status |
|---|---|
| [Stage 1 — Gate market data audit](stage1-data-audit.md) | complete |
| [Stage 2 — plan](stage2-plan.md) | complete |
| [Stage 2 — report: what liquidity earns on illiquid Gate spot pairs](stage2-report.md) | complete: H-001, H-002, H-003 rejected |
| [Stage 3 — research program](stage3-plan.md) | spot market making concluded; direction open |
| [Stage 3 — report: passive market making on illiquid spot pairs](stage3-report.md) | complete |
| [Topological features: the lab first (stage 3, step 3b)](topology-plan.md) | closed: no gain over simple statistics |
| [Lead-lag from the wider market (stage 3, step 3c)](leadlag-plan.md) | closed: BTC explains at most 2 bp |
| [Risk: can a maker's heavy days be forecast?](risk-plan.md) | step 1 closed: no forecast helps a maker |
| [The MF-TDA framework: where does it add information? (pre-registration)](mftda-plan.md) | linear models: no target where it adds information (synthetic 1, 1b; Binance 2, 3, 5, 7; E(D)/Δα, entropy, h(2) structure); blind to direction by construction; target 8 (boosted trees): one weak candidate, H-004, rejected on 2026 (−0.0027 nats, p 0.72); concluded |
| [Landscapes of crashes on crypto: a pre-registered test of Gidea and Katz (2018)](landscape-plan.md) | complete: H-005 rejected (p 0.92), H-006 rejected (p 0.39) |
| [The shape lab: is there a task on which topology beats strong statistics?](shape-plan.md) | niche replicated on new seeds (framework 8/8, topology 5/5); does not generalise to smooth systems (0/4, 2/4); sharp features carry most of the framework's gain, not all |
| [The framework explorer: rare, precise rules for falls](explorer.md) | a tool, not a test: explore 2020–2023, check 2024–2025, a candidate is tested on data after 2026-11 |
| [The framework on 5-minute bars: intraday falls](intraday-plan.md) | closed at step 2: the framework adds nothing to strong statistics on 5- and 10-minute windows (−0.046 and +0.0065 nats); smoothing filters draw structure of their own |
| [Topology of the correlation network against market falls](network-plan.md) | closed: no candidate in 6 cells; topology alone near chance (AUC 0.47–0.53), worse than the baselines everywhere |
| [Topology of the order book](orderbook-plan.md) | closed at step 4: no candidate in 6 cells; for a contract's 1-day falls topology adds at most 0.0025 nats; the October 2025 gap is in the archive itself |
| [Takens embeddings of six hourly series](takens-plan.md) | closed: no series has a low dimension; no candidate (1-day falls −0.0011 nats, detectable 0.0020) |
| [The ceiling of window geometry](ceiling-plan.md) | closed: the raw window makes every forecast worse (ROCKET and boosted trees); geometry of the window not tested further |
| [The full Gate order book](gatebook-plan.md) | steps 1 to 7 complete: the development gain of topology was plain statistics of the top of the book; H-007 not confirmed (gain −0.0040, interval −0.0049 to −0.0033); step 6 (descriptive): the quadratic measure failed; linearly, plain columns explain 0.12 to 0.42 of the variance of the top-of-book features and 0.75 to 0.79 of the totals, counts and entropies of the alpha complex; step 7: with trees, top-of-book H0 is activity (0.91 to 0.97), H1 totals mostly activity, the longest H1 bars are not (0.42, 0.07); step 8 (H-008, the longest H1 bars on nine contracts not read before) stopped at the probe: the archive gave no book or no slices for any of their 351 probe hours |
| [MF-DFA on binomial cascades: the passport](cascade-plan.md) | run 2026-12-18 (synthetic): Delta alpha tells the golden cascade from noise and from p = 0.55 and 0.70 at 16,384 steps only (4.5% and 0% inside its band), and overshoots the known 0.188 (mean 0.292); h(0.5) − h(5) dropped; a barcode estimator dropped before registration |
| [Where the width of the spectrum comes from, and the golden cascade](sources-plan.md) | run 2026-12-19: order in time, nonlinear structure and heavy tails each widen the spectrum in both periods; the distribution is the main source (a shuffle keeps 0.37 to 0.39 of a width of 0.47 to 0.49, noise has 0.09); with the tails removed the width is 0.19 to 0.21; the golden cascade is rejected by the rule (79.5% and 72.5% of windows in its band against 80%), on spread, not on centre; note of 2026-12-19: against the calibration's bands of 2,000 windows the rule would pass (88.5% and 83.3%), so the step neither rejects nor supports it; the median width reads as a share of 0.614 and 0.625 |
| [From a width to a share: the calibration of the cascade estimator](calibration-plan.md) | run 2026-12-19 (synthetic, 96,000 windows): the Gaussianised width reads as a share to about 0.01 with a hundred independent windows; 0.618 is told from 0.55 and 0.70 with 12, from 0.60 or 0.64 with about 100; a lognormal cascade with nu² = 0.056 is as wide as the golden one, so the width names no process |
| [The market's part and a contract's own part of the width](factor-plan.md) | run 2026-12-19: planted check holds; the factor and the contracts' own parts are equally wide (0.185 and 0.175, 0.184 and 0.187; shares 0.60 to 0.61); 68% and 72% of own parts above noise; taking the market out (R² 0.66) does not narrow the spectrum; the sizes of the own parts are correlated across contracts (0.22 and 0.18): one shared activity is the account to test next |
| [Is the width one shared activity?](activity-plan.md) | run 2026-12-19: planted check holds; verdict partly in both periods: dividing a contract's own part by the hourly activity of the other contracts removes 42% and 37% of its excess width over noise (0.175 to 0.141, 0.187 to 0.153); 39% and 49% of windows stay above noise; the surviving layer is an upper bound on what is the contract's own |
| [A confirmation on unread prices: Binance spot, 2017 to 2019](spot-plan.md) | step 1 run 2026-12-20: 16 USDT symbols have every month from 2018-06 to 2019-12; step 2 run 2026-12-20: universe S-001 (15 symbols), 11 predictions fixed before the download, 4 of 10 calendar windows whole (60 windows); step 3 run 2026-12-20: not confirmed, P5, P6 and P10 failed (4 calendar windows, 51 symbol-windows) |
| [Circulation in the states of the book: a calibration on a planted chain](vortex-plan.md) | step 1 run 2026-12-29 (synthetic, no market data): a cycle planted in a chain of 75 states; the plug-in entropy production is biased (0.54 nats per step against a true 0 at 3,000 steps, 0.14 at 30,000), the z-test is conservative (false-positive rate 0.002 and 0.010) and finds a = 1 (0.028 nats) only at 30,000 steps; P3 and P6 failed, not usable as it stands |
| [Stage 4 — USDT-M perpetuals (separate track)](stage4-plan.md) | concluded: passive market making not viable |
| [Stage 4 — report: passive market making on illiquid Gate USDT perpetuals](stage4-report.md) | complete |
| [H-001 / H-002 results, development period](results/h001-h002-development.md) | generated |
| [H-001 / H-002 results, validation period](results/h001-h002-validation.md) | generated |

Decisions: [D-001 research universe](decisions/D-001-research-universe.md), [D-002 testing standard](decisions/D-002-testing-standard.md), [D-003 perpetuals universe](decisions/D-003-perp-universe.md).
