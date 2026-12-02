# Stage 2 — report: what liquidity earns on illiquid Gate spot pairs

Status: complete 2026-12-03. The three registered hypotheses are decided and the U-001 holdout pairs
were opened once (2026-12-02). Universe: [D-001](decisions/D-001-research-universe.md), 24 research
and 12 holdout pairs; data: Gate's free archive (order books in 100 ms batches, monthly trades).

## Answer

No. On these pairs the liquidity that trades does not earn the 0.10% VIP 0 maker fee, most of a
trade's impact is in the price within a second, and the one place where makers do seem to be paid,
quoted half-spreads of 80 bp or more, did not pass its test and would not pay a new maker anyway.

| Hypothesis | Decision | Development | Validation | November | Holdout pairs, Aug–Nov |
|---|---|---|---|---|---|
| H-001: realized spread at 60 s above the fee (θ = RS̄ − fee, median pair) | rejected 2026-11-23 | −9.63 bp | −11.09 bp | −9.12 bp | −9.27 bp |
| H-002: most impact after 1 s (median S = share within 1 s; H-002 needs < 0.5) | rejected 2026-11-23 | 0.867 | 0.758 | 0.849 | 0.800 |
| H-003: θ above 0 on trades at quoted half-spreads ≥ 80 bp (median pair) | rejected 2026-12-02 | +35.8 bp (exploration, Aug–Oct) | | +29.4 bp [−7.3, +40.1] | +41.8 bp [+13.4, +89.4] |

All [архив]; the decisions were taken on the registered periods, the other columns are estimates that
cannot change them (hypothesis files: [H-001](../hypotheses/H-001-maker-realized-spread.md),
[H-002](../hypotheses/H-002-latency-share-of-impact.md),
[H-003](../hypotheses/H-003-wide-spread-realized-spread.md)).

## H-001: the traded liquidity does not earn the fee

Rejected on the development period (2 of 24 pairs reject after Benjamini–Hochberg; 12 were needed).
The median pair's realized spread at 60 s is about 0 before fees, so θ sits near −10 bp in every
period and on the holdout pairs: 1 of 24 pairs rejects in November, 1 of 12 on the holdout pairs.
The registered day bootstrap was later found too liberal (stage 3); that favours acceptance, so the
rejection stands.

## H-002: impact arrives within a second

Rejected on the development period: the cross-pair median share of the 300 s impact already in the
price at 1 s is 0.867 (95% interval [0.724, 0.939]); 0.758 in validation, 0.849 in November and 0.800
on the holdout pairs. About 70% arrives within the first 100 ms batch. A participant reacting from
the owner's network (round trip about 264 ms to Gate's API in AWS ap-northeast-1, stage 2 step 6) acts
when most of the impact is in the price; no forward recorder was built.

## H-003: wide spreads, a small paid niche

Registered on 2026-11-24 from an exploration of August–October in which only the widest bucket of
quoted half-spreads, q ≥ 80 bp, had a positive median θ. Test, November 2026:

- 15 of 24 pairs counted; median θ +29.4 bp, 95% interval [−7.3, +40.1]: **rejected** (the lower end
  must be above 0). 11 of the 15 counted pairs are positive.
- The eligible flow fell to 8,806 USDT a day over all pairs (about 32,000 in the exploration). θ times
  each pair's eligible value, summed over the counted pairs: −7.3 USDT a day.
- Thresholds of 40 and 120 bp were reported, not tested: +12.5 bp [−12.2, +32.5] and +64.7 bp [+9.1,
  +103.3]. A threshold chosen after the test decides nothing.

Holdout pairs, 2026-08-01 – 2026-11-30, opened once after the decision: 10 of 12 counted, median θ
+41.8 bp [+13.4, +89.4], 9 of 10 positive, +21.7 USDT a day summed over 22,491 USDT of eligible flow
a day.

Reading. Three looks (the exploration, November, and pairs never used before) put the median pair's
θ at +29 to +42 bp at these spreads; the test
missed it because its power was about 45% for an effect of this size, which the lab had measured
before November was opened. Even taken at face value the niche is worth tens of USDT a day over all
pairs. And the queue-aware simulator (stage 3, step 6) gives a new maker who joins the queue at these
spreads −8 to −24 bp per fill on the same trades: the payment goes to the liquidity already resting
there, not to a newcomer at VIP 0.

## What follows

- For a new passive maker at VIP 0 the U-001 spot pairs hold no edge, which stages 3 and 4 reached by
  other routes (round trips in the simulator; USDT-M perpetuals).
- What could change it is outside the archive: a lower fee tier or rebates, queue priority, or
  latency close to the matching engine. Each would need its own hypothesis and, for anything traded,
  the owner's written permission for that stage.
- The wide-spread finding is the only positive one in the spot track and is reported as a candidate,
  not a result: on new pairs and months, does liquidity resting at q ≥ 80 bp keep earning, and can an
  order placed when the spread opens (rather than one joining an existing queue) share in it?
