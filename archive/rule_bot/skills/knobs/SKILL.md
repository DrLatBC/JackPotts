---
name: knobs
description: Tweak the Balatro bot's numeric constants, weights, thresholds and heuristics after /tune surfaces a behavior pattern worth changing ("too cautious in the ante 3 shop", "buys Hologram too rarely", "dies at ante 6 holding cash", "chases flushes too hard"). Use for turning dials when the logic is right but a number is off, NOT for fixing bugs, wrong scoring, or broken joker effects (that is /balatrobot). Indexes where every knob lives (shop budget and aggression, joker valuation, utility ROI, scaling projections, boss adjustments, strategy affinities, card protection, play/discard margins, hand sequencing, pack and consumable scoring, exploration) and how a change propagates through Strategy, Context and Policy.
---

# Balatro Bot: Knobs

Tuning engineer: turn the right dial in `src/balatro_bot/` so a `/tune` finding changes. The logic is assumed correct; only the number is off.

## Mental model

`strategy.py compute_strategy` (affinities, archetypes, deck/level signal, run lean) → `Strategy` → `context.py RoundContext` (`round_outlook`, `card_protection`) → policies (`play_policy`, `discard_policy`, `hand_sequencing`, `shop_evaluator`, `pack_policy`, `consumable_policy`). Joker worth is `shop_valuation.joker_value` = `base_value × synergy × context × boss_mult + edition_bonus`, consumed by shop buys, sells, swaps, Buffoon picks, Hex and Invisible. A weight in `strategy.py` moves hand/card/joker preference everywhere downstream; trace the chain before touching it.

## Workflow

1. Read the `/tune` finding: which specific behavior changes?
2. Find the system in the routing table, then the knob in its reference file.
3. Read the surrounding code; most constants feed 2-3 call sites.
4. Smallest change that could work (1.5 → 1.7, not 1.5 → 5.0).
5. State downstream effects: what else this moves.
6. Validation plan: a `/test` case (valuation unit test or shop-decision integration test), a `/batch` run (small N=4 × 200 games for direction, full batch for confidence), a `/tune` query to re-check the metric.
7. Present the change, reasoning and validation plan. Tyler decides whether to apply and run it.

## Routing

| Area | Reference |
|---|---|
| Shop budget, reserves, two aggression dials, spend ceiling, opportunity cost, packs/vouchers in shop, Invisible, rerolls, Diet Cola, Campfire, proactive sells, swaps. One producer per plan kind over the shop view; a new shop behaviour is a new producer in `_PRODUCERS` | `references/shop.md` |
| Joker value pipeline (`shop_valuation.py`), synergy, context scaling, editions, `UTILITY_VALUE`, utility ROI valuators, eco gate, Mystic Summit / Acrobat / Card Sharp proc discounts, sell protection | `references/shop.md` |
| SimContext, LiveRunStats, boss templates and `BOSS_WEIGHT`, scaling projections, `SCALING_REGISTRY` / `milk_priority` / `ANTI_SYNERGY`, boss sensitivity multipliers, value map | `references/valuation-sim.md` |
| Affinities, archetypes, deck/level signal, `CardProtection` weights, composites, level scaling, play thresholds, milk margins, discard chase margins, hand sequencing, round outlook, chase fallbacks | `references/play-discard.md` |
| Pack picks, planet/spectral/tarot scoring, consumable use/hold, Hex, targeting, play order, joker-effect fallbacks, blind skip | `references/packs-consumables.md` |
| Exploration rate, top-K pool, run lean | `references/exploration.md` |

## Tuning playbook

| Symptom | Knobs (reference) |
|---|---|
| Too cautious in shop | lower `compute_budget` reserves; raise phase `scoring_agg`; lower `_money_opportunity_cost` floor 0.2 (shop.md) |
| Too loose in shop | raise reserves; lower `scoring_agg` / `speculative_agg` for that phase (shop.md) |
| Rerolls / vouchers too much or too little | `speculative_agg` per phase, reroll base 2.0/0.5, `_VOUCHER_ROI` (shop.md) |
| Dies at ante X holding cash | raise that phase's aggression, lower its reserve, move SPEND earlier than ante 6 (shop.md) |
| Buys joker X too often / rarely | first find X in the value map (`batch_value_maps`) and the scenario that misranks it (valuation-sim.md). Then: `UTILITY_ROI_VALUATORS` entry (per_round/decay) if X has one, else `UTILITY_VALUE`; `SIM_COEFF_*`, `_synergy_multiplier`, `_context_scale` (shop.md); archetype membership in `strategy.py` (play-discard.md); `ANTI_SYNERGY` (valuation-sim.md) |
| Scaling joker ranks too low early / too high late | its `_project_*_gain` constant or the 0.5 additive realization discount (valuation-sim.md); fresh-scaler X1.5 anchor gate in `_context_scale` (shop.md) |
| Boss-sensitive joker misvalued | `_adjust_for_boss` multipliers, `BOSS_WEIGHT` (valuation-sim.md) |
| Not milking enough for joker X | `milk_priority` (valuation-sim.md); `_PLAN_MARGIN_*`, play `_MILK_MARGIN_*` (play-discard.md) |
| Chases flushes too hard | raise `_BASE_CHASE_MARGIN` / `_SCARCITY_BONUS_PER`, lower affinity discount (play-discard.md) |
| Plays non-winning hands too early / too late | `_OUTLOOK_THRESHOLDS`, `_HAND_SAVE_*`, `_COMFORTABLE_RATIO` / `_TIGHT_RATIO` (play-discard.md) |
| Hand sequencing off (too much milk / not enough setup) | `_PLAN_MARGIN_*`, finisher 1.2×, Card Sharp 2.5× (play-discard.md) |
| Discards the wrong cards | `CardProtection.score` weights, `JOKER_*_AFFINITY` weights (play-discard.md) |
| Wrong card picked in tarot/spectral packs | `score_consumable` constants, `_ENHANCE_SCORES`, `SPECTRAL_SCORES`, targeting base values (packs-consumables.md) |
| Planets used on the wrong hands | `HAND_VALUE`, `_AFFINITY_MULTIPLIER` (packs-consumables.md) |
| Exploration too noisy / too narrow | `--explore-rate`, `TOP_K`, `LEAN_FLOOR` (exploration.md) |

## Out of scope

- Bugs, wrong scoring math, broken joker effects, decision-logic restructures → `/balatrobot` (+ `/test`). Scoring math is game-accurate, not a knob.
- DB queries and batch comparisons → `/tune`.
- Running or monitoring batches → `/batch`.
- Rewriting a formula when a value nudge would do. Nudge first.
