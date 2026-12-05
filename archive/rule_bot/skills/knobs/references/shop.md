# Shop knobs

Paths relative to `src/balatro_bot/`.

## Budget: `domain/policy/shop_evaluator.py` → `compute_budget`

Two aggression dials: `scoring_aggression` (jokers, consumables, Celestial/Buffoon packs, Campfire feed, Dagger feed) and `speculative_aggression` (rerolls, vouchers, Arcana/Spectral/Standard packs, leave-shop value). `rounds_est = max(1, (8 - ante) * 3)`.

| Phase | Antes | `reserve` | `scoring_agg` | `speculative_agg` |
|---|---|---|---|---|
| BUILD | ≤2 | 0 | 1.0 | 0.3 |
| BUILD | 3 | 15 | 0.8 | 0.5 |
| FLEX | 4-5 | 10 | 0.7 | 0.7 |
| SPEND | 6+ | 5 | 1.0 | 1.0 |

| Override | Value | Effect |
|---|---|---|
| Thin roster (`joker_count < 3`) | `slot_aggression = 1.0 - joker_count * 0.15` | `scoring_agg = max(scoring_agg, slot_aggression)`; `reserve = min(reserve, 5)` |
| Thin roster cap | 0.85 | Ante ≤2 with chips AND (mult or xmult) owned: slot aggression capped |
| `spend_ceiling` | `max(money // 2, money - reserve)` | Per-item ceiling; bypassed by value gates below |
| No jokers | ceiling = money, reserve 0, `scoring_agg` 1.0 | Must buy something |
| `interest_cap_per_round` | 5 / 10 (Seed Money) / 20 (Money Tree) | $ interest per round cap used by opp cost |
| `reroll_cost`, `reroll_cap` | 5,3 / 3,5 (Reroll Surplus) / 1,8 (Reroll Glut) | Cost and max rerolls per shop |
| `shop_slot_bonus` | 0 / 1 (Overstock) / 2 (Overstock Plus) | Scales reroll value |
| Clearance Sale / Liquidation | `scoring_agg × 1.1` / `× 1.2` (cap 1.0) | Cheaper items |

## Opportunity cost: `_money_opportunity_cost`

`lost_interest_per_round × min(rounds_est, 3 + joker_count * 4) × max(0.2, 1 - category_aggression)`. Interest = `min(money // 5, cap)`. The 0.2 floor keeps full-aggression buys from being free; the `3 + 4·jokers` horizon stops ante-1 opp cost from blocking every joker.

## Candidate plans: producers over the shop view (net_value; highest wins, see exploration.md)

`ShopEvaluator._view` builds one `ShopView` per tick; each producer in `_PRODUCERS` turns it into plans (`ActionPlan.kind` names the producer). Ties go to the earlier producer. A new shop behaviour = a new producer plus its entry in `_PRODUCERS`. `ShopEvaluator.ranked_plans(state)` lists every plan best first, with no side effects (tests use it).

| Plan (producer, kind) | net_value / gate | Knobs |
|---|---|---|
| Leave shop (`_leave_plans`, leave) | `0.5 * max(0, 1 - speculative_agg)` | 0.5 base |
| Buy joker, slot open (`_joker_plans`, joker) | `shop_value * scoring_agg - opp_cost`; offered if `cost <= spend_ceiling or is_negative or shop_value >= 8.0` | 8.0 override |
| Negative joker floor | `shop_value = max(shop_value, 10.0)` | 10.0 |
| Riff-Raff owned, ≤2 free slots, not Negative | `shop_value *= 0.5` | 0.5 |
| Sell-weakest-then-buy, slots full (`_swap_plan`, swap) | `(shop_value_post - sold.ev_delta) * scoring_agg * 0.7 - opp_cost`, must be > 0; one committed SellJoker+BuyCard plan; only the single weakest eligible joker; buyer re-scored against post-sell roster | 0.7 haircut; skips Polychrome and `SELL_PROTECTED` |
| Dagger fodder reorder (`_roster_order_plans`, dagger_feed) | `fodder_mult * scoring_agg`; fodder = `sell_value * 2.0`, eligible if `ev_delta < 1.0` | one plan max |
| Scoring reorder (`_roster_order_plans`, reorder) | 2.0 | skipped while a Dagger+fodder pair exists |
| Buy consumable (`_consumable_plans`, consumable) | `value * scoring_agg - opp_cost`; gate `cost <= ceiling or value >= 4.0` | 4.0 |
| Buy pack (`_pack_plans`, pack) | `value * pack_agg - opp_cost`; gate `value >= 6.0` | Celestial/Buffoon use scoring_agg, others speculative_agg |
| Buy voucher (`_voucher_plans`, voucher) | `value * speculative_agg - opp_cost`; gate `value >= 8.0` | 8.0 |
| Campfire feed (`_campfire_plans`, campfire) | `3.0 * scoring_agg` per candidate from `_campfire_sell_candidates` (off-strategy planets, unusable Hex, non-useful consumables) | 3.0 |
| Diet Cola sell (`_diet_cola_plans`, diet_cola) | 1.5, only if no shop joker scores ≥ 6.0 | 1.5, 6.0 |
| Reroll (`_reroll_plans`, reroll; reads the plans before it) | `base * (5 / reroll_cost) * (1 + 0.4 * shop_slot_bonus) * speculative_agg - opp_cost`; base 2.0 if slots open and best buy net < 3.0, else 0.5; requires `money - reroll_cost >= reserve` | 2.0 / 0.5 / 3.0 / 0.4 |
| Proactive sell dead joker (`_decay_sell_plans`, decay_sell) | `sell_value + 1.0` if `ev_delta <= 0.1` and: Popcorn ≤ +4 mult, Ramen < X1, Ice Cream 0 chips, Riff-Raff with full slots | 0.1, 4 |

`score_roster` gives each owned joker `ev_delta` = `joker_value` (used for weakest-sell, fodder, Invisible).

### Pack heuristics: `_score_pack`

`early = ante <= 2`.

| Pack | Value |
|---|---|
| Celestial | 9.0 with Constellation; else 3.0 early / 6.0 |
| Buffoon | 0.0 if slots full; else 2.5 early / 4.0 |
| Arcana | 1.5 early / 3.0 |
| Spectral | 2.0 at ante ≥3 / 0.3 |
| Standard | 1.0 |
| Red Card owned | Arcana/Spectral/Standard add `scaling.red_card_skip_value(ante)` = `max(1.0, 3.0 * (6 - ante) / 5.0)` for ante ≤5, else 1.0 |

### Vouchers: `_VOUCHER_ROI`, `_score_voucher`

Per-key base values in `_VOUCHER_ROI` (e.g. Grabber/Nacho Tong 12, Telescope 10, Paint Brush/Palette 8, Antimatter 7, Wasteful/Recyclomancy/Glow Up 6, Blank 0.5). Non-economy: `base * min(rounds_est / 10, 1.5)`. Seed Money `min(5 * rounds_est, 30)`, Money Tree `min(10 * rounds_est, 50)` (no rounds scaling). Tier-2 with prereq owned (`_VOUCHER_PREREQ`): ×1.3.

### Invisible Joker: `_invisible_plans` (kinds invisible_selldown, invisible_dupe; memory in `ShopEvaluator._remember_invisible`)

| Knob | Value |
|---|---|
| Hold before acting | 2 rounds after first seen |
| Dupe threshold (best `ev_delta`) | 3.0 at ante ≤3, else `3.0 + (ante - 3) * 1.5` |
| Boss guard | won't start selling down when boss is next |
| Sell Invisible (2 jokers left) | `best.ev_delta * 10` |
| Sell-down step (lowest ev, tiebreak highest sell) | `best.ev_delta * 5` |

### Sell protection: `scaling.py SELL_PROTECTED`

`ScalingProfile.protect_from_sell=True` entries plus Blueprint/Brainstorm. The swap path skips these. Set membership, not numeric: add `protect_from_sell=True` in `SCALING_REGISTRY` if the bot trades a scaling joker away for marginal upgrades.

## Joker value: `domain/policy/shop_valuation.py` → `joker_value` (~0-15 scale)

Pipeline: Layer 1 sim or utility base → riff-raff/scaling-floor/pivot-floor/Madness-fodder/deck-composition adjustments → Layer 2 `_synergy_multiplier` → Layer 3 `_context_scale` → Layer 4 boss (valuation-sim.md) → `+ _edition_bonus`.

### Layer 1: sim → base_value

| Knob | Value | Controls |
|---|---|---|
| `SIM_COEFF_XMULT` | 5.0 | `base = log2(1 + raw_delta) * coeff` for xmult jokers |
| `SIM_COEFF_MULT` / `SIM_COEFF_CHIPS` / `SIM_COEFF_DEFAULT` | 3.0 / 3.0 / 3.0 | Same for mult / chips / uncategorized (`_sim_coefficient`, `JOKER_SCORE_CATEGORY`) |
| Sim hand mix | `{"Pair": 1.0, "High Card": 0.5}` + top-5 `preferred_hands` normalized to +1.0 | What hands the sim values against |
| Flower Pot proc rate | 0.30, 0.70 with Smeared | `raw_delta *=` |
| Acrobat | 0.45 | finisher-only discount |
| Card Sharp | 0.65 | repeat-hand discount |
| Mystic Summit | 0.45 | sim forces `discards_left=0`, then this proc-rate factor; raise if it ranks too low |
| `_MC_FULL_SAMPLES` / `_MC_AGNOSTIC_SAMPLES` | 32 / 1 | Deck-sampled hands per candidate; `_CARD_AGNOSTIC` keys use 1 |
| `_MC_DEFAULT_SAMPLES` | 16 | `SimContext.monte_carlo_samples` when `_STOCHASTIC_KEYS` involved |
| `BALATRO_MC_VALUATION=0` | env | Disables deck sampling (A/B); then `_rank_density_factor` (cap 2.0) applies |
| `_dynamic_power` | `xm * 5.0`, `m / 5.0`, `c / 50.0` (max of) | Scaling-joker projected floor conversion (X2 → 10, +30 → 6, +100 → 2) |
| `PIVOT_FLOOR_A1` / `PIVOT_FLOOR_DECAY` / `PIVOT_FLOOR_THRESHOLD` | 2.5 / 0.5 / 2.5 | Floor for unaligned Duo/Trio/Family/Order/Tribe: `max(0, 2.5 - (ante-1)*0.5)` when base < 2.5 |
| Madness fodder | `+2.0 / max(1, owned - 1)` | Non-Madness candidate with Madness owned and a free slot |
| Riff-Raff | 0.0 (≤1 free slot) / 0.5 (2) / 2.0 ante ≤3, 1.0 later | Overrides base |
| `_BLACKLISTED_JOKERS` | Superposition → 0.1 | Hard blacklist |

Enhancement jokers in the sim:

| Knob | Value | Controls |
|---|---|---|
| `_DECK_DENSITY_XMULT_EXTRA` | Steel Joker (STEEL, +X0.2), Glass (GLASS, +X0.75) | Projected xmult `1 + per * count * realization` written into candidate text |
| `_DECK_DENSITY_REALIZATION` | Steel 1.0, Glass 0.3 | Fraction of enhanced cards that realize |
| `_ENH_RELEVANCE` | Lucky Cat → LUCKY, Glass → GLASS | Guaranteed one enhanced scoring slot when present in deck |
| `_SCORING_ENH_PRIORITY` | GLASS, LUCKY, MULT, BONUS, STONE, GOLD | Fill order for density-planned enhancements (`_plan_enhancements`) |

`_deck_composition_adjustment` (what the sim can't express):

| Joker | Rule |
|---|---|
| Drivers License | ×0.1 at <12 enhanced, ×0.5 at 12-15, full at ≥16 (`DeckProfile.has_drivers_license_threshold` = 16) |
| Blackboard | S+C count ≥40 ×4.0, ≥34 ×3.0, ≥30 ×2.0, ≥26 ×1.0, else ×0.4 |

### Utility fallback: `UTILITY_VALUE`

Flat base for non-scoring jokers that have no ROI valuator (skipped when `utility_value.UTILITY_ROI_VALUATORS` has the key). Chicot 4.0, Mr Bones 3.5, Four Fingers/Smeared 2.5, Shortcut/Splash/Pareidolia 2.0, Oops/Hack/Dusk/Selzer 1.5, Riff-Raff/Hanging Chad/Sock and Buskin/Luchador/Invisible 1.0, Diet Cola/Burglar/Ring Master 0.5, Superposition 0.0.

`_utility_synergy_bonus` (additive): Four Fingers +2.0 (Flush or Straight affinity), Smeared +3.0 (Flush), Shortcut +2.0 (Straight), Pareidolia +2.0 per owned face joker, 8 Ball +2.0 (rank-8 affinity), `_PROBABILITY_JOKERS` +1.5 per partner and +1.0 with Oops, Space +1.0 (any top hand), Merry Andy +2.0 per discard scaler, Marble +2.0 with Stone, Splash +1.5 per Hiker/Selzer/Hanging Chad.

### Layer 2: `_synergy_multiplier`

| Knob | Value |
|---|---|
| `AMPLIFICATION_PAIRS` (scaling.py) | Pareidolia × face jokers 2.5; Smeared × suit jokers, Four Fingers × Order/Tribe/etc., Shortcut × straight jokers, Splash × per-card jokers, Oops × probability jokers 1.5; Ride the Bus × Even/Odd/Hack/Fibonacci/Wee 1.3. Bidirectional |
| Copier candidate (Blueprint/Brainstorm) | `_copier_base_value(ante)` (0.9 ante ≤2, 1.0 ante 3, 1.15 ante 4-5, 1.25 later) `+ _copier_amplification(best target)` = `min(0.5, value / 10)` |
| Copy target with copier owned | `1 + _copier_amplification(cand - current_best)` only if the candidate beats the current best target |
| `_CONDITIONAL_XMULT_DISCOUNT` | 0.5 on conditional xmult targets in `copy_target_score` (roster_order.py); flat mult target = mult / 10 xmult-equivalent |
| Baseball Card candidate | `1 + uncommon_count * 0.3` |
| Uncommon candidate with Baseball owned | ×1.4 |
| Hand-type allies | `1 + allies * 0.15` |
| Rank allies | `1 + rank_allies * 0.12` |
| Suit allies | `1 + suit_allies * 0.15` |
| Strategy alignment | hand `1 + min(0.5, aff/10)`, rank `1 + min(0.4, aff/10)`, suit `1 + min(0.4, aff/10)` |
| Archetype coherence | `1 + strength * 0.15` per active archetype containing the candidate |

### Layer 3: `_context_scale`

| Knob | Value |
|---|---|
| Xmult, ante ≤3 | ×1.15 |
| Xmult, ante ≥4 | `min(1 + (ante-3) * 0.4, 2.6)` |
| Fresh scaling xmult gate | `SCALING_XMULT_KEYS` with live anchor < X1.5 get no late boost (×1.0) |
| Non-xmult category, ante ≥4 | `max(1 - (ante-3) * 0.1, 0.6)` |
| Diminishing returns | `1 / (1 + same_count * 0.25)` |
| Cross-category saturation | chips+mult+xmult all owned ×0.4; 2 covered and candidate in one ×0.6; candidate completes trio ×0.9 |

When the value map disagrees with intuition, the saturation ×0.4 is the usual cause: correct in aggregate, confusing per number.

### Editions: `_edition_bonus` (additive)

Polychrome 4.0, Holo/Holographic 1.5, Foil 0.5. Negative is slot logic (Negative floor 10.0 here and `_NEGATIVE_MIN_SCORE` in packs).

## Utility ROI: `domain/policy/utility_value.py`

ROI jokers return expected net dollars; `dollars_to_value = dollars * DOLLARS_PER_VALUE_UNIT * ECO_ANTE_DECAY[ante]`, after `_apply_eco_gate`. Fills `base_value` before the `UTILITY_VALUE` fallback.

| Knob | Value | Controls |
|---|---|---|
| `DOLLARS_PER_VALUE_UNIT` | 0.15 | Master $→value rate; lower ranks utility below scorers |
| `ECO_ANTE_DECAY` | 1:1.0, 2:1.0, 3:0.9, 4:0.6, 5:0.35, 6:0.2, 7:0.1, 8:0.05 | Late-ante eco falloff, applied to every valuator |
| `HANDS_PER_ROUND` | 3.5 | Per-hand conditional triggers |
| `SCORED_CARDS_PER_HAND` | 3.0 | Blended scoring cards per play |
| `HAND_SIZE_DEFAULT` | 8 | Held-card valuators (Reserved Parking, Midas) |
| `DISCARDS_PER_ROUND` / `AVG_DISCARDS_USED` | 3 / 1.5 | Delayed Gratification, Faceless |
| `AVG_CARDS_DISCARDED` | 6.0 | Mail-In Rebate |
| `rounds_remaining` | `max(1, (8 - ante) * 3)` | Matches `compute_budget` |
| `_TAROT_DOLLARS` / `_PLANET_DOLLARS` / `_SPECTRAL_DOLLARS` / `_COMMON_JOKER_DOLLARS` | 2.5 / 3.0 / 4.5 / 4.0 | Dollar worth of generated items |
| `ECO_JOKERS`, `UNCONDITIONAL_SCORERS`, `SCORING_AGNOSTIC` | sets | Eco gate membership |
| `ECO_UNLOCK_FLOOR` | 1:0, 2:1, 3:1, 4:2, 5:2, 6:2, 7:3, 8:3 | Real scorers needed before a 2nd+ eco joker is undeflated |
| `ECO_OVERSTACK_PENALTY` | 0.25 | Multiplier on a gated eco buy (never on retention) |

Per-joker valuators (`_<joker>_dollars`, registered in `UTILITY_ROI_VALUATORS`): the dials are each one's `per_round` and `decay` dict.

| Shape | Jokers | Curve |
|---|---|---|
| Enabler | Juggler (`per_round` 3.0 five-card top hand / 1.5 3oK / 0.3, +1.0 with Baron), Drunkard (2.5 / 1.2 / 0.3) | `{1:1.0, 2:1.0, 3:0.7, 4:0.5, 5:0.3}`, else 0.15 |
| Troubadour | `per_round` 5.0 five-card top hand / 2.5 3oK; 0 for Pair/HC | `{1:1.0, 2:1.0, 3:1.0, 4:0.9, 5:0.7}`, else 0.4 |
| Merry Andy | `3.0 * discard_scalers - 2.5 * hand_scalers` | `{1:1.0, 2:1.0, 3:0.9, 4:0.7, 5:0.4}`, else 0.15 |
| Income (Golden, Business, Rocket, ...) | no per-joker decay | `rounds_remaining` × `ECO_ANTE_DECAY` |

Gating: Troubadour returns 0 unless ≥2 on-strategy scorers or one godlike scorer (xmult with Foil/Holo/Polychrome), via `_count_on_strategy_scorers`.

After tuning a valuator, check the value map (`batch_value_maps`, valuation-sim.md); re-push without a batch via `python -m balatro_bot.value_map --push --batch-id <id>`.
