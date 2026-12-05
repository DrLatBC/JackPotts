# Packs / consumables knobs

Paths relative to `src/balatro_bot/`. Pack-buy heuristics (`_score_pack`) are in shop.md; this file covers what happens inside packs and with consumables.

## Pack picks: `domain/policy/pack_policy.py` (wrapped by `rules/packs.py`)

Planets (`score_planet_card`): `HAND_VALUE[hand] + affinity * _AFFINITY_MULTIPLIER`, Constellation floor, then `× _LEVEL_BONUS_BASE ** (level - 1)`.

| Knob | Value | Controls |
|---|---|---|
| `_BLACK_HOLE_PACK_PRIORITY` | 999.0 | Always first |
| `_AFFINITY_MULTIPLIER` | 10 | How much strategy overrides base hand value |
| `_CONSTELLATION_GUARANTEE` | 8.0 | Floor for off-strategy planets with Constellation |
| `_LEVEL_BONUS_BASE` | 1.2 | Compound bonus per existing level |
| `HAND_VALUE` | Two Pair 8, Pair 7, Full House/Flush/Straight 6, 3oK 5, High Card/4oK 4, Straight Flush/5oK/Flush House/Flush Five 2 | Base planet value |

Buffoon (`choose_from_buffoon_pack`): `joker_value` per card; Madness excluded onto a scaler roster; `check_anti_synergy` excluded; non-Negative excluded when slots full.

| Knob | Value |
|---|---|
| `_S_TIER_MIN_SCORE` | 10.0 floor for `shop.ALWAYS_BUY` (Cavendish, Stencil, Duo/Trio/Family/Order/Tribe, Gros Michel, Popcorn, Acrobat, Blackboard, Flower Pot, Madness) |
| `_NEGATIVE_MIN_SCORE` | 10.0 floor for Negative edition |

Spectrals (`SPECTRAL_SCORES` + `score_spectral_card` runtime conditions):

| Card | Base | Conditions / bonus |
|---|---|---|
| Ectoplasm | 4.5 | 0 at ante <3 or no editionless joker; `_ECTOPLASM_SCALING_BONUS` +1.5 with a scaling joker |
| Ankh | 4.0 | 0 with no jokers or full slots |
| Hex | 3.5 | replaced by `evaluate_hex` (below); 0 with no editionless joker |
| Wraith | 3.0 | 0 with full slots |
| Immolate | 2.5 | |
| Familiar / Grim / Incantation | 2.0 | `_FAMILIAR_FACE_BONUS` +1.5 (face_card archetype), `_GRIM_ACE_BONUS` +1.0 (ace affinity), `_INCANTATION_NUMBER_BONUS` +1.0 (any 2-9 affinity) |
| Deja Vu / Trance | 2.0 | |
| Cryptid | 1.5 | |
| Aura / Talisman / Medium | 1.0 | Aura `_AURA_EDITION_BONUS` +1.0 at ≥ `_AURA_MIN_UNEDITIONED` (3) uneditioned jokers |
| Sigil / Ouija | 0.0 | skip |

Tarot packs (`choose_from_tarot_pack`): `score_consumable` per card; targeting tarots dropped when `find_tarot_targets` finds nothing.

## Consumable value: `domain/policy/consumable_policy.py`

`score_consumable` is shared by shop buys, pack picks and use logic.

Planets:

| Knob | Value | Controls |
|---|---|---|
| `_BLACK_HOLE_VALUE` | 8.0 | Black Hole |
| `_PLANET_BASE_VALUE` | 5.0 | On-strategy planet: `5.0 + affinity` |
| `_CONSTELLATION_BONUS` | 2.0 | Added to every scored planet with Constellation |
| `_COMMON_HAND_FLOOR` / `_COMMON_HANDS` | 3.0 / Pair, Two Pair, 3oK, High Card | No-affinity floor |
| `_UNCOMMON_HAND_FLOOR` / `_UNCOMMON_HANDS` | 2.0 / Straight, Flush, Full House, 4oK | No-affinity floor |
| `_CONSTELLATION_ONLY_VALUE` | 3.0 | Exotic hand planet with Constellation; else 0 |

No-target tarots:

| Knob | Value |
|---|---|
| `_JUDGEMENT_VALUE` | 6.0 (0 with full joker slots) |
| `_HIGH_PRIESTESS_VALUE` | 5.0 |
| `_HERMIT_MONEY_CAP` / `_HERMIT_DIVISOR` | `min(money, 20) / 4.0` |
| `_EMPEROR_OPEN_VALUE` / `_EMPEROR_FULL_VALUE` | 3.0 / 1.0 by consumable slots |
| `_TEMPERANCE_CAP` / `_TEMPERANCE_DIVISOR` | `min(total joker sell, 20) / 4.0` |
| `_WHEEL_HIGH_VALUE` / `_WHEEL_LOW_VALUE` / `_WHEEL_MIN_ELIGIBLE` | 3.0 at ≥3 editionless jokers / 1.5 at 1-2 |
| `_FOOL_VALUE` | 1.5 (buy/pick; use is scored dynamically) |

Targeting tarots (`_score_targeting_tarot`, by effect type; `remaining_rounds = max(1, (_TOTAL_ANTES - ante) * _ROUNDS_PER_ANTE)` with 8 / 3):

| Effect | Value |
|---|---|
| clone (Death) | `_DEATH_VALUE` 4.0 |
| destroy (Hanged Man) | `_HANGED_MAN_EARLY` 3.0 at ante ≤ `_HANGED_MAN_ANTE_CUTOFF` (4), else `_HANGED_MAN_LATE` 2.0 |
| glass (Justice) | `_JUSTICE_VALUE` 4.5, +`_GLASS_JOKER_BONUS` 2.0 with Glass Joker |
| suit_convert | `2.0 + suit_affinity`; `_SUIT_CONVERT_NO_AFFINITY` 0.5 without |
| enhance | `_ENHANCE_SCORES` Lucky 3.5, Steel 3.0, Mult 2.5, Wild 2.5, Bonus 2.0, Gold 0.0 (unknown 2.0); synergy +`_LUCKY_CAT_BONUS` 2.0, +`_OOPS_BONUS` 1.5 (×1.3 with both), +`_STEEL_JOKER_BONUS` 2.0, +`_GLASS_JOKER_BONUS` 2.0, +`_GOLD_JOKER_BONUS` 2.0 (Golden Joker); ×`_EARLY_ANTE_ENHANCE_BONUS` 1.3 at ante ≤ `_EARLY_ANTE_CUTOFF` (3) |
| gold (Devil) | `remaining_rounds * _DEVIL_INCOME_PER_ROUND (3) / _DEVIL_DIVISOR (4.0)`, +2.0 with Golden Joker |
| stone (Tower) | `_STONE_WITH_JOKER` 3.0 / `_STONE_WITHOUT_JOKER` 1.0 |
| rank_up (Strength) | `_RANK_UP_VALUE` 1.0 |
| seal | Red 4.0 (×1.3 early); Gold `max(1.5, remaining_rounds * 3 / 8)`; Blue `2.0 + min(top_aff, 3) * 0.3`; Purple 2.0 |
| other | `_TARGETING_FALLBACK` 1.5 |

Hex (`evaluate_hex`):

| Knob | Value | Controls |
|---|---|---|
| `_HEX_SOLO_VALUE` | 3.5 | Only 1 joker owned (free Polychrome) |
| Scaling guard | 0 with ≥2 `SCALING_JOKERS` owned | Never destroy multiple scalers |
| `_HEX_MIN_BEST_VAL` | 5.0 | Best joker value needed |
| `_HEX_POLYCHROME_VALUE` / `_HEX_MARGIN` | 4.0 / 2.0 | Rest total must be ≤ 6.0 |
| `_HEX_BASE_SCORE` | 3.5 | `score = 3.5 + best / max(rest, 1)` |
| `_HEX_ANTE_PENALTIES` | 7: 0.4, 6: 0.5, 5: 0.75 | Late-game multiplier (highest matching ante) |
| `_HEX_MAX_SCORE` | 8.0 | Cap |

Use-now (`score_use_now`, `_score_targeting_use`) and hold (`score_hold`):

| Knob | Value | Controls |
|---|---|---|
| `_PLANET_USE_VALUE` | 10.0 | Planets used immediately |
| `_SAFE_SPECTRAL_USE_VALUE` | 5.0 | Safe spectral base use value |
| `_SUIT_CONVERT_IMPROVEMENT` | 1.2 | Suit convert must improve best hand 20% |
| `_DESPERATE_MIN_IMPROVEMENT` | 1.15 | Floor even when desperate |
| `_TACTICAL_USE_MULTIPLIER` | 3.0 | improvement × this = use value |
| `_GLASS_ANTE_THRESHOLDS` | early 1.0, mid 1.2, late 1.0 | Enhancement timing by ante band |
| `_GLASS_MULTIPLIER_FACE` / `_OTHER` | 1.8 / 1.6 | Glass score-boost estimate |
| `_WILD_STEEL_MULTIPLIER` / `_GENERIC_ENHANCE_MULTIPLIER` | 1.5 / 1.2 | Other enhancement estimates |
| `_HOLD_SUIT_CONVERT_WITH_DISCARDS` / `_NO_DISCARDS` | 2.0 / 0.5 | Hold value |
| `_HOLD_ENHANCE_EARLY` / `_MID` / `_LATE` | 1.0 / 2.0 / 3.0 | Hold value by ante (≤3 / 4-5 / 6+) |
| `_HOLD_GOLD` | 2.0 | Hold Gold until winning |
| `_HOLD_SLOT_PRESSURE` | 2.0 | Penalty when consumable slots full |

## Targeting: `domain/policy/targeting.py`

`find_tarot_targets(effect_type, ...)` returns `(targets, base_value)`: gold 4.0, glass 4.0, clone 3.5, enhance 3.0, rank_up 2.0, deck_enhance 2.0, seal 2.0, suit_convert `2.0 + suit_affinity` (none without affinity), stone 1.5, clone_deck 1.5, destroy 1.0, edition 1.0.

`find_destroy_targets` (unenhanced cards only): score = rank affinity, +3.0 on-suit / −2.0 off-suit in suit builds; lowest destroyed first.

`find_clone_targets`: score = `rank_value` + bonuses; best is cloned onto worst, only if best − worst ≥ 4.

| Enhancement | Bonus | Edition / seal | Bonus |
|---|---|---|---|
| Steel | +15 | Polychrome | +20 |
| Glass | +10 | Holographic | +10 |
| Mult / Lucky | +5 | Foil | +5 |
| Wild | +4 | Any seal | +8 |
| Bonus | +3 | Suit affinity | ×3 |
| Gold | +2 | Rank affinity | ×2 |

## Play order: `domain/scoring/play_order.py` → `sort_play_order`

No knobs: the kernel scores every order of the scoring cards when the order can matter (Hanging Chad, Photograph, or a card that multiplies mult next to one that adds it) and plays the highest, hand order on ties. Non-scoring cards keep their places. A wrong order means a wrong score in `kernel/core/src/jokers.rs` / `lineup.rs`, not a dial.

## Joker-effect fallbacks (used when ability/effect text can't be read)

Estimates, not game truth; tune when one joker's valuation is off. They live in the compiled kernel (`kernel/core/src/jokers.rs`; rebuild after a change, between batches).

`TABLE` (the second number in each row is the fallback); Greedy / Lusty / Wrathful / Gluttonous are in `card_effect`:

| Joker | Fallback |
|---|---|
| Joker / Gros Michel | 4 / 15 mult |
| Popcorn / Ice Cream / Cavendish | 12 mult / 60 chips / X3.0 |
| Jolly / Zany / Mad / Crazy / Droll | 8 / 12 / 10 / 12 / 10 mult |
| Sly / Wily / Clever / Devious / Crafty | 50 / 100 / 80 / 100 / 80 chips |
| Duo / Trio / Family / Order / Tribe | X2 / X3 / X4 / X3 / X2 |
| Greedy / Lusty / Wrathful / Gluttonous | 3 mult each |
| Ceremonial / Red Card / Fortune Teller / Flash / Erosion | 10 / 6 / 3 / 6 / 8 mult |
| Stone / Castle | 25 / 15 chips |
| Constellation / Madness / Hologram | X1.3 / X2.0 / X1.5 |
| Campfire / Hit the Road / Glass / Throwback / Caino | X1.5 / X1.5 / X1.5 / X1.5 / X2.0 |

`joker_effect` match arms:

| Joker | Fallback |
|---|---|
| `j_half` | size 3, +20 mult |
| `j_mystic_summit` | `d_remaining` 0, +15 mult |
| `j_loyalty_card` | X4 when firing; X1.5 when `loyalty_remaining` unknown |
| `j_misprint` | expected-value path: `lo + (hi - lo) * min(hands_left / 4, 1.0) * 0.5` (range 0-23) |
| `j_banner` | 30 chips per discard left |
| `j_ride_the_bus` / `j_runner` / `j_square` / `j_trousers` | 5 mult / 30 chips (+15) / 20 chips (+4) / 6 mult (+2) |

`card_effect`: Scholar 20 chips + 4 mult on Aces (ability fallback).

## Blind skip: `domain/policy/blind_policy.py`

Stub: `choose_skip_for_tag` always returns False, so there are no skip knobs. Tag values, boss difficulty, Red Card skip scaling and economy break-evens will live here once the logic exists; implementing it is `/balatrobot` work, tuning comes after.
