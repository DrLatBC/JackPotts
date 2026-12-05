# Valuation sim knobs

Paths relative to `src/balatro_bot/`.

## SimContext: `domain/policy/sim_context.py`

Frozen bundle threaded through `joker_value` → `_scoring_delta` → `_synthetic_hand`.

| Knob | Value | Controls |
|---|---|---|
| `LiveRunStats.avg_discards_per_round` | 1.5 | Fallback until `bot.py` supplies observed averages; drives Yorick and discard-trigger additive projections |
| `LiveRunStats.avg_sells_per_ante` | 1.5 | Campfire projection |
| `LiveRunStats.avg_plays_per_round` | 2.5 | Populated by `bot.py`; no projection reads it (projections use 3 hands/blind) |
| `LifetimeState.yorick_cards_to_proc` | 23 | Fresh Yorick distance to next X1.0 proc |
| `LifetimeState.xmult_anchors` | by joker key | Owned xmult scalers' current xmult (from `live_values`); `xmult_anchor(key)` reads X1.0 when not owned. Filled for every owned joker whose `ScalingProfile` is xmult, so a new scaling xmult joker needs only its profile and a `_XMULT_PROJECTORS` entry |
| `_BOSS_TEMPLATES` | 13 bosses | Plant, Needle (`hands_delta` -3), Hook (`discards_delta` -2), Manacle, Pillar, Arm, Flint, Eye, Mouth, Head/Club/Window (`scoring_suit` H/C/D), Goad (`debuffs_suit` S) |
| `BOSS_WEIGHT` | Plant 0.14, Hook 0.14, Needle 0.12, Manacle 0.10, Pillar/Arm/Eye 0.08, Mouth 0.06, Head/Club/Window/Goad 0.05 | Shop-phase boss blend; sums to 1.0, any remainder counts as a no-effect boss. Tune against `/tune` boss-reached frequencies |
| `SimContext.monte_carlo_samples` | set by caller | `_MC_DEFAULT_SAMPLES` (16) when a stochastic joker is involved, else 0 |

## Scaling projection: `domain/policy/scaling_projection.py`

`project_end_state(ctx)` gives each scaling joker's end-of-run value = live anchor + projected gain; `joker_value` floors `base_value` at `_dynamic_power(project_end_state(ctx))`. The gain per trigger (`gain_per`) and the chip/mult trigger rate (`trigger_rate`) live on the joker's `ScalingProfile`; the projection holds only the event-count models and realization discounts. Runway helpers: `_blinds_remaining = 3 * (9 - ante)`, `_ante_remaining = 9 - ante`, `_hands_remaining = 3 * blinds`.

| Knob | Value | Controls |
|---|---|---|
| `SCALING_XMULT_KEYS` | keys of `_XMULT_PROJECTORS` (12) | Gates the late-ante boost in `_context_scale`; `_CARD_AGNOSTIC` sampling |
| Additive realization discount | `gain * 0.5` in `_additive_total` | Halves projected chip/mult gain for mid-run sell risk |
| `ScalingProfile.trigger_rate` (`scaling.py`) | Green Joker 1.0, Supernova 1.0, Ride the Bus 0.6, Square 0.3, Runner 0.15, Trousers 0.25, Hiker 5.0 (per card), Wee 0.2, Castle 0.5 | Per-hand trigger rate (discard-triggered ones use `rounds × avg_discards_per_round`); 0 = not projected |

Xmult projectors (gain over the anchor; the leading constant is the profile's `gain_per`, Hit the Road's 0.15 is `_HIT_THE_ROAD_AVG_GAIN`):

| Function | Formula / constants |
|---|---|
| `_project_madness_gain` | `0.5 * blinds * 0.5` (joker-destroy discount) |
| `_project_throwback_gain` | `2.0 * 0.25 * ante_remaining / 8` (~2 skips/run) |
| `_project_caino_gain` | `0.5 * ante_remaining / 8` |
| `_project_hologram_gain` | `0.25 * rate * ante_remaining / 8`; rate 2.0 with Marble/DNA, else 0.5 |
| `_project_obelisk_gain` | `0.2 * 0.5 * blinds` (0.5 non-favorite hands/blind) |
| `_project_vampire_gain` | `0.1 * min(enh_density * 5 * 3 * blinds * 0.3, 10)` (cap +X1.0) |
| `_project_yorick_gain` | procs from `avg_discards_per_round * rounds` vs `yorick_cards_to_proc`, then every 23 |
| `_project_campfire_gain` | `0.25 * (avg_sells * 0.5 + min(ante_remaining, 2) * avg_sells * 0.3)` |
| `_project_constellation_gain` | `0.1 * max(0, 10 - planets_used) * ante_remaining / 8 * 0.7` |
| `_project_hit_the_road_gain` | flat 0.15 (per-scoring-hand average; resets each round) |
| `_project_lucky_cat_gain` | `0.25 * min(lucky_density * 5 * 3 * blinds * 0.2, 8)` |
| `_project_glass_gain` | `0.75 * min(glass_density * 5 * 3 * blinds * 0.25, 4)` |

Intuition: a scaling xmult joker ranking too low at ante 3-4 means its projection is too pessimistic (raise the constant or the realization factor). Too high at ante 7+ means the anchor already carries it and the projection double-counts.

## Scaling registry: `scaling.py`

`SCALING_REGISTRY` → `ScalingProfile(trigger, gain_type, gain_per, protect_from_sell, milk_priority, notes, trigger_rate=)`. `gain_per` is the game's gain per trigger (`config.extra` in `game.lua`). Derived sets: `PLAY_SCALERS`, `DISCARD_SCALERS` (both need `milk_priority > 0`), `SELL_PROTECTED`, `DECAY_JOKERS`, `ANTI_MILK`.

`milk_priority` (how hard hand sequencing milks junk hands to feed the joker):

| Priority | Jokers |
|---|---|
| 3 aggressive | Green Joker, Ride the Bus, Hit the Road, Campfire, Constellation, Card Sharp |
| 2 when safe | Supernova, Square, Runner, Hiker, Sixth Sense, Castle, Yorick, Red Card, Acrobat, Dusk |
| 1 opportunistic | Trousers, Obelisk, Wee, Vampire, Space, 8 Ball, Seance, To Do List, Midas Mask, DNA, Burnt, Trading, Flash, Fortune Teller, Mystic Summit, Banner |
| 0 never milk | Glass, Selzer, Hologram, Lucky Cat, Caino, Madness, Throwback, Ceremonial, Ice Cream, Ramen, Popcorn, Gros Michel |

`ANTI_SYNERGY`: hard buy blocks, checked by `check_anti_synergy` in the shop and Buffoon picks (e.g. Banner ↔ Mystic Summit/discard scalers, Stencil ↔ Abstract/Riff-Raff, Vampire → Glass/Lucky Cat, Oops ↔ Glass/Cavendish/Gros Michel, Obelisk ↔ Supernova, Ceremonial → Madness). Add or remove entries to change blocking.

`red_card_skip_value(ante)`: `max(1.0, 3.0 * (6 - ante) / 5.0)` for ante ≤5, else 1.0 (pack heuristic bonus, see shop.md).

## Boss adjustment: `domain/policy/boss_adjustment.py`

Layer 4 multiplier on `joker_value`. `boss_multiplier(key, boss)` when a templated boss is active; otherwise `shop_blended_multiplier(key)` weights `_adjust_for_boss` by `BOSS_WEIGHT`, so these penalties also shade shop values in proportion to each boss's weight.

| Group | Boss trigger | Multiplier |
|---|---|---|
| `_FACE_DEPENDENT` (Photograph, Triboulet, Smiley, Scary Face, Sock and Buskin, Pareidolia, Reserved Parking, Business, Faceless, Midas Mask) | Plant | 0.05 (returns immediately) |
| `_SINGLE_HAND_BURST` (Acrobat, Card Sharp, Mr Bones, Chicot, Dusk) | Needle (`hands_delta <= -2`) | 1.4 |
| `_PER_HAND_SCALERS` (Green Joker, Ride the Bus, Obelisk, Supernova, Space, Constellation) | Needle | 0.6 |
| `_DISCARD_SCALERS` (Yorick, Castle, Green Joker, Hit the Road, Mail, Trading, Faceless) | Hook | 1.3 |
| `_HELD_PHASE` (Baron, Shoot the Moon, Raised Fist, Mime, Blackboard, Reserved Parking) | Manacle | 0.75 |
| `_ENHANCEMENT_PER_CARD` (Steel Joker, Glass, Lucky Cat) | Pillar | 0.8 |
| `_PLANET_RELIANT` (Space, Burnt, Satellite, Astronomer) | Arm | 0.8 |
| `_HAND_TYPE_LOCKED` (Duo, Trio, Family, Order, Tribe, Seeing Double) | Eye / Mouth | 0.75 |
| `_SUIT_OF` suit jokers | Head/Club/Window scoring suit | 1.2 match / 0.5 mismatch |
| `_SUIT_OF` suit jokers | Goad debuffed suit | 0.3 on match |

Jokers in no group get 1.0. Non-templated bosses (Verdant Leaf, Cerulean Bell, ...) fall back to the shop blend in-round.

## Value map: `value_map.py` + dashboard

Check the current snapshot before turning a joker-valuation knob: the dashboard DB's `batch_value_maps` table (one row per batch: `scenarios`, `rows` JSONB; query it as /tune does), so deltas diff across batches. Rows: every joker. Columns: `<archetype>_a<ante>` for 13 `ARCHETYPES` rosters (`empty`, `chip_1j`, `chip_mult_2j`, `triple_3j`, `pair_2j`, `pair_3j`, `pair_full_5j`, `flush_3j`, `flush_5j`, `flush_scorers_5j`, `straight_3j`, `face_3j`, `face_5j`) × `ANTES` 1-8.

CLI (from `src/`): `python -m balatro_bot.value_map --push --batch-id <id>` re-pushes after edits (needs `JACKPOTTS_URL`/`KEY`); `--out <path>` writes JSON; no flags prints JSON.

| Scale anchor | Meaning |
|---|---|
| 15-20 | Ceiling: premium xmult with edition, open slot |
| 10-15 | Strong on-strategy buy |
| 5-10 | Solid open-slot enabler |
| 2-5 | Situational / marginal |
| 0-2 | Skip / anti-synergy |

| Finding | Where to look |
|---|---|
| X overvalued | X's row: which scenario inflates it, and that column's comparators |
| X undervalued | Does its peak scenario reach ≥3? If not, the sim or ROI layer isn't crediting it |
| Utility outranks scorers | `empty_a1` column: flat-income ROI jokers (Golden, Rocket) shouldn't crowd out premium scorers |
| Tuning doesn't show | Re-push with the CLI above |
