# Play / discard knobs

Paths relative to `src/balatro_bot/`.

## Strategy: `strategy.py` → `compute_strategy`

Upstream of almost every decision. Order: joker affinities → active archetypes → run lean (exploration.md) → composite hands → deck signal → level signal → level scaling.

| Table | Shape | Drives |
|---|---|---|
| `JOKER_HAND_AFFINITY` | key → (hand types, weight) | Hand type chased, planet picks, synergy, chase-margin discount |
| `JOKER_RANK_AFFINITY` | key → (ranks, weight); negative = anti-affinity | Discard protection, tarot targeting, rank allies |
| `JOKER_SUIT_AFFINITY` | key → (suit, weight) | Flush builds, suit protection |
| `JOKER_ENHANCEMENT_AFFINITY` | key → (enhancements, weight) | CardProtection for Steel Joker/Lucky Cat/Stone/Glass/Midas Mask-type jokers |
| `ARCHETYPE_REGISTRY` | `face_card`, `single_rank`, `probability`, `fibonacci` | Each `ArchetypeProfile`: `joker_weights` (xmult 5, mult 3, chips 2, retrigger 4), `amplifiers`, `anti_jokers`, `hand_contributions`, `rank_contributions`, `suit_contributions` |
| `_PAREIDOLIA_FACE_CONTRIBUTIONS` | hand → weight | Replaces `face_card` hand map when Pareidolia owned |
| `_RANK_SCORING_HANDS` | hand → weight | Shared rank-archetype hand map |

Archetype activation (in `compute_strategy`):

| Knob | Value |
|---|---|
| Gate | ≥2 members, or 1 member + an amplifier |
| Strength | sum of member weights |
| Amplifier boost | `× (1 + 0.5 * len(amps))` |
| Anti-joker penalty | `× max(0.1, 1 - 0.5 * len(antis))` |

Composites (`composites` dict, from joker/archetype intent only, before deck signal):

| Composite | Credit from |
|---|---|
| Full House | 0.5 × 3oK + 0.5 × Pair |
| Straight Flush | 0.7 × Straight + 0.7 × Flush |
| Flush House | 0.5 × Full House + 0.5 × Flush + 0.3 × 3oK + 0.3 × Pair |
| Flush Five | 0.5 × 5oK + 0.5 × Flush |

Deck signal (`_deck_signal`, added after composites):

| Knob | Value | Controls |
|---|---|---|
| `_DECK_SUIT_BASELINE` / `_DECK_SUIT_WEIGHT` | 0.25 / 12.0 | Suit affinity = `(frac - 0.25) * 12` |
| `_DECK_FLUSH_BASELINE` / `_DECK_FLUSH_WEIGHT` | 0.30 / 10.0 | Flush affinity from top-suit share; SF/Flush House ×0.5, Flush Five ×0.4 of it |
| `_DECK_RANK_BASELINE` / `_DECK_RANK_PER_EXCESS` / `_DECK_RANK_CAP` | 4 / 0.5 / 4.0 | Rank affinity per extra copy |
| Rank → hand | Pair +0.1, 3oK +0.08 per extra copy; 4oK `(c-5)*0.08` at ≥6; 5oK `(c-7)*0.12` at ≥8 | Dense ranks lean multi-of-a-kind |
| `_DECK_ENH_PER_CARD` / `_DECK_ENH_CAP` | 0.5 / 4.0 | Enhancement affinity at ≥2 copies |

| Knob | Value | Controls |
|---|---|---|
| `_LEVEL_BASE_WEIGHT` | 1.5 | `_level_signal`: `(level - 1) * 1.5` hand affinity per leveled hand |
| Level scaling | `score *= 1.2 ** (level - 1)` | How much hand level multiplies hand affinity |

## CardProtection: `strategy.py` → `CardProtection.score`

Higher = keep. `cards_not_in` sorts ascending (discard first); every caller uses `ctx.card_protection` from `Strategy.card_protection()`. Also orders junk in `play_padding.pad_with_junk`.

| Source | Weight |
|---|---|
| Boss scoring suit (Head/Club/Window) | +50.0 |
| Boss debuffed suit (Goad) | −50.0 |
| Blackboard owned, card is S/C | +40.0 |
| Idol target rank+suit | +20.0 |
| Rank / suit / enhancement affinity | affinity value from `Strategy` (summed `JOKER_*_AFFINITY` weights + archetype + deck signal) |
| Red / Blue / Gold seal | +15.0 / +8.0 / +6.0 |
| Purple seal (discards left > 0) | −10.0 |
| Debuffed | −0.5; −20.0 under Pillar (`heavy_debuff`) |
| Rank tiebreaker | `rank_value * 0.01` |

Raise the idol +20 if idol targets get discarded; raise the debuff −0.5 (in magnitude) if debuffed cards linger; raise enhancement-affinity weights to make enhancement builds protect their cards. Every weight shifts relative priority against all others.

## Round outlook: `context.py`

`ratio = best.total * score_discount * hands_left / chips_remaining`.

| Knob | Value | Outlook |
|---|---|---|
| `_COMFORTABLE_RATIO` | 1.5 | ratio ≥ 1.5 → comfortable |
| `_TIGHT_RATIO` | 0.9 | ≥ 0.9 → tight, else hopeless; `chips_remaining <= 0` → won |

Feeds play thresholds, plan margins, chase margins. Lower `_COMFORTABLE_RATIO` = aggressive sooner; higher = safe longer.

## Play: `domain/policy/play_policy.py`

| Knob | Value | Controls |
|---|---|---|
| `_OUTLOOK_THRESHOLDS` | won 0.0, comfortable 0.10, tight 0.15, hopeless 0.0 (default 0.15) | `choose_high_value_play`: non-winning hand must reach this fraction of `chips_remaining` while discards remain |
| `_HAND_SAVE_ANTE_THRESHOLD` | 5 | At ante ≤5 and comfortable… |
| `_HAND_SAVE_BUMP` | 0.20 | …threshold becomes `max(threshold, 0.20)` (unused hands pay $1) |
| Last hand | threshold 0.0 | `hands_left <= 1` |
| Needle | never plays non-winning | hard rule |
| `_MILK_MARGIN_WALL` | 2.0 | `choose_milk_play` cushion under The Wall |
| `_MILK_MARGIN_MANY` / `_MILK_MARGIN_FEW` | 1.25 / 1.5 | ≥3 free hands / fewer |

## Discard: `domain/policy/discard_policy.py`

`_expected_play_value(keep, ctx)` samples draws, runs `best_hand()` with full joker effects, and averages; `_best_chase` ranks candidates by it (keep-set cache dedupes). Risk preference lives only in the chase margin. `domain/scoring/search.py discard_candidates` returns candidates unranked.

| Knob | Value | Controls |
|---|---|---|
| `N_SAMPLES` | 30 | MC draws per unique keep-set (variance vs CPU) |
| `_BASE_CHASE_MARGIN` | 1.25 | Chase EV must beat play EV by this × (3+ discards left) |
| `_SCARCITY_BONUS_PER` | 0.15 | +0.15 at 2 discards left (1.40), +0.30 at 1 (1.55) |
| Hopeless | `max(1.05, margin * 0.7)` | Lower bar when losing |
| Affinity discount | `min(0.2, affinity * 0.04)`, floor 1.05 | Chasing a preferred hand type is cheaper |
| `_DISCARD_DECAY_JOKERS` | Green Joker (−1 mult), Ramen (−X0.01 per card, floor X1) | Sim sees post-discard values |
| `_discard_size_cap` | 1 under The Serpent, else 5 | Cards per discard |

Higher `_BASE_CHASE_MARGIN` = conservative; lower = chase-happy.

## Hand sequencing: `domain/policy/hand_sequencing.py` → `build_round_plan`

| Knob | Value | Controls |
|---|---|---|
| `_PLAN_MARGIN_COMFORTABLE` | 1.15 | Projected total must reach `chips_remaining ×` this (comfortable/won) |
| `_PLAN_MARGIN_TIGHT` | 1.0 | Tight/hopeless: bare clear allowed |
| `_PLAN_MARGIN_WALL` | 1.8 | The Wall |
| `_NO_MILK_BOSSES` | Mouth, Flint, Eye, Serpent | Milk budget 0 |
| Finisher reserve | finisher > `best_now * 1.2` | Save a hand for Acrobat/Dusk-type finisher |
| Card Sharp setup | `hands_left >= 3`, not Mouth | Plan setup + score |
| Card Sharp pair threshold | `best_pair_score > best_score * 2.5` (`_find_card_sharp_type`) | Only set up if it pays big |
| Milk hand estimate | `avg_hand_score * 0.3` | Junk-play projection |
| Card Sharp bonus | `avg_hand_score * 2` | Extra from X3 on the repeat |
| Loyalty promoted step | `avg_hand_score * 4` | Milk step promoted to score when Loyalty fires |
| `_loyalty_cycle` default | 4 | Hands per Loyalty fire (`extra + 1`) |
| Selzer | milk budget −remaining uses | Don't waste retriggers |
| Glass Joker + glass in hand | milk ≤1 | Breakage risk |
| `_sixth_sense_solo` margin | 0.95 | First-hand solo 6 only if the other hands cover `chips_remaining ×` this (`_is_comfortable_without_hand`) |
| `_dna_solo` margin | 1.1 | Same gate for the first-hand DNA solo card |

## Chase fallbacks: `domain/scoring/chase.py` → `generate_chases`

| Knob | Value | Controls |
|---|---|---|
| Redraw desperation | `bh.total < chips_remaining * 0.10` | Adds a "redraw" chase (prob 0.5) |
| `_fallback_flush_prob` | `min(0.8, max(0.15, concentration * 1.4))` | Flush probability when `deck_cards` is unavailable |
| `_fallback_straight_prob` | `min(0.6, max(0.2, distinct / 13 * 0.6))` | Straight probability when `deck_cards` is unavailable |

`domain/scoring/draws.py` is game-mechanical (straight `max_gap` = 2 with Shortcut, else 1); not a knob.

## Play padding: `domain/policy/play_padding.py`

No numeric knobs. `pad_with_junk` fills to 5 (4 with `EXACT_4_JOKERS`, none with `FEWER_CARDS_JOKERS` at ≤3 cards) using `CardProtection` order; membership sets live in `constants.py`.
