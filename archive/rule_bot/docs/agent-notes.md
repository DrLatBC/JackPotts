# Balatro Bot

Rule-based bot that plays Balatro via the balatrobot mod's JSON-RPC API.

The rule bot is retired: the learned model in `rl/` is the player. The rule bot's games are the benchmark it is measured against and the examples it first copied; the model still uses the bot's state adapter, `RoundContext`, round search, play ordering and the kernel.

## Working on Card/Joker Interactions

**When unsure about a specific card or joker interaction, ASK the user.** It's faster for them to google it than to backtrace from Balatro's source code. Don't spend time guessing — just ask.

### Key Card Rules (non-obvious)

- **Death**: turns the left selected card into the right one, by hand position (the order the targets are listed in does not matter). The card to copy must sit to the right of the card it replaces; `clone_reorder` in `domain/policy/targeting.py` gives the hand order, and both the consumable path and the Arcana pack path reorder before using it.
- **Cerulean Bell**: the forced card is part of every play and every discard (the mod selects it first, then the request's cards, five at most). `ctx.best` always contains it; `ctx.kept_best` / `ctx.kept_indices` are the best hand without it (what is still in hand after a milk play or a discard); `ctx.with_forced` / `ctx.discard_with_forced` add it to a selection; hand searches through `ctx.search` require it (matched by card identity, so it follows card subsets) and `discard_candidates` takes `forced_index`. Any new code that picks cards to play or discard must go through these.
- **Stone Cards**: Give +50 Chips when scored. Not counted as belonging to any suit or rank and **cannot be used to form Poker Hands**; however, they always score if included in a played hand. This means Stone cards break flush checks, don't contribute to straights/pairs/etc., but still add their chips to the total.

## Architecture

### Core loop
- `bot.py` — Game loop, connects to balatrobot API, polls state, dispatches actions
- `engine.py` — Priority-ordered rules per game state, first match fires
- `actions.py` — Action dataclasses (PlayCards, DiscardCards, SelectBlind, BuyCard, …) with `to_rpc()`, plus `Rule` protocol
- `context.py` — RoundContext dataclass: per-tick cached context (best hand, chips remaining, strategy, blind info, boss mutations)

### Typed data pipeline
```
Raw API dict → adapt_state() → Snapshot (frozen) → RoundContext.from_snapshot() → RoundContext
```
- `infrastructure/state_adapter.py` — `adapt_state()`: raw API dict → typed Snapshot
- `domain/models/snapshot.py` — Snapshot, BlindSnapshot, RoundSnapshot (frozen dataclasses)
- `domain/models/card.py` — Card, CardValue, CardModifier, CardState dataclasses
- `domain/models/joker.py` — Joker, JokerAbility dataclasses
- `domain/models/hand_level.py` — HandLevel dataclass
- `domain/models/deck_profile.py` — DeckProfile: deck composition summary (suit/rank/enhancement counts)

### Scoring
- `domain/scoring/search.py` — Hand enumeration (enumerate_hands, best_hand, discard_candidates, HandCandidate)
- `domain/policy/round_search.py` — `RoundSearch` (`ctx.search`): every decision's hand search, best totals, play order and junk padding with the round's rules applied; callers name only what differs (cards, hands/discards left, jokers, a target or extra excluded type). The one rule a caller can lift is The Mouth's lock (`ignore_mouth=True`, the fallback when the locked type can't be formed). Policy and rule modules never call `best_hand` / `enumerate_hands` directly (guard test in `tests/test_round_search.py`)
- `domain/scoring/classify.py` — Hand classification (classify_hand, _scoring_cards_for)
- `domain/scoring/kernel.py` — `KernelScorer`, the only scorer: hands one lineup to the compiled Rust kernel (`kernel/`, built per docs/installation.md; the bot stops at import without it)
- `domain/scoring/estimate.py` — score_hand, score_hand_detailed (through KernelScorer)
- `domain/scoring/draws.py` — Flush/straight draw probability
- `domain/scoring/chase.py` — Chase strategy generation for discards
- `domain/scoring/base.py` — Boss blind hand-level transforms (flint_halve_hand_levels, arm_reduce_hand_levels)

### Joker effects
- `joker_effects/` — Per-lineup joker facts the kernel adapter reads (roster, parsed values, live values) plus the phase table for roster ordering; the effects themselves live in `kernel/core/src/jokers.rs`
- `scaling.py` — Central scaling joker registry (ScalingProfile per joker, derived sets: PLAY_SCALERS, DISCARD_SCALERS, FINAL_HAND_JOKERS, SELL_PROTECTED, ANTI_SYNERGY map, etc.)

### Policy layer
- `domain/policy/play_policy.py` — Play-phase decisions (choose_winning_play, choose_high_value_play, milk logic)
- `domain/policy/discard_policy.py` — Discard-phase decisions (choose_discard with Monte Carlo EV)
- `domain/policy/hand_sequencing.py` — Round-level hand sequencing (build_round_plan: milk early, Card Sharp setup, Acrobat/Dusk finisher)
- `domain/policy/shop_evaluator.py` — **Unified shop evaluator**: scores roster (live EV delta), scores shop items, computes budget (economy phases), enumerates composite action plans, ranks and selects best. Replaces the old 11 siloed shop rules.
- `domain/policy/run_view.py` — `RunView` (what a joker value is priced against), `run_view(state)` (built once per tick), `deck_profile(state)`
- `domain/policy/shop.py` — Shop helpers: `_get_edition`, `_is_negative`, `ALWAYS_BUY`
- `domain/policy/shop_valuation.py` — Joker valuation (scoring simulation, synergy, context scaling)
- `domain/policy/consumable_policy.py` — Consumable use decisions
- `domain/policy/pack_policy.py` — Pack pick decisions (tarot, planet, buffoon, spectral)
- `domain/policy/blind_policy.py` — Blind skip/select policy

### Rules & strategy
- `rules/` — Thin rule classes per state (playing, blind, shop, packs, consumables, round_eval)
- `domain/policy/play_padding.py` — `pad_with_junk`; `domain/scoring/play_order.py` — `sort_play_order`
- `strategy.py` — Derives hand/suit/rank affinity and archetypes from owned jokers

### Utilities
- `bot_logging.py` — Game loop logging helpers
- `bot_format.py` — Card and deck formatting utilities

## Key Files Detail

### bot.py
- `run_bot()` — main loop: polls gamestate, calls `engine.decide(state)`, dispatches RPC
- CLI args (`cli.py`): `--port`, `--seed`, `--start`, `--games`, `--log`, `--verbose`
- Logs to `bot_log/<port>/game_NNN.log`, wins to `bot_log/wins/wins_{port}_{NNN}.log` (`instance_report.py`)
- Logs blind name/score at BLIND_SELECT, debuffed cards in hand, draw diffs

### engine.py
- `RuleEngine.decide(state)` — iterates priority-ordered rules, first match fires
- Rules per state: SELECTING_HAND, BLIND_SELECT, SHOP, ROUND_EVAL, *_PACK, SMODS_BOOSTER_OPENED

### context.py
- `RoundContext` dataclass with fields: blind_score, blind_name, chips_scored, chips_remaining, hands_left, discards_left, hand_cards, hand_levels, jokers, best (HandCandidate), money, ante, round_num, min_cards, strategy, deck_cards, deck_profile (DeckProfile), mouth_locked_hand, score_discount, forced_card_idx, ancient_suit, eye_used_hands, scoring_suit, best_as_finisher
- `round_outlook` property: returns "won"/"comfortable"/"tight"/"hopeless"
- `from_state(state)` — calls adapt_state() + from_snapshot(), cached per-tick
- `from_snapshot(snapshot)` — all domain logic; boss blind mutations: The Flint (halve hand levels), The Arm (reduce levels), The Psychic (5-card min), The Mouth (hand lock), The Eye (hand exclusion), The Head/Club/Window (scoring suit), Crimson Heart (score discount), Cerulean Bell (forced card)

**SELECTING_HAND rule order:**
1. VerdantLeafUnlock — sell to unlock Verdant Leaf debuff
2. UseConsumables — planets, tarots, spectrals, Hex sell logic
3. FollowRoundPlan — round-level hand sequencing (milk early, Card Sharp setup, Acrobat/Dusk finisher on last hand); falls through to greedy rules when no plan applies
4. ReorderJokersForScoring — puts the roster in roster order (`domain/policy/roster_order.py`; Dagger sorts as +mult in a round)
5. SellLuchador — sell Luchador to cancel boss blind
6. PlayWinningHand — plays if best hand beats blind threshold
7. DiscardToImprove — chase draws, discard dead cards, desperation cycle
8. PlayHighValueHand — plays if best hand covers % of remaining
9. PlayBestAvailable — last resort play with fallback chain (Mouth bypass → 5 highest cards)

**SHOP rule order:**
1. UnifiedShopRule — single rule delegates to `ShopEvaluator` in `domain/policy/shop_evaluator.py`

**ShopEvaluator** replaces the old 11 siloed shop rules. Each tick it:
1. Scores the roster (live EV delta per owned joker via `joker_value`)
2. Computes a budget (economy phase: BUILD ante≤3 / FLEX ante 4-5 / SPEND ante 6+, with reserve floor, spend ceiling, aggression factor 0.3→1.0)
3. Enumerates all candidate action plans — each is a scored (steps, net_value, description):
   - SellInvisible multi-tick sell-down (highest priority, stateful across ticks)
   - Leave shop (baseline: interest income × inverse aggression)
   - Buy jokers (direct or sell-weakest-then-buy; anti-synergy gate; Negative floor 10.0; Riff-Raff slot penalty)
   - Roster order (`roster_order(..., blind_next=True)`): Ceremonial Dagger left of the shop's fodder pick, else last
   - Buy consumables (via `score_consumable`)
   - Buy packs (heuristic: Celestial 6-9, Buffoon 4, Arcana 3, Spectral 2; Red Card override 8.0)
   - Buy vouchers (ROI-scaled, economy vouchers scale with rounds remaining)
   - Campfire feeding (sell off-strategy consumables)
   - Diet Cola sell (free shop refresh when nothing good)
   - Reroll (heuristic: open slots + nothing good → 2.0 value, capped at 3 per visit)
   - Proactive decay sells (Popcorn ≤4 mult, Ramen <X1, Ice Cream 0 chips, dead Riff-Raff)
4. Ranks all plans by `net_value` (= item_value × aggression − money_opportunity_cost)
5. Emits the first step of the best plan; re-evaluates from scratch next tick

**Money opportunity cost**: `lost_interest_per_round × rounds_remaining × (1 − aggression)`. During SPEND phase (aggression=1.0), cost is zero. During BUILD (0.3), breaking the $25 interest cap is expensive.

**Stateful plans**: SellInvisible sell-down spans multiple ticks. The evaluator stores `pending_plan` with per-tick validation (joker identity check, affordability check). Plans are cleared on new shop visit or invalidation.

**Key constants**: `_VOUCHER_ROI` (voucher value table, shop_evaluator.py), `_COPY_JOKERS` (Blueprint/Brainstorm, shop_valuation.py)

### joker_effects/ (package)
- `parsers.py` — `parse_effect_value(text)` extracts chips/mult/xmult from joker effect text
  - **Critical**: uses "Currently X..." pattern for scaling jokers (Madness, Constellation, etc.)
  - Falls back to first `X\d+ Mult` match for non-scaling (Cavendish) and decay (Ramen)
- `roster.py` — `Roster`: active jokers, Blueprint/Brainstorm copy targets, per-lineup facts
- `live_values.py` — each joker's current displayed values
- `scoring_phase.py` — chips/mult/xmult phase per joker for roster ordering

### strategy.py
- `compute_strategy(jokers, hand_levels)` → `Strategy` with preferred_hands, preferred_suits, preferred_ranks, active_archetypes
- `JOKER_HAND_AFFINITY` — maps joker keys to (hand_types, weight)
  - j_family (Four of a Kind) weight=1 (almost never hits without dedicated deck)
  - j_duo (Pair) weight=5, j_tribe (Flush) weight=5 (common hands)
- `JOKER_RANK_AFFINITY` — maps joker keys to (ranks, weight) for rank-specific builds
- `ARCHETYPE_REGISTRY` — defines cross-cutting build archetypes (face_card, etc.)
- Strategy drives: planet buying, discard decisions, pack picks, joker valuation

### domain/scoring/
- `search.py` — `enumerate_hands()` O(C(n,5)) combinatorial eval, `best_hand()` (single pass, same pick as `enumerate_hands()[0]`), `discard_candidates()`, `HandCandidate`
  - With jokers: sorts by (-total, priority, len) — total score is king
  - Without jokers: sorts by (priority, -total, len) — hand type priority first
- `classify.py` — `classify_hand()`, `_scoring_cards_for()` — extracts scoring subset (e.g., only the pair cards in Two Pair)
- `kernel.py` — `KernelScorer` (set up once per joker lineup and surroundings; `score`, `score_many`, `breakdown`, `search`, `best`, `best_totals`) over the compiled kernel
- `estimate.py` — `score_hand()`, `score_hand_detailed()`
- `draws.py` — Flush/straight draw probability
- `chase.py` — Chase strategy generation for discards
- `base.py` — Boss blind hand-level transforms (flint_halve_hand_levels, arm_reduce_hand_levels)
- Wild cards: `card_suits()` returns all 4 suits; Stone cards: no rank/suit, +50 chips

## Important Constants & Sets

- `scaling.py` — `SCALING_REGISTRY`: dict of ScalingProfile per joker describing trigger, gain, and exploitation strategy. Derived sets: `PLAY_SCALERS`, `DISCARD_SCALERS`, `FINAL_HAND_JOKERS`, `SEQUENCE_JOKERS`, `SELL_PROTECTED`, `ALL_SCALING`, `SCALING_XMULT`, `DECAY_JOKERS`, `ANTI_DISCARD`, `ANTI_MILK`, `FIRST_HAND_JOKERS`, `FIRST_DISCARD_JOKERS`. Also `ANTI_SYNERGY` map and `AMPLIFICATION_PAIRS` (enabler → boosted jokers), used by shop valuation.
- `EXACT_4_JOKERS` (`constants.py`) — Square Joker: `pad_with_junk` caps at 4 cards (never pads to 5)
- `FEWER_CARDS_JOKERS` (`constants.py`) — Half Joker: no padding at all

## balatrobot API

Client: `balatrobot.BalatroClient(host, port)`, calls via `client.call(method, params)`.

### Key Methods

| Method | Params | Description |
|--------|--------|-------------|
| `gamestate` | — | Get current game state |
| `start` | `{deck, stake, seed}` | Start new game |
| `play` | `{cards: [indices]}` | Play cards from hand |
| `discard` | `{cards: [indices]}` | Discard cards |
| `select` | — | Accept current blind |
| `skip` | — | Skip current blind |
| `cash_out` | — | Cash out after round |
| `next_round` | — | Leave shop, next round |
| `buy` | `{card: i}` or `{pack: i}` or `{voucher: i}` | Buy from shop |
| `sell` | `{joker: i}` or `{consumable: i}` | Sell a joker or consumable |
| `reroll` | — | Reroll shop |
| `use` | `{consumable: i, cards?: [indices]}` | Use consumable |
| `pack` | `{card: i}` or `{skip: true}` | Pick from opened pack |

### Running Multiple Instances

Batches go through the supervisor or the control panel (`/batch`). One game by hand: `balatrobot serve --port 12346` (the fork's CLI from `.venv`, never `uvx`), then `balatro-bot --port 12346 --start`.

Every bot runs on CPython 3.13 from `.venv`, which must have the compiled kernel built (docs/installation.md). Rebuild it only between batches: a running bot holds the module open.

### Game State Structure

```
state (str)        — "SELECTING_HAND", "BLIND_SELECT", "SHOP", "ROUND_EVAL",
                     "GAME_OVER", "HAND_PLAYED", "DRAW_TO_HAND", "NEW_ROUND",
                     "SPLASH", "TUTORIAL", "*_PACK", "SMODS_BOOSTER_OPENED"
seed (str)         — Game seed
won (bool)         — Victory flag
ante_num (int)     — Current ante
round_num (int)    — Current round
money (int)        — Current dollars

hand:
  cards (list)     — Card dicts in hand

round:
  chips (int)      — Chips scored so far this round
  hands_left (int) — Hands remaining
  discards_left (int)

hands (dict)       — Hand type levels: {"Pair": {chips, mult, level}, ...}

blinds (dict)      — Maps keys to blind objects:
  name (str)       — Display name ("Small Blind", "The Psychic", etc.)
  key (str)        — Identifier
  status (str)     — "CURRENT" for active blind
  score (int)      — Chips required to beat

shop:
  cards (list)     — Jokers and consumables with set, label, cost.buy

cards:
  cards (list)     — Remaining draw pile (full card dicts with rank/suit/modifiers)
  count (int)      — Number of cards remaining in deck

packs:
  cards (list)     — Booster packs (set="BOOSTER", label has type e.g. "Arcana Pack")
                     Buy via: buy({pack: i}) — index into packs.cards, NOT shop.cards

vouchers:
  cards (list)     — Vouchers available. Buy via: buy({voucher: i})

jokers:
  count (int)      — Current joker count
  limit (int)      — Max joker slots (usually 5)
  cards (list)     — Joker card dicts with key, label, value.effect, cost, set

pack:
  cards (list)     — Cards in an opened pack
```

### Card Structure

```
label (str)                — Display name
value:
  rank (str)               — "2"-"9", "T", "J", "Q", "K", "A" (null for Stone)
  suit (str)               — "H", "D", "C", "S" (null for Stone)
  effect (str)             — Joker effect description text (for jokers)
modifier (dict or []):
  enhancement (str)        — "WILD", "STONE", "BONUS", "GOLD", "STEEL", etc.
state (dict or []):
  debuff (bool)            — True if debuffed by boss blind
cost:
  buy (int)                — Purchase price (shop cards)
  sell (int)               — Sell value
set (str)                  — "DEFAULT", "JOKER", "TAROT", "PLANET", etc.
```

Note: `modifier` and `state` can be `[]` instead of `{}` when empty.

### Joker Effect Text Formats

Scaling jokers show: `"This Joker gains X0.5 Mult... (Currently X2.0 Mult)"`
- Parser extracts "Currently X2.0" as the accumulated value
- Examples: Madness, Constellation, Vampire, Hologram, Campfire, Canio, Yorick

Decay jokers show: `"X1.85 Mult, -X0.01 Mult per card discarded"`
- Parser extracts first "X1.85" as current value (not the -X0.01 decrement)
- Examples: Ramen

Static jokers show: `"X3 Mult"` — parsed directly.


## Known Issues & Watchlist

- Debuffed cards: `card_chip_value()` returns 0 but joker per-card effects don't filter debuffed cards (may over-estimate scores against boss blinds that debuff)

- `state.won` flag is misleading: The game sets `won=true` prematurely (e.g., Hieroglyph voucher inflates ante counter). The bot's win detection uses `ante_num >= 9` instead, which is correct. The "DEFEAT (state.won=true but never reached ante 9)" log message is expected for games that trigger the flag early — it's not a bug in the bot.


## Utility Joker Archetype Architecture

### The Problem

`strategy.py` now covers three dimensions: **hand type affinity**, **suit affinity**, and **rank affinity** (via `JOKER_RANK_AFFINITY`). But utility jokers create deeper build archetypes that still aren't fully captured. Enhancement-based builds (Steel Joker wants Steel cards), probability engines (Oops + Lucky + 8 Ball), and face card synergy clusters (Pareidolia + Photograph + Smiley) need their own affinity dimensions to flow through targeting and buying decisions.

### Strategy Dimensions

`compute_strategy()` returns `Strategy` with `preferred_hands`, `preferred_suits`, `preferred_ranks`, and `active_archetypes`.

**Rank affinity** (DONE) — "I want specific ranks in my deck"
- Sources: 8 Ball (8s), Hack (2-5), Fibonacci (A,2,3,5,8), Even Steven (2,4,6,8,T), Odd Todd (A,3,5,7,9), Wee Joker (2s), Ride the Bus (avoid face cards), Sixth Sense (6s)
- Flows through: discard candidates, hand selection, tarot targeting, enhancement targeting

**Enhancement affinity** (TODO) — "I want specific enhancements on my cards"
- Sources: Steel Joker (Steel cards), Stone Joker (Stone cards), Lucky Cat (Lucky cards), Vampire (eats enhancements for xMult — anti-affinity), Glass Joker (Glass cards)
- Affects: tarot targeting (which enhancement tarots to buy/use and on which cards), hand selection (play enhanced cards when jokers reward them)

**Probability synergy** — "I benefit from RNG triggers"
- Sources: Oops (doubles all probabilities), Lucky cards, 8 Ball, Space, Bloodstone, Sixth Sense
- These synergize multiplicatively — Oops + Lucky + 8 Ball is a self-reinforcing engine
- Affects: how aggressively to pursue Lucky enhancement, whether to buy probability-based jokers

**Face card awareness** — "face cards have special meaning"
- Sources: Pareidolia (all cards = face), Photograph (xMult on face), Scary Face (+chips on face), Smiley (+mult on face), Triboulet (xMult on K/Q specifically)
- Pareidolia flips these from "conditional on face cards" to "unconditional on every card" — massive synergy
- Ride the Bus anti-synergy (resets on face cards, Pareidolia makes everything face)

**Uncommon rarity affinity** (TODO) — "I want Uncommon jokers specifically"
- Sources: Baseball Card (x1.5 after each Uncommon joker fires — value scales with Uncommon count)
- This is a meta-affinity: it doesn't care WHAT the Uncommon joker does, only that it's Uncommon. A noop Uncommon joker still triggers Baseball's x1.5.
- Affects: joker buying (prefer Uncommon when Baseball is owned, even if the joker's own effect is marginal), joker selling (never sell Uncommon jokers when Baseball is owned unless truly desperate), Baseball buy priority (near-zero with 0 Uncommon, high with 2+, exceptional with 3+)
- Ordering: Baseball should sit rightmost so x1.5 multiplies the largest accumulated mult from earlier Uncommon jokers
- Note: API sends rarity as integer (1=Common, 2=Uncommon, 3=Rare, 4=Legendary)

### How Affinity Flows Through the System

Each utility joker's influence needs to reach these decision points:

| Decision Point | Current Code | What Changes |
|---|---|---|
| **Hand selection** (`enumerate_hands`, `best_hand`) | Picks highest-scoring hand | Bonus for hands containing affinity ranks, hands that trigger owned utility jokers |
| **Discard decisions** (`discard_candidates`) | Chase flush/straight, discard dead cards | Protect affinity ranks from discard, chase hands that include them |
| **Tarot targeting** (`UseConsumables`) | Suit conversion, Glass, enhancements | Target affinity ranks for enhancement, convert non-affinity ranks, destroy anti-affinity cards |
| **Planet buying** (`shop_evaluator.py` consumable plans) | On-strategy hand types | Also buy planets for hand types that include affinity ranks |
| **Joker buying/selling** (`joker_value`) | Scoring simulation + synergy + context | Synergy bonus for jokers that share rank/enhancement affinity |
| **Pack picking** (`PickFromBuffoonPack`, `PickFromTarotPack`) | Uses `joker_value` for jokers | Same synergy awareness as shop |


### Utility Joker Reference

**Play-influencing (change how the bot selects/plays hands):**
| Joker | Trigger | Rank Affinity | Notes |
|---|---|---|---|
| 8 Ball | score an 8 → tarot | 8 | Include 8s in played hands |
| Sixth Sense | play a 6 → spectral | 6 | Play 6s when affordable |
| Superposition | Ace + Straight → tarot | A | Chase ace-high straights |
| Hack | retrigger 2,3,4,5 | 2,3,4,5 | Low-rank retrigger build |
| Fibonacci | retrigger A,2,3,5,8 | A,2,3,5,8 | Specific rank retrigger |
| Even Steven | +mult on even ranks | 2,4,6,8,T | Even-rank build |
| Odd Todd | +chips on odd ranks | A,3,5,7,9 | Odd-rank build |
| Wee Joker | +chips when 2 scored | 2 | Include 2s |
| Ride the Bus | +mult per hand w/o face | anti-J,Q,K | Avoid face cards |
| Pareidolia | all cards = face | — | Enables all face-card jokers on every card |

**Deck-manipulating (change deck composition over time):**
| Joker | Effect | Strategic Impact |
|---|---|---|
| Marble | +1 Stone card per blind | Deck grows, Stone Joker synergy |
| DNA | copies first played card | Play best card first, deck shifts |
| Certificate | random card + Gold seal/round | Extra card economy |
| Midas Mask | face cards → Gold | Economy from face-heavy hands |

**Resource-generating (free stuff, passive):**
| Joker | Effect | Buy Value |
|---|---|---|
| Space | chance to level hand type | Higher with focused strategy |
| Hallucination | tarot from packs | Free consumables |
| Seance | spectral from hand types | Strategy-dependent |
| Vagabond | tarot when money < $5 | Economy-dependent |
| Cartomancer | tarot on blind select | Always decent |
| Perkeo | dupe consumable in shop | Always strong |
| Riff-Raff | 2 common jokers on blind | Slot-dependent |
| Oops | 2x all probabilities | Synergy multiplier |

**Survival/economy (passive protection):**
| Joker | Effect | Buy Value |
|---|---|---|
| Mr. Bones | prevents death if >25% chips | Life insurance, always valuable |
| Chicot | destroys boss blind effect | Extremely strong |

**Hand size/discards (passive resource change):**
| Joker | Effect | Notes |
|---|---|---|
| Turtle Bean | +5 hand size (decays) | Temporary but huge early |
| Juggler | +1 hand size | Always decent |
| Drunkard | +1 discard | Always decent |
| Burnt | +1 discard (via mechanic) | Always decent |
| Merry Andy | +3 discards, -1 hand size | Strong if discard-scaling |
| Troubadour | +2 hand size, -1 hand | Tradeoff, good for big hands |
| Burglar | +3 hands, lose all discards | Anti-synergy with discard scalers |
