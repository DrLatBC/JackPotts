# Architecture

## Big picture

```
Balatro (game) + Lovely mod loader + balatrobot mod
        |  JSON-RPC HTTP
balatrobot serve (local fork, installed editable)
        |
bot.py --> engine.py --> rules/ --> domain/policy/
                                --> domain/scoring/
                                --> joker_effects/
        | (game results)
dashboard_client.py --> JackPotts API (optional)
```

## Decision flow (per tick)

```
API gamestate dict
  --> adapt_state()               # infrastructure/state_adapter.py -> Snapshot
  --> RoundContext.from_snapshot() # context.py -> RoundContext (cached per tick)
  --> engine.decide(state)        # engine.py -> iterates rules by priority
  --> Rule.match() / .action()    # rules/ -> returns Action dataclass
  --> action.to_rpc()             # actions.py -> JSON-RPC params
  --> client.call()               # sent to the balatrobot mod
```

Each game state (`SELECTING_HAND`, `SHOP`, `BLIND_SELECT`, `*_PACK`, `ROUND_EVAL`, …) has its own priority-ordered list of rules. The first rule whose `match()` returns true fires, and its `action()` is dispatched to the API.

## Module map

### Core loop

| File | Role |
|------|------|
| `src/balatro_bot/bot.py` | Game loop: observe, decide, dispatch, record; replay and dashboard post |
| `src/balatro_bot/dispatcher.py` | Sends one action: rearrange-then-play, retries and forced skips |
| `src/balatro_bot/game_recorder.py` | The game's record and its dashboard payload |
| `src/balatro_bot/cli.py` | CLI entry (`balatro-bot`) — flags, logging setup, `run_bot()` wiring |
| `src/balatro_bot/engine.py` | Priority-ordered rule engine |
| `src/balatro_bot/context.py` | `RoundContext` — per-tick cached context with boss blind mutations; exposes `card_protection` |
| `src/balatro_bot/actions.py` | Action dataclasses + `Rule` protocol |
| `src/balatro_bot/strategy.py` | Hand/suit/rank/enhancement affinity from owned jokers; builds `CardProtection` |
| `src/balatro_bot/cards.py` | Low-level card accessors (rank, suit, chips, debuff); shared by scoring and joker effects to break the import cycle |
| `src/balatro_bot/constants.py` | `RANK_ORDER`, `HAND_INFO`, etc. |
| `src/balatro_bot/scaling.py` | `ScalingProfile` registry, anti-synergy map, derived joker sets |
| `src/balatro_bot/joker_registry.py` | Static joker metadata (key, name, rarity, cost) auto-extracted from `game.lua` |
| `src/balatro_bot/value_map.py` | Canonical-scenario value map generator — runs every joker through `joker_value` against fixed synthetic run views; pushed to the dashboard's `batch_value_maps` table |
| `src/balatro_bot/bot_logging.py` | Game loop logging helpers |
| `src/balatro_bot/bot_format.py` | Card/deck formatting utilities |

### Policy (`domain/policy/`)

| File | Role |
|------|------|
| `play_policy.py` | Winning play, high-value play, milk logic |
| `playing.py` | Playing-phase policy (joker sell logic, etc.) |
| `discard_policy.py` | Unified Monte Carlo discard ranking via `_expected_play_value` |
| `hand_sequencing.py` | Round-level plan: milk early, finisher on last hand |
| `shop_evaluator.py` | Unified shop evaluator: scores roster, budgets, enumerates action plans |
| `shop_valuation.py` | Joker valuation (scoring sim, synergy, context scaling, boss-aware) |
| `roster_order.py` | Roster order for play, shop plans and valuation; copy-target score |
| `shop.py` | Shop helpers: deck profile, economy constants |
| `sim_context.py` | `SimContext`, `LifetimeState`, `LiveRunStats`, `BossBlindState` dataclasses |
| `utility_value.py` | ROI-based valuation for economy / event-generator jokers |
| `scaling_projection.py` | Future-value projections for scaling xmult / additive jokers |
| `boss_adjustment.py` | Per-joker boss-blind multipliers + shop-phase blended multiplier |
| `consumable_policy.py` | Consumable use decisions |
| `targeting.py` | Which hand cards a tarot / spectral / seal targets (`find_*_targets`) |
| `play_padding.py` | `pad_with_junk` — fills a play with junk cards to cycle the deck |
| `pack_policy.py` | Pack pick decisions (tarot, planet, buffoon, spectral) |
| `blind_policy.py` | Blind skip/select policy |

### Scoring (`domain/scoring/`)

| File | Role |
|------|------|
| `search.py` | `enumerate_hands`, `best_hand` (single pass, same pick as the first enumerated hand), `discard_candidates`; decisions call them through the round search (`domain/policy/round_search.py`) |
| `play_order.py` | `sort_play_order` — left-to-right order, the one that scores most, hand order on ties: when Hanging Chad, Photograph or a card that multiplies mult makes order matter, the kernel scores every order of the scoring cards (`kernel/core/src/search.rs` `ordered`), and the hand search scores each play in that order; `hand_order_for_play` — the hand rearrangement that swaps played cards among their own slots |
| `classify.py` | Hand classification + scoring-card extraction |
| `kernel.py` | `KernelScorer` — the bot's only scorer: one joker lineup and round situation handed to the compiled Rust kernel (`kernel/`), which classifies, orders and scores every play; `joker_phases()` lists the jokers that score in the joker phase. The bot stops at import if the kernel isn't built |
| `estimate.py` | `score_hand` (chips, mult, total for one play) and `score_hand_detailed` (the per-joker breakdown and per-card triggers the scoring log prints), both through `KernelScorer` |
| `draws.py` | Flush/straight draw probability |
| `chase.py` | Chase strategy generation for discards |
| `base.py` | Boss blind hand-level transforms (Flint, Arm, …) |

### Joker effects (`joker_effects/`)

| File | Role |
|------|------|
| `roster.py` | `Roster` — one lineup's keys, active jokers and copy targets, plus per-lineup facts built on first use |
| `parsers.py` | Extracts chips/mult/xmult from joker effect text |
| `live_values.py` | Each joker's current displayed values (chips/mult/xmult/dollars/counter), added to the state as it arrives |
| `scoring_phase.py` | Phase classification (chips/mult/xmult) for roster ordering, one-line jokers' phases from the kernel; per-card xmult set |

### Rules (`rules/`)

Thin rule classes per game state. Each has `match(state, ctx)` and `action(state, ctx)`; the engine iterates them in priority order and the first match fires.

| File | Role |
|------|------|
| `playing.py` | `SELECTING_HAND` rules (consumables, reorder, winning/high-value plays, discard-to-improve, last-resort fallback) |
| `shop.py` | `SHOP` rules — single `UnifiedShopRule` delegates to `ShopEvaluator` |
| `blind.py` | `BLIND_SELECT` rules (skip/select policy) |
| `packs.py` | `*_PACK` rules (tarot / planet / buffoon / spectral pick) |
| `consumables.py` | Consumable use rules (including Hex selldown) |
| `round_eval.py` | `ROUND_EVAL` rules (cash out) |

### Data models (`domain/models/`)

| File | Role |
|------|------|
| `snapshot.py` | `Snapshot`, `BlindSnapshot`, `RoundSnapshot` (frozen dataclasses) |
| `card.py` | `Card`, `CardValue`, `CardModifier`, `CardState` |
| `joker.py` | `Joker`, `JokerAbility` |
| `hand_level.py` | `HandLevel` |
| `deck_profile.py` | `DeckProfile` (suit/rank/enhancement counts) |

### Infrastructure

| File | Role |
|------|------|
| `infrastructure/state_adapter.py` | Raw API dict -> typed `Snapshot` |
| `dashboard_client.py` | HTTP client for the JackPotts dashboard (optional) |
| `supervisor.py` | Multi-instance orchestrator with health monitoring |
| `instance_report.py` | The instance report (bot writes events, supervisor reads them: games, wins, explore rate, heartbeats, stuck), the batch number rule and every per-batch file name |
| `config.py` | Paths, ports, env loading |

## Key design choices

### Unified discard ranking

All discard decisions flow through one Monte Carlo primitive: `_expected_play_value(keep_indices, ctx)` in `discard_policy.py`. For each candidate keep-set, it samples random draws from the deck, takes each hypothetical hand's best total from the round search with full joker effects, and averages the totals. Hit rate and miss outcomes are captured implicitly by the sample distribution.

The previous three-pass design ranked candidates with a joker-blind heuristic, so candidates that would score huge with the current roster (Bloodstone + hearts, Triboulet + K/Q, Steel Joker + enhanced cards, The Idol's round target) got buried before ever reaching a joker-aware scoring step.

### Unified shop evaluator

Each shop tick, `ShopEvaluator` scores the roster (live EV delta per owned joker), computes an economy-phase budget (BUILD / FLEX / SPEND), enumerates every candidate action plan (buy, sell, reorder, reroll, pack, voucher, consumable, …), ranks them by `net_value = item_value × aggression − money_opportunity_cost`, and emits the first step of the best plan. Plans can span multiple ticks; stateful sell-downs (e.g. multi-joker Invisible dupe setup) validate per tick.

This replaces an older design with 11 siloed shop rules that couldn't trade off against each other.

### Unified joker valuation (`SimContext`)

`joker_value(candidate, run)` is the single entry point for pricing any joker — shop buys, shop sells, pack picks, Hex targeting. `run` is the run view (`domain/policy/run_view.py`): `run_view(state)` builds it once per tick (roster, real hand levels, ante, slots, deck profile, strategy with the deck, money, discards a round starts with, live stats, planets used, the boss only in a round), and `run.with_roster(...)` gives a what-if roster with its own strategy. The valuation derives a frozen `SimContext` (`domain/policy/sim_context.py`) from the candidate and the run view, carrying:

- Candidate joker, owned jokers, joker limit, strategy
- Hand levels, ante, deck profile (rank/suit/enhancement density)
- `LifetimeState` — owned xmult scalers' current xmult keyed by joker (`xmult_anchor(key)`, from `live_values`), Yorick's distance to its next proc, and the run rates the projections read
- `LiveRunStats` — bot-observed per-run averages (`avg_discards_per_round`, `avg_sells_per_ante`, `avg_plays_per_round`) feeding scaling-joker projections
- `BossBlindState` — active boss template when known, else `None` (shop phase blends across the upcoming-boss pool)
- `monte_carlo_samples` — MC sample count for stochastic jokers (Misprint, Lucky Cat, Bloodstone, Oops)

Valuation runs in four layers:

1. **Scoring delta.** `_scoring_delta` builds a synthetic hand against the deck's actual density, puts both rosters in roster order (`domain/policy/roster_order.py`, the order the bot plays), and scores with vs. without the candidate. Stochastic jokers route through an MC sample loop with common random numbers for variance reduction.
2. **Synergy multiplier.** Amplification pairs (Pareidolia × face-card jokers, Blueprint × strong neighbors, etc.), hand-type coherence, archetype bonuses.
3. **Context scaling.** Ante urgency, category diminishing returns.
4. **Boss adjustment.** In-round uses the active boss; shop phase uses `shop_blended_multiplier` weighted by `BOSS_WEIGHT` across the upcoming pool.

Economy / event-generator jokers (Golden Joker, Cartomancer, Space, Vagabond, Perkeo, …) are priced by ROI in `utility_value.py` — expected net dollars over remaining rounds × `DOLLARS_PER_VALUE_UNIT × ECO_ANTE_DECAY`.

This replaced an older cascade where every new joker required its own patch layer: per-card gates, projected-xmult floors, pivot floors, deck-composition adjustments, utility fallbacks. The refactor is documented in issue #32 (see [release notes](release-notes.md) for the v1.1.0 phase breakdown).

### `CardProtection`

`strategy.py` defines `CardProtection` — a frozen dataclass with `score(card) -> float`. Higher score = more valuable to keep. All `cards_not_in` callers pass `ctx.card_protection`, which combines signals from boss scoring suit, Blackboard suit constraint, The Idol's round target, joker rank/suit/enhancement affinity, debuff status, and raw rank tiebreaker.

Before the consolidation, six separate parameters were plumbed through every `cards_not_in` caller with no single reconciliation point.

### Boss blind handling

Split across two concerns:

- **Play-time / scoring.** Boss-specific mutations to `RoundContext` (debuffs, scoring-suit restriction, hand lock, forced card, hand-size / hand-count deltas) live in `context.py`. Hand-level transforms (Flint halving, Arm reduction) live in `domain/scoring/base.py`.
- **Valuation-time.** `domain/policy/boss_adjustment.py` applies per-joker multipliers against the active boss or, during the shop phase, a weighted blend across the upcoming-boss pool (`BOSS_WEIGHT` in `sim_context.py`). Boss templates live in `BossBlindState._BOSS_TEMPLATES`.

See [scoring.md](scoring.md) for the full list of handled bosses.
