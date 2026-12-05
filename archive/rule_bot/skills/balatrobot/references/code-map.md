# Code map

Paths relative to `src/balatro_bot/`. For numeric constants inside these files, see the `/knobs` references.

## Core loop

| File | Role |
|---|---|
| `bot.py` | `run_bot`: the game loop (observe, decide, dispatch, record), then the replay and `post_game()` |
| `dispatcher.py` | `Dispatcher`: sends one action (rearrange-then-play via `play_order.play_plan`, stream highlights, `_boss_disabled` carried onto every new state), timeout re-poll, pack-wedge and 5-error forced skips; `RuleEngine.refused` tells the rules what the game refused |
| `game_recorder.py` | `GameRecorder`: the game's record (`observe` / `sending` / `acted` / `refused` / `timed_out` / `finish`), `live_stats()` for the engine, `payload()` for the dashboard (cut down when replayable, ADR 0011); decision records. Tests: `tests/test_game_recorder.py` on canned states |
| `bot_logging.py` | log text only (game log, stream log, scoring diagnostics); takes values, keeps no record |
| `engine.py` | priority-ordered rule engine, first match fires (`RuleEngine.decide`) |
| `context.py` | `RoundContext`: per-tick cached context, boss mutations, `card_protection` property, round outlook |
| `actions.py` | `Action` dataclasses (`to_rpc()`), `Rule` protocol |
| `cards.py` | low-level card accessors (rank, suit, chips, debuff); shared by scoring and joker effects to break an import cycle. `CardFacts` / `card_facts()`: one card's accessor results, built once |
| `strategy.py` | `compute_strategy`: hand/suit/rank/enhancement affinity from owned jokers (+ exploration run lean); `CardProtection` |
| `cli.py` | `balatro-bot` entry point |
| `supervisor.py` | multi-instance orchestrator (see `/batch`) |
| `instance_report.py` | instance report: `Reporter` (bot) writes game_started / game_finished / heartbeat / stuck, `Watcher` (supervisor) reads them; batch number rule, per-batch file names |
| `game_server.py` | game servers: `LiveGame` / `Jackdaw` adapters (start, stop, health, bot interpreter, stall timeout, version tag), per-port profiles and `unlock_all`, `read_health` (settled responses) |
| `gui.py` | desktop control panel for batches |

## Rules (`rules/`)

Thin classes with `match(state, ctx)` / `action(state, ctx)` per game state. Priority order: repo `CLAUDE.md`.

| File | State |
|---|---|
| `playing.py` | SELECTING_HAND |
| `blind.py` | BLIND_SELECT |
| `shop.py` | SHOP (delegates to `ShopEvaluator`) |
| `packs.py` | pack opening; builds pack decision records |
| `consumables.py` | consumable use |
| `round_eval.py` | ROUND_EVAL |

## Policy (`domain/policy/`)

| File | Role |
|---|---|
| `play_policy.py` | play phase: winning play, high-value play, milk logic |
| `discard_policy.py` | discard phase: Monte Carlo ranking via `_expected_play_value` |
| `hand_sequencing.py` | round plan: milk early, finisher last |
| `play_padding.py` | pad a play with junk cards to cycle the deck |
| `playing.py` | playing-phase decision functions behind the rules (joker sells etc.) |
| `shop_evaluator.py` | Budget and item scorers → `ShopView` (built once per tick) → one producer per plan kind (`_PRODUCERS`, order breaks ties) → `ShopEvaluator`: `evaluate` = continue pending plan, or collect → rank → explore → emit; `ranked_plans(state)` for tests; shop decision record |
| `run_view.py` | `RunView`, `run_view(state)`: the one picture of the run every joker value is priced against |
| `shop_valuation.py` | joker valuation: scoring sim, synergy, context scaling (`joker_value`) |
| `utility_value.py` | ROI valuation for economy/utility jokers |
| `sim_context.py` | `SimContext`: every input the valuation sim needs (live run stats, boss weights) |
| `scaling_projection.py` | per-joker projection of scaling jokers' end-of-run value |
| `boss_adjustment.py` | boss-aware multiplier on `joker_value` |
| `shop.py` | shop helpers kept for pack rules / pack policy (deck profile, economy) |
| `pack_policy.py` | pack picks (tarot, planet, buffoon, spectral, standard) |
| `consumable_policy.py` | consumable use decisions |
| `targeting.py` | which hand cards a tarot/spectral/seal targets |
| `blind_policy.py` | blind select/skip |
| `exploration.py` | `Explorer`: on exploring slots, take a runner-up shop plan / pack pick; sets the run lean |

## Scoring (`domain/scoring/`)

| File | Role |
|---|---|
| `search.py` | `enumerate_hands`, `best_hand` (single pass, same result as `enumerate_hands(...)[0]`), `discard_candidates` (unranked; policy ranks). Decisions reach them only through `RoundSearch` (`domain/policy/round_search.py`, held as `ctx.search`) |
| `classify.py` | `classify_hand`, `_scoring_cards_for`; `classify_with_counts` / `scoring_cards_from_facts` for callers holding `CardFacts` |
| `kernel.py` | `KernelScorer`, the only scorer: one lineup and round situation over the compiled kernel (`score`, `score_many`, `breakdown`, `search`, `best`, `best_totals`, `play_order`); `joker_phases()`; `ox_most_played_hand` |
| `estimate.py` | `score_hand`, `score_hand_detailed` (breakdown plus per-card triggers for the scoring log), through `KernelScorer` |
| `draws.py` | flush/straight draw probability |
| `chase.py` | chase strategies for discards |
| `base.py` | boss hand-level transforms (`flint_halve_hand_levels`, `arm_reduce_hand_levels`) |
| `play_order.py` | left-to-right card order (`sort_play_order` over `KernelScorer.play_order`): the one that scores most, hand order on ties: when Hanging Chad, Photograph or a card that multiplies mult makes order matter, the kernel scores every order of the scoring cards (`kernel/core/src/search.rs` `ordered`), and the hand search scores each play in that order |
| `mouth_commit.py` | The Mouth: pre-lock choice of the best round-total hand type |

## Joker effects (`joker_effects/`)

| File | Role |
|---|---|
| `roster.py` | `roster(jokers)` -> `Roster`: one lineup's keys, active jokers, copy targets, plus `derived` (per-lineup facts built on first use) |
| `parsers.py` | `parse_effect_value()`: chips/mult/xmult from joker text |
| `live_values.py` | each joker's current displayed values, added to the state on arrival |
| `scoring_phase.py` | chips/mult/xmult phase classification for roster ordering; one-line jokers take theirs from the kernel |

Joker scoring itself is Rust: `kernel/core/src/jokers.rs`.

## Models (`domain/models/`)

`snapshot.py` (Snapshot, BlindSnapshot, RoundSnapshot, frozen), `card.py` (Card, CardValue, CardModifier, CardState), `joker.py` (Joker, JokerAbility), `hand_level.py`, `deck_profile.py` (suit/rank/enhancement counts).

## Infrastructure and utilities

| File | Role |
|---|---|
| `infrastructure/state_adapter.py` | `adapt_state()`: raw API dict → `Snapshot` |
| `dashboard_client.py` | JackPotts HTTP client (see dashboard-pipeline.md) |
| `config.py` | repo paths (`REPO`, `LOG_DIR`, `PROFILES_DIR`), `venv_python(name)` for every environment, game paths, ports, server CLI path (`_default_balatrobot_path`), `.env.local` loading |
| `scaling.py` | `SCALING_REGISTRY` (ScalingProfile per scaling joker), `ANTI_SYNERGY`, derived sets |
| `joker_registry.py` | static joker data, generated by `scripts/extract_jokers.py`; regenerate, don't hand-edit |
| `constants.py` | literal data (RANK_ORDER, HAND_INFO, ...), no imports |
| `bot_logging.py` | log helpers, MISMATCH tagging (`log_played_hand`), decision records (`record_decision`) |
| `bot_format.py` | card/deck formatting |
| `value_map.py` | joker value map under canonical scenarios; `python -m balatro_bot.value_map --push --batch-id <id>` |

`stats/` (repo root): log-based batch stats, `python -m stats [batches...] [--dir DIR]`.
