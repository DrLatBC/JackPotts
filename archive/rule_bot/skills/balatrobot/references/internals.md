# Internals

## Discard ranking

One Monte Carlo primitive ranks every discard: `_expected_play_value(keep_indices, ctx)` in `domain/policy/discard_policy.py`.

1. `discard_candidates` (`domain/scoring/search.py`) emits unranked `ChaseCandidate`s from `generate_chases` (`chase.py`).
2. `_best_chase` calls `_expected_play_value` once per unique keep-set (cached).
3. `_expected_play_value` samples `N_SAMPLES` random draws from the deck, gets each hypothetical hand's best total from `ctx.search.best_totals` (full joker effects; one kernel call when no play limit is in force), averages the totals.
4. Accept when the best EV beats `play_ev × _chase_margin(ctx)`.

Hit rate and miss outcomes come from the sample distribution. `ChaseCandidate.hit_prob` is for log/reason strings only. Because `best_hand()` sees every joker, roster-specific payoffs (Bloodstone + hearts, Triboulet + K/Q, Steel Joker + steel cards, Idol target) rank correctly.

## Hand search speed

`best_hand` runs thousands of times per game (30 per discard keep-set, twice per shop valuation sample), scoring every 1-5 card subset each time. Its cost is the bot's speed, so the kernel computes each thing once at the widest scope that fixes it:

| Scope | What is built once | Where |
|---|---|---|
| card | `CardFacts`: every accessor result, plus the card's kernel records on first use. Kept on typed `Card`s, shared by equal cards; rebuilt per call for raw dicts | `cards.card_facts` |
| lineup | `Roster` and its `derived` dict: edition plan, before-phase jokers, the kernel `Lineup` per (levels, settings) | `joker_effects/roster.py` and each reader |
| shop tick | `joker_value` results by the text of the candidate and run view | `shop_valuation._VALUE_MEMO` |

Rules that keep it exact:
- Typed `Card` / `Joker` objects are frozen, so facts cached on them never go stale. Raw dicts are mutable and get no cross-call cache; a caller scoring many hands against dict jokers builds `roster()` once and passes `lineup=`. Hot paths should pass typed objects (`adapt_state`).
- A new joker's scoring goes in `kernel/core/src/jokers.rs` (see the kernel section below). A per-card one goes in `card_effect` there, and play ordering sees it through the kernel's scores.
- A joker whose score reads the money held must be in `shop_valuation._MONEY_SCORING_KEYS`: lineups without one are memoised without money. `test_every_joker_that_scores_off_money_is_listed` scores every joker at $0 and $50 to enforce it.
- Float results depend on operation order. Keep adds and multiplies in the game's order; dropping a step is only safe when it adds 0 or multiplies by 1.

On the simulator the bot skips its pre-decision `gamestate` re-poll: the Jackdaw adapter's `health` says `simulator`, which sets `BalatroClient.responses_settled`. The live game still re-polls.

Seeded games must replay exactly, so never let a decision depend on set iteration order (it changes between processes for strings). The same goes for dict order built from the deck: `DeckProfile.rank_counts` / `suit_counts` are in card-encounter (shuffle) order, and `shop_valuation`'s sample caches are keyed on the sorted tallies (`_deck_signature`), so anything that feeds a cached sample walks `_ALL_RANKS` / `_ALL_SUITS`, never the dict. That keeps a seeded game's shop values independent of earlier games in the process and of `_SAMPLE_CACHE_MAX` (256).

Checking a speed change: the same `--seed` on Jackdaw must replay the same actions and log lines as before, and `best_hand` must return the same pick on recorded inputs. Measure games/hour on whole seeded games; hand sizes above 8 (Painted deck, Juggler) cost several times more per search.

## CardProtection

`CardProtection` (`strategy.py`, frozen) has `score(card) -> float`; higher = keep. Every `cards_not_in` caller passes `ctx.card_protection` (property on `RoundContext`, built by `Strategy.card_protection()` from strategy, jokers, Idol target, boss scoring suit). One score combines: boss scoring suit and Goad, Blackboard suits, Idol target, joker rank/suit/enhancement affinities, seals, Pillar/debuff penalties, raw-rank tiebreak. Weights: `/knobs` → `references/play-discard.md`.

## The Idol's round target

The fork's serializer (`src/lua/utils/gamestate.lua` in `C:\github vs\balatrobot`) exposes `round.idol_card = {rank, suit}` from `G.GAME.current_round.idol_card`. The bot reads it in `adapt_state()` → `Snapshot` → `RoundContext` → `KernelScorer` (`idol_rank` / `idol_suit`) → the Idol effect in `jokers.rs`, applying X2 mult per matching scored card. When merging upstream into the fork, check this block survived.

## Joker current values

The bot never parses joker description text for decisions (ADR 0009). `infrastructure/client.BalatroClient` runs `live_values.enrich_state` on every response, writing each joker's `value.current` (`chips`, `mult`, `xmult`, `dollars`, `counter`) from its `value.ability` and the gamestate's `counters`. Each formula cites vanilla card.lua's description code. `parsers._ab_chips/_ab_mult/_ab_xmult` read `current`, then `ability`, then the fallback. Code that edits a joker for a hypothetical (e.g. `discard_policy._adjust_jokers_for_discard`) must update `current` too. `parse_effect_value` is for logs only.

Fork fields this relies on: ability keys `steel_tally`, `stone_tally`, `nine_tally`, `driver_tally`, `yorick_discards`, `caino_xmult`, `invis_rounds`, `loyalty_remaining`, `to_do_poker_hand` (several are recomputed every frame by `Card:update`), and `counters` = `tarots_used`, `planets_used_unique`, `starting_deck_size`, `playing_cards`, `probabilities_normal`. The installed mod must match the fork: without them Steel, Stone, Cloud 9, Erosion, Fortune Teller and Satellite fall back to defaults.

## Checking a backend against the real game

`sim/host.py` runs the game's own Lua headless (game's `lua51.dll`, LÖVE and Lovely stubbed; `SIM_UNLOCK_ALL=1` unlocks the profile) and serves the fork's API; `sim/compare_sims.py RECORD PORT_A PORT_B` replays a request log against two servers and diffs every view field. Use it to check the Jackdaw adapter or a fork change field by field.

## Mod and game files

- Installed mods: `C:\Users\Tyler\AppData\Roaming\Balatro\Mods\` (`balatrobot-1.4.1`, `Steamodded`, `lovely`, `seed-fix`).
- Lua game dump: `...\Mods\lovely\game-dump`.
- Upstream balatrobot is `coder/balatrobot`; never file issues there. Fixes go in the DrLatBC fork.

## Compiled scoring kernel (`kernel/`, Rust)

The only scorer. `domain/scoring/kernel.py::KernelScorer` is the one module that talks to `jackpotts_kernel`; `score_hand`, `score_hand_detailed`, `enumerate_hands`, `best_hand`, the shop's sample scoring (`score_many`) and `RoundSearch.best_totals` (the discard Monte Carlo) all go through it. The bot stops at import when the kernel isn't built. CPython only.

- Split: Python decides what depends on the lineup alone (`joker_effects/roster.py` for active jokers and copy targets, `parsers.py` for a joker's numbers, `cards.py` for a card's numbers); Rust does everything per hand (`kernel/core/src/{card,hands,jokers,lineup,search}.rs`). A joker's scoring lives in `jokers.rs`: `TABLE` rows, `card_effect` for per-card jokers, one `match` arm in `joker_effect` for the rest, and that key also goes in `OWN_LOGIC` so `joker_phases()` (the shop sim's "does it score" check and roster-order phases) knows it.
- `tests/test_kernel_cases.py` checks the kernel against `tests/kernel_expected.json` (2,401 generated cases the Python scorer and the kernel agreed on before the Python was removed) and `tests/joker_phase_expected.json`. A scoring fix that changes an answer on purpose updates those entries in the same change; the live game decides who is right (`/mismatch`).
- Rebuild after any change under `kernel/`: from `kernel/py`, `maturin develop --release` with `VIRTUAL_ENV` set to the repo's `.venv`. A process that has the kernel loaded locks the `.pyd`, so stop batches and bots first. In tool shells cargo is in `~/.cargo/bin`.
- Build with the default MSVC toolchain: `powf` then uses the same C runtime `pow` as CPython, which Bloodstone's expected value and the play-order score rely on.
- Known gaps carried over from the Python scorer: with no jokers at all, Red Seal retriggers are not counted and the search ignores held Steel cards.
