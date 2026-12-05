# JackPotts DB schema

Source of truth: `C:\github vs\jackpotts-dashboard\app\models.py`. Enum values below are what the data holds; re-check with `SELECT col, count(*) ... GROUP BY 1` when it matters.

Every `game_*` table and `rounds` join on `game_id → games.id`; `games.batch_id`, `instances.batch_id` and `batch_value_maps.batch_id` → `batches.id`. Filter by batch with `JOIN batches b ON b.id = g.batch_id WHERE b.batch_number = N`.

## batches
One per supervisor run.

| Column | Notes |
|---|---|
| id | PK |
| batch_number | human-facing, unique |
| started_at / finished_at | timestamptz; finished NULL while running |
| num_instances, games_per_inst | |
| decks | deck name(s) |
| stake | WHITE, RED, ... |
| total_games, total_wins | aggregated at finish |
| status | finished, running, abandoned, failed |
| code_version | bot commit hash, `-dirty` suffix if modified |

## instances
Live supervisor slot state (heartbeat).

| Column | Notes |
|---|---|
| batch_id, port, name, deck | unique (batch_id, port) |
| state | running, done |
| games_completed, games_total, wins, restarts, last_reason | |
| explore_rate | fraction of shop/pack decisions explored; 0 = greedy baseline |
| updated_at | |

## games
One per completed game.

| Column | Notes |
|---|---|
| batch_id, instance_port | |
| seed, deck, stake | seed reproduces the run |
| win | reached ante 9 |
| final_ante, final_round | |
| actions, rerolls | |
| packs_bought, packs_opened, pack_picks, pack_skips | |
| final_money, final_jokers | final_jokers = comma-separated names |
| total_hands, total_discards | |
| played_at | |
| log_text | full game log, wins only, large |
| death_blind, death_deficit | blind that killed the run and `needed - scored`; NULL on win |
| final_deck | jsonb `{total, ranks, suits, enhancements}` count maps |

## rounds
One per blind attempted.

| Column | Notes |
|---|---|
| ante, blind_name, is_boss | blind_name: "Small Blind", "Big Blind", boss name |
| scored, needed | bigint chips |
| won, hands_used, discards_used | |

## game_jokers
One row per joker encountered in a game.

| Column | Notes |
|---|---|
| joker_name | display name |
| in_final_roster | held at game end |
| buy_ante, sell_ante | sell NULL = kept to the end |
| final_chips, final_mult, final_xmult | scaling values at end |
| source | shop, pack, other (tarot/spectral/joker effect), NULL = game ingested before sources were recorded (those games list shop buys only; pack jokers appear only if still held) |

Shop-purchase counts (to compare against shop offers): `source IS NULL OR source = 'shop'` (dashboard constant `SHOP_BOUGHT`).

## game_shop_events

| Column | Notes |
|---|---|
| ante | |
| event_type | offer, buy, sell, reroll, pick, skip (pick/skip = choices inside an opened pack) |
| item_name | |
| item_type | joker, pack, voucher, tarot, planet, consumable, default, NULL |
| pack_type | on pick/skip; mostly NULL or SMODS_BOOSTER_OPENED, so it doesn't identify the pack kind |
| cost, money_after | |

## game_shop_offers
Shop roster on each visit and after each reroll: what was offered, not just bought.

| Column | Notes |
|---|---|
| ante, round, shop_visit_seq, money | seq increments per visit within a game; money on entry |
| items | jsonb array `{key, set, label, cost, slot, rarity, edition}`; set ∈ JOKER, TAROT, PLANET, VOUCHER, BOOSTER; slot ∈ shop, voucher, pack |

## game_pack_offers
Every pack opened (bought, tag, joker effect).

| Column | Notes |
|---|---|
| ante, round, pack_seq | |
| pack_state | game state when opened: recent games are almost all SMODS_BOOSTER_OPENED; older rows have TAROT_PACK, PLANET_PACK, ... Pack kind: `items[].set` or game_decisions `detail->>'rule'` |
| items | jsonb array `{label, set, rank, suit, enhancement, edition, seal}` |

## game_decisions
One per shop or pack choice the bot made: the state, the options it scored, what it picked. Built by `record_decision` in `src/balatro_bot/bot_logging.py`.

| Column | Notes |
|---|---|
| seq | action count at decision time (matches game_actions.seq ordering) |
| kind | shop, pack |
| game_state | SHOP or the pack state |
| policy | greedy, explore |
| continuation | true = a later step of an already-committed multi-step shop plan (no new choice) |
| chosen_idx | index into the ranked options; shop always 0 (chosen plan is listed first); pack NULL = skipped |
| action | jsonb `[method, params]` sent to the game |
| money_before, money_after | |
| error | RPC error text, else NULL |
| state | jsonb: money, ante, round, shop_visit_seq / pack_seq, jokers `[{key, edition, stickers, sell, effect, chips, mult, xmult}]`, joker_limit, consumables, consumable_limit, vouchers, hand_levels (level > 1 only), deck `{total, ranks, suits, enhancements, seals}`, blinds `[{name, status}]`, shop or pack items |
| detail | jsonb. Shop: `n_candidates`, `candidates` (top 8: `{desc, value, steps}`, chosen first), `budget {phase, reserve, spend_ceiling, scoring_agg, speculative_agg}`, `roster_scores [{key, ev, sell, effective}]`. Pack: `rule`, `pack_state`, `options`, `reason`. Exploring slots add `explore_rate`, `propensity` (probability the taken option was chosen), `lean` (run lean `{hands, suits, ranks}` once set) |

## game_ante_snapshots
State at the start of each ante.

| Column | Notes |
|---|---|
| ante, money, deck_size | |
| joker_roster | jsonb array `{name, chips, mult, xmult}` |
| hand_levels | jsonb `{hand_type: level}` |
| deck_snapshot | text |
| strategy | text description |

## game_hand_scores
Every hand played.

| Column | Notes |
|---|---|
| seq, ante, blind_name, hand_type | |
| base_chips, base_mult | pre-joker |
| final_chips, final_mult, total_score | post-joker |
| joker_contributions | jsonb per-joker breakdown |

## game_hand_types
`(game_id, hand_type)` unique, `count` = times played.

## game_consumables
`(game_id, name)` unique, `consumable_type` ∈ tarot, planet, voucher, `count` = times used.

## game_earnings
One row per dollar event. Answers "how much did Rocket/Golden/Cloud 9 earn": `SUM(dollars) GROUP BY joker_key`.

| Column | Notes |
|---|---|
| entry_id | Lua-side order within game |
| round, ante | |
| source | blind, hands, interest, joker, joker_trigger, gold_seal, lucky, bottom |
| dollars | signed; rentals/Hex negative |
| joker_key | e.g. j_golden; set for joker / joker_trigger |
| tag_key | set for tag payouts |
| phase | round_eval, scoring, play |
| raw_name | original round-eval row name (joker1, blind1, bottom, ...) |
| enhancement, seal, rank, suit | card-sourced rows only |

## game_tags
`ante, round, tag_key` (e.g. tag_investment), `tag_name`.

## game_blind_decisions
One per BLIND_SELECT choice.

| Column | Notes |
|---|---|
| ante, round, blind_name, blind_target, is_boss | |
| action | select, skip |
| money_at_decision, joker_count | |

## game_actions
Every bot action.

| Column | Notes |
|---|---|
| seq | order within game |
| game_state | SELECTING_HAND, SHOP, BLIND_SELECT, ... |
| action_type | play, discard, buy, sell, select, reroll, use, pack, rearrange, cash_out, next_round |
| detail | jsonb action payload |
| ante, blind_name, chips_before/after, money_before/after | |

## batch_value_maps
One per batch: the joker value-map snapshot taken at batch start (`scenarios`, `rows` jsonb).
