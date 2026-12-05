# Dashboard pipeline

## Repo split

| Repo | Owns |
|---|---|
| `C:\github vs\balatro` (bot) | payload shape, buffering, flush, batch lifecycle calls, env config |
| `C:\github vs\jackpotts-dashboard` | API endpoints, DB models (`app/models.py`), migrations, auth, rendering, deploy; its own `CLAUDE.md` and `dashboard` skill |

Live: https://jackpotts.drlat.dev. DB: Postgres `jackpotts` on port 5433. Querying it: `/tune`.

Config: `JACKPOTTS_URL`, `JACKPOTTS_API_KEY` in `.env.local` (loaded by `config.py`). Unset → every client call no-ops.

## Flow

```
supervisor.py setup
  → post_batch_start(num_instances, games_per_inst, decks, stake, batch_number?, code_version?)
      POST /api/ingest/batch/start → (batch_id, batch_number)
  → post_value_map(batch_id, payload)       POST /api/ingest/batch/{id}/value-map (gzip)
  → spawns bots with --dashboard-batch-id

bot.py, per game (run_bot)
  → GameRecorder (game_recorder.py) collects actions, snapshots, hand scores, shop events, decisions, ...
  → post_game(batch_id, data)               buffers in memory, no HTTP
  → _flush_buffer() every FLUSH_INTERVAL (120 s)
      POST /api/ingest/batch/{id}/games/bulk (gzip)
  → flush_games() on exit (atexit); a hard crash loses the unflushed buffer

supervisor.py, every status tick
  → post_instance_states(batch_id, slots)   POST /api/ingest/batch/{id}/instances

supervisor.py finish
  → post_batch_finish(batch_id, status)     flushes, POST /api/ingest/batch/{id}/finish
                                            status "finished", or "abandoned" on abort
```

## Game payload

Built by `GameRecorder.payload` in `game_recorder.py`; `run_bot` posts it.

Scalars: `instance_port, seed, deck, stake, win, final_ante, final_round, actions, rerolls, packs_bought, packs_opened, pack_picks, pack_skips, final_money, final_jokers, total_hands, total_discards, log_text` (wins only).

Arrays (each lands in a DB table, see `/tune` schema): `rounds, jokers, hand_types, consumables, actions_log, ante_snapshots, hand_scores, shop_events, earnings, shop_offers, pack_offers, tags_seen, blind_decisions, decisions`; plus `death_info` (→ games.death_blind/death_deficit) and `final_deck`.

Adding a field: bot payload here, then the dashboard's ingest endpoint + model + migration in the dashboard repo.

## Simulator games: replays, summary-only uploads (ADR 0011)

On the simulator the bot saves each game as a replay (`balatro_bot/replays.py`: seed, deck, stake, simulator version, the requests that changed the game, positions of exploration picks, final ante/round/money) in `bot_log/<port>/replay_<session>.jsonl.gz`, about 650 bytes a game, one gzip member per game. `BalatroClient.recording` collects the requests; `run_bot(..., replays=writer)` writes the record at game over; `cli.py` opens the writer when `client.simulator` is set (the adapter's `health` reply names the simulator and its version).

A game with a replay is uploaded as its summary only: `log_text` is None and `actions_log`, `hand_scores`, `shop_events`, `shop_offers`, `pack_offers`, `decisions` are empty, so the dashboard's `game_actions`, `game_hand_scores`, `game_shop_events`, `game_shop_offers`, `game_pack_offers`, `game_decisions` get no rows for simulator batches and `/tune` questions that need them cannot be answered from the DB for those batches. Upload size drops from ~358 KB to ~11 KB of JSON per game. Live games are unchanged.

Check or rebuild from replays with the simulator's interpreter: `.venv-jackdaw\Scripts\python.exe scripts/replay_check.py bot_log/<port>/replay_<session>.jsonl.gz`. In-process replay goes through `jackdaw.bridge.SimBackend().handle(method, params)`; `sim.game.observation_buffer()` gives Jackdaw's observation at any step.
