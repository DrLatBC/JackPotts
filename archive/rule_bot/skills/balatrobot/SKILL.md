---
name: balatrobot
description: Navigate, change and debug the JackPotts Balatro bot codebase (C:\github vs\balatro). Use when modifying bot behaviour or decision logic, fixing a scoring or joker-effect bug, tracing where something lives, running a single game, or changing what the bot sends to the dashboard (payload, buffering, batch lifecycle). Batches go to /batch, tests to /test, DB analysis to /tune, numeric dials to /knobs, estimate-vs-actual divergence to /mismatch.
---

# Balatro bot: codebase

```
Balatro + Lovely + DrLatBC balatrobot mod (C:\github vs\balatrobot)
   ↓ JSON-RPC over HTTP   (server: the fork's `balatrobot serve`)
bot.py → engine.py → rules/ → domain/policy/ , domain/scoring/ , joker_effects/
   ↓ game results
dashboard_client.py → JackPotts API (separate repo C:\github vs\jackpotts-dashboard)
```

Per tick: `adapt_state()` (infrastructure/state_adapter.py) → `Snapshot` → `RoundContext.from_snapshot()` (context.py) → `RuleEngine.decide(state)` iterates rules by priority, first match fires → `Rule.action()` returns an `Action` → `action.to_rpc()` → client call.

Game mechanics, rule priorities and card/joker rules: repo `CLAUDE.md` (authoritative). Balatro's own Lua source: `C:\Users\Tyler\AppData\Roaming\Balatro\Mods\lovely\game-dump` — read it for how the game really computes an effect.

## Routing

| Need | Read |
|---|---|
| Which file owns X | [code-map.md](references/code-map.md) |
| Discard ranking, CardProtection, Idol target, mod-side fields | [internals.md](references/internals.md) |
| Bot → dashboard flow, payload, client API, repo split | [dashboard-pipeline.md](references/dashboard-pipeline.md) |
| Run a batch, supervisor, logs | `/batch` |
| Write or run tests | `/test` |

## Run one game

```
balatrobot serve --port 12346          # the fork's CLI from this venv, never uvx
balatro-bot --port 12346 --start       # flags: --deck --stake --seed --games N --verbose --log PATH --explore R
```
Ports must match; a mismatch fails silently. Multi-instance runs go through the supervisor (`/batch`).

## Debug loop

1. Reproduce small: a seed (`--seed`) or a forced boss (`tests/integration/test_boss.py`).
2. Read the code path before changing it.
3. `bot_log/<port>/scoring_NNN.log` has the per-hand chip/mult breakdown.
4. Add targeted logging, re-run.
5. Scoring, joker-effect or hand-evaluation fixes get a unit test (`/test`).

## Gotchas

- Joker effects are order-dependent: chips → mult → xmult mirrors Balatro's eval order.
- Boss debuffs live in `context.py` (mutations); the scorer's own blind handling (The Hook, The Tooth, The Ox lock) is in `domain/scoring/kernel.py` and `kernel/core/src/jokers.rs`. Start there for boss bugs.
- Blueprint/Brainstorm are evaluated per card in the joker pipeline, not as a static copy. Bug-prone.
- Hands refill on a new blind: re-inject specific cards after `client.call("select")`.
- New game-state fields need the fork's Lua serializer (`src/lua/utils/gamestate.lua` in the balatrobot fork) and the Jackdaw adapter (`sim/jackdaw_adapter/fork_view.py`); check both when a field looks wrong.
- Joker numbers come from `value.current` (`joker_effects/live_values.py`), never description text: see internals.md. A new joker whose shown value is computed needs a formula there.
