# Move interface

Status: done (2026-12-05). Proof: all 18 snapshot sections identical before and after; two runs of the old code matched each other. One trap on the way: PPO's update matched only once the value head was taken before the item and card heads again, since the gradients reaching the run token sum in the order its uses are built.

## Problem

How likely the policy finds a move (its log-probability) is worked out by three walks of the same three heads, type, then item, then cards:

- play: `rl.model.act` and its private `_complete` pick a move (likeliest, or drawn with a generator) and keep its log-probability;
- learning: `rl.train.heads` (imitation) scores every head against the stored move, and `rl.ppo.scored` sums those into a log-probability with entropy and value;
- a given move: `rl.model.complete` (branch play's seal branches) takes a move's log-probability, filling in its cards.

Five tests exist only to check play and learning agree. Branch play's forced moves rebuild the type head and call the private `_complete`, since `complete` cannot take a move given only its type. Checkpoints are saved and loaded by `rl.train` (the imitation trainer), so ppo, evaluation, the stream and the noise-scale measurement import it, while the widening of older saves (`ADDED`, `widen_inputs`, `widen_optimizer_state`) sits in `rl.model`. A new `Policy` does not know its own settings; only a loaded one has `config`.

## Decisions

1. `rl/model.py` is the one interface, as functions:
   - play, no gradients: `act`, `choose`, `weigh`, and `complete(model, prep, idx, moves)`, where a move may give only its type (the likeliest item and cards are filled in) or its type and item (the likeliest cards). Branch play's forced moves call `complete`.
   - learning: `heads` (each head's scores and the stored move's labels, for imitation) and `scored` (log-probability, entropy, value, for PPO), moved from `rl.train` and `rl.ppo`.
   - both sides run one private walk of the heads that either picks each choice or takes the one it is given.
2. Checkpoints live in `rl/model.py` beside the widening rules: `save_model`, `load_model`, `save_optimizer`, `load_optimizer` (which widens an older optimizer state). `Policy` records its own settings (`config`) when built, so callers no longer pass them.
3. Saved checkpoints (`latest.pt`, `u#####.pt`, `start.pt`, `optim.pt`, the copies in `rl/data/models/`) load as before, no conversion. The file keeps its keys and version check; new saves record all four network settings (width, layers, heads, dropout) instead of the two given.
4. The five agreement tests stay, as the contract that a move's log-probability at play is the one learning recomputes. New tests: a move given only its type, or type and item, is filled in as the policy would; a checkpoint saved and loaded keeps its settings and outputs; an older optimizer state loads into a widened network.

Legality and masks (`set_groups`, `card_query`, `entity_mask`) are called, not changed: candidate 6 owns them.

## Proof

`snapshot.py` (scratchpad) on cardsense's `latest.pt` and `u00098.pt`, s2's older `start.pt` and cardsense's `optim.pt`, before and after: the loaded weights and optimizer moments; learning's log-probability, entropy and value on the five fixture games; imitation's heads and loss and the agreement report; likeliest and seeded drawn moves with log-probabilities and values; `weigh` on every 97th example; `complete` on the stored moves with cards left out; every legal type of every example filled in (branch play's forced moves); self-play with the real model; one PPO `update` and one `one_step` (with check and pull) from the same start; a branch play batch; twelve imitation training steps. Two runs of the old code matched each other exactly; old and new must too.
