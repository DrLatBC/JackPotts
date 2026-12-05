# Legal moves

Status: done (2026-12-05). Proof on 600 replays re-converted from `bot_log` (111,210 decisions, 127,703 card-selecting moves) and 74,652 stored examples from 6 shards: every stored example's batched selections matched; per decision, the new single-view and batched answers agree everywhere (the old ones disagreed on 437 moves, the Eye and Mouth plays `legal_card_sets` didn't mask). The only changes from old to new: the boss mask on all 893 decisions against The Psychic, and 203 bot plays now flagged `BOSS_ZEROED` (198 of fewer than five cards against The Psychic, in 76 games; 5 against The Mouth).

## Problem

Which moves the model may make is decided in several places in `rl/`:

| Rule | Where |
|---|---|
| Card set within bounds, only selectable cards, forced card included | `card_sets` (`features.py`), `Subsets.legal` (`model.py`), `check_legal` (`convert.py`): three copies |
| Aura takes only a card without an edition | `View.selectable` (`features.py`) and `Prepared.card_query` (`model.py`): two copies |
| Boss mask: no play the boss scores 0 while another play scores | built by `zeroed_plays` (`features.py`), applied only by `set_groups` (`model.py`) |
| Refused live moves taken out of the mask | `without` (`stream.py`) |

`check_legal` doesn't know the boss mask. A bot play the boss scores 0 passes conversion, and training then stops on "a stored card selection is not among the legal ones". Today's shards were converted before the mask, so it hasn't happened yet; re-converting 400 replays found one such play in 16,595.

The boss mask covers The Eye and The Mouth but not The Psychic: Jackdaw lets a play of fewer than five cards through and scores it 0, and the model can make it.

## Decisions (Tyler, 2026-12-05)

1. `rl/legal.py` owns every rule above. Numpy only; `model.py` keeps the network.
2. Its interface:
   - `check(view, action)`: why the move is illegal, or `None`. Type, item, bounds, selectable cards, forced card, then the boss mask (`BOSS_ZEROED`).
   - `card_sets(view, type, item)`: every legal card selection.
   - `selections(prepared, idx, rows, types, items)`: the batched form for training and play (was `set_groups` with `card_query`).
   - `zeroed_plays(game, mask)`, `without(view, refused)`, `Subsets`, move here too.
   `View` keeps only data (`card_bounds`, `selectable`, `legal_card_sets` go). One vectorized rule does the work; the single-view calls go through it.
3. A bot play the boss mask leaves out converts with a new flag (`dataset.BOSS_ZEROED`): the game stays whole for playback and the value target, and the example is left out of imitation training like `CAPPED` ones.
4. The stream's refused-move removal moves into `rl/legal.py`.
5. The Psychic joins the boss mask (Tyler: never play fewer than five cards against it). This changes training behaviour: self-play, PPO, evaluation and the stream no longer make a short play against it while a five-card play exists. Unlike The Eye and The Mouth it zeroes plays before the round's first hand.

## Proof

Old code vs new, on 600 replays re-converted from `bot_log` and 6 saved shards:

- per decision and per card-taking option (play, discard, each usable consumable and pack card): every legal selection from the single-view call and from the batched call, the boss mask, and the conversion check;
- per stored example in the shards: the batched legal selections training uses.

Everything must match except: The Psychic's plays (the new mask) and bot plays the boss scores 0 (now flagged, before passed).
