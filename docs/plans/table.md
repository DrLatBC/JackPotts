# Table

Status: done (2026-12-05). Proof run on cardsense u00067 (12 evaluation seeds plain, endless and in hand order; a self-play collect, whole games and a branch play, each with the default reward and with win 6, endless 1, overkill 0.02 by ante): every reward, log-probability, value, advantage, branch decision and row matched. The only differences were the agreed ones: evaluation steps on runs played into endless mode (10 runs, each longer), and `endless ante` / `endless cut` on training rows won into endless mode (5 runs). Self-play and branch cut text reads `not ported: ...` as evaluation's does. `noise_scale` now builds its reward from the run's saved arguments, so it includes overkill by ante.

## Problem

Self-play (`rl/selfplay.py`), evaluation (`rl/evaluate.py`) and branch training (`rl/branch.py`) each play a run in Jackdaw with their own copy of one step loop: put a play in the bot's order, step the engine, cut the run on a refused move, check for a decision point with no legal action, and build the end-of-run row with the ante capped at 9 and a cut reason. The copies differ:

| | Refused move | Endless win | Row |
|---|---|---|---|
| self-play | `on_refusal="truncate"`, reason from `info` | kept, no endless ante | seed, won, ante, steps, points, cut |
| evaluation | `on_refusal="raise"`, caught | kept, endless ante and cut | seed, won, ante, steps (at the win), cut, extras |
| branch | `on_refusal="truncate"`, reason from `info` | kept, no endless ante | won, ante, cut, then seed, steps, points, start |

The stream (`rl/stream.py`) caps the ante the same way. The four reward settings (win bonus, endless bonus, overkill, overkill by ante) are separate parameters on `SelfPlay`, `BranchPlay`, the ppo argument dicts, both worker kinds and `noise_scale` (which drops overkill by ante).

## Decisions

1. A **table** (see GLOSSARY.md) is one run played in Jackdaw. `rl/table.py` holds `Table`, `Step`, `Reward`, the ante rule and `WIN_ANTE`, `MAX_STEPS`, `DECK`, `STAKE`.
2. One table holds one run. Self-play, evaluation and branch training keep their own batching of model calls across tables.
3. A table starts from a seed (`Table.start`), a big-starts game (`Table.from_game`) or another table (`table.copy()`); the copy's use of Jackdaw's private fields stays behind it.
4. `table.step(move)` puts a play in the bot's order (unless the table was made with `order_plays=False`, evaluation's `--hand-order`), steps the engine with refusals cut, and returns a `Step`: the transition, the points it earned, whether the run was won on it, and the end-of-run row once the run is over.
5. A refused move, a decision point with no legal action, a step the engine can't take and the step limit all end the run with the reason as its cut. A won run cut short in endless mode keeps its win.
6. The core end-of-run row is seed, won, ante (9 for a win), steps, points, cut, endless ante, endless cut, for every caller; steps and points cover the endless part. Callers add their own fields (evaluation's hands, jokers, beaten blinds, packs and plays, frozen at the win; branch's start).
7. `Reward` is a frozen value: win bonus, endless bonus, overkill, overkill by ante, with `points(transition)` and `end_on_win`. `ppo` builds it once from the run's arguments and the workers get it as one object. The panel and `learning.py` are unchanged.
8. The stream uses only the ante rule. Moving it onto a table (live game adapter, its own refusal rule) is a later step.

## Proof

Fixed seeds with one checkpoint, old code vs new: evaluation (plain, endless, hand order), a self-play collect and whole games, and a branch play, with plain and non-default rewards. Every row, reward and log-probability must match, except the new endless fields and evaluation's steps on runs played into endless.
