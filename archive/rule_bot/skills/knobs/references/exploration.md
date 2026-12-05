# Exploration knobs

Paths relative to `src/balatro_bot/`.

Exploring instances sometimes take a runner-up shop plan or pack pick instead of the greedy one, and stamp each decision record with `policy` and `propensity` so a learner can reweight. The first explored pick that points somewhere sets the run's lean, which then biases every `compute_strategy` for the rest of the run.

| Knob | Where | Value | Controls |
|---|---|---|---|
| `--explore-rate` | `supervisor.py` argparse | 0.15 | Fraction of shop and pack decisions an exploring instance explores |
| `--explore-instances` | `supervisor.py` argparse | 0 | How many instances explore (first N slots); the rest are the greedy baseline. Needs a single `--deck` |
| `--explore` | `cli.py` (per instance) | 0.0 | Rate passed by the supervisor; calls `exploration.configure` |
| `TOP_K` | `domain/policy/exploration.py` | 5 | Pool size: uniform pick among the top K value-ranked options |
| Propensity | `Explorer.choose` | greedy `(1 - rate) + rate / k`; other `rate / k` | Logged probability of the option taken |
| `LEAN_FLOOR` | `strategy.py` | 3.0 | `_apply_lean`: each lean entry is lifted by `max(channel top score, 3.0) × weight / top_weight` |

Pools:

| Decision | Pool | Exclusions |
|---|---|---|
| Shop (`shop_evaluator._explore_plan`) | greedy + other candidates by `net_value` | `RearrangeJokers` plans never enter; a tick whose greedy is a reorder doesn't explore; once a lean exists, items whose `card_lean` conflicts are dropped |
| Packs (`rules/packs.py _explore_pick`) | greedy + scored options up to `top_k` | skips are never explored; options needing targets join only when the hand has targets; lean conflicts dropped |

Lean (`strategy.card_lean`): hands/suits/ranks from `JOKER_HAND_AFFINITY`, `JOKER_SUIT_AFFINITY`, `JOKER_RANK_AFFINITY`, archetype contributions × member weight, planet hand (+1.0), suit-convert tarot suit (+1.0). Set only when the explored (non-greedy) shop item or pack card carries one; `Explorer.reseed` clears it at run start and seeds the RNG from the game seed. The lean is applied before composites, so leaning 3oK also lifts Full House.

Tuning: raise `--explore-rate` or `TOP_K` for more coverage of runner-up options (noisier play on exploring instances); raise `LEAN_FLOOR` to commit harder to an explored direction.
