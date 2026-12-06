# Scoring

Jack Potts fully simulates Balatro's scoring pipeline before picking a hand. Measured accuracy against the game's actual chip totals sits at **99.89%** across our integration test corpus.

## Pipeline

```
base chips + mult from hand type
  + per-card chips  (rank value + enhancement bonuses)
  + joker chip effects
  --> chip total

  × mult accumulators (joker +mult, edition +mult, enhancement +mult)
  × xmult accumulators (joker xMult, edition Polychrome, Glass, …)
  --> final score
```

Joker effects are applied in left-to-right order, which matches the game. The pipeline is the compiled Rust kernel (`kernel/`): `kernel/core/src/lineup.rs` runs the per-card, held-in-hand and joker phases, and `jokers.rs` holds each joker's effect. Python (`domain/scoring/kernel.py`) hands it the lineup: active jokers and copy targets (`joker_effects/roster.py`), each joker's numbers and each card's.

## Card rules

Handled in `domain/scoring/`:

- **Enhancements**: Bonus (+30 chips), Mult (+4 mult), Wild (any suit), Steel (x1.5 mult when held), Glass (x2 mult, may shatter), Gold (+$3 at round end if held), Lucky (RNG mult/money), Stone (+50 chips, no rank/suit, always scores).
- **Editions**: Foil (+50 chips), Holographic (+10 mult), Polychrome (×1.5 mult), Negative (+1 joker slot).
- **Seals**: Gold (+$3 on score), Red (retrigger), Blue (planet on round end if held), Purple (tarot on discard).
- **Retriggers**: Seltzer, Hanging Chad, Dusk, Sock and Buskin, red seals, Hack.

## Boss blinds

The game's round rules are set once per decision by `RoundSearch.from_snapshot` (`domain/policy/round_search.py`), which the model's play previews and play order (`rl/scoring.py`, `rl/ordering.py`) use. A disabled boss sets none of them.

| Boss | Handling |
|------|----------|
| The Flint | Halve all hand levels |
| The Arm | Lower hand levels |
| The Eye | Hand types already played this round are excluded |
| The Mouth | Once the round's first hand is played, only its type |
| The Psychic | 5-card minimum |
| Cerulean Bell | The highlighted card is in every play |
| The Ox | This round's most played hand, for the scorer's money loss |

Before The Mouth's first hand any type may be played, so every play is previewed. The suit bosses (The Head, The Club, The Window, The Goad) reach the scorer as each card's own debuff flag, which the game sets. The scorer's own blind effects (The Hook, The Tooth, The Ox) are in `domain/scoring/kernel.py` and `kernel/core/src/jokers.rs`.

## The Idol mod patch

Upstream balatrobot does not expose `G.GAME.current_round.idol_card` — The Idol's per-round target rank+suit. Without it, The Idol's ×2 mult couldn't be predicted and scoring diverged from actuals on ~99% of hands with The Idol active.

Jack Potts ships with a patch on the [DrLatBC/balatrobot](https://github.com/DrLatBC/balatrobot) fork (`main` branch). The patch adds `round.idol_card = {rank, suit}` to the gamestate serializer in `src/lua/utils/gamestate.lua`. The bot threads this through `Snapshot -> RoundSearch -> KernelScorer` to the Idol's per-card effect in `kernel/core/src/jokers.rs`, applying ×2 mult per matching scored card.

When upstream merges changes to `gamestate.lua`, verify the idol_card block survives.

## Hand enumeration

`domain/scoring/search.py` enumerates every selection of one to five cards through the kernel (`enumerate_hands`), best first. Every caller goes through the round search (guard test in `tests/test_round_search.py`).
