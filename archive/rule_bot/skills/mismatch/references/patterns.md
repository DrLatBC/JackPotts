# Mismatch patterns

| Pattern | Signature | Likely cause |
|---|---|---|
| One joker over-estimates | high joker lift, diff negative, same joker in every example | effect applied unconditionally; a suit/rank/face/hand-type gate isn't checked |
| One hand type over-estimates | hand-type rate > 2x | wrong scoring-card set for that hand (`_scoring_cards_for`) |
| Debuffed cards involved | `debuff=True` in the dump, boss blind on the line | a joker effect doesn't filter debuffed cards (`card_chip_value` already returns 0) |
| Scaling joker under-estimates | diff positive, Madness/Constellation/etc. present | parser missed the "Currently X" value, used a stale one |
| Enhancement lift | STONE / WILD / GOLD / BONUS high | enhancement path: Stone breaks flush, Wild counts all suits, Gold pays at round end not when scored |
| Edition lift | HOLO / POLY / FOIL > 3x | card edition mis-stacked with joker xmult |
| Retrigger-heavy | Dusk, Seltzer, Hanging Chad, Sock and Buskin, many cards | the kernel's per-card trigger count is wrong (`triggers=` in the dump; `lineup.rs` card loop) |
| Ability parse miss | one joker, `parsed=` ≠ `ability=` | `parse_effect_value` regex doesn't match the current effect text (static / "Currently" / decay formats) |
| Boss lift > 3x | one blind dominates | boss mutation missing from the estimate (Flint halving, Arm level loss, Pillar replay exclusion, ...) |
| Conditional reset/decay | Ride the Bus + face cards, Gros Michel / Cavendish | reset or decay not modelled |

## Forensic dump (lines after a mismatch line)

```
<hand> [cards] scoring=[...](n) | base: c/m | pre-joker: c/m | jokers: [Name(+Xc, xY, +Zm)] | final: c/m | enhs= seals= eds= | blind= ante= hands_left= | est= actual= MISMATCH(diff=)
  hand_level[<hand>] = {...}
  scoring_ctx: base= pre_joker= post_joker= total=
  card[i] <rank> <suit> (SCORING) | chips= mult= xmult= triggers= | enh= ed= seal= debuff= perma= | raw_mod=
  held[i] <rank> <suit> | enh=
  joker[i] <key> | rarity= ed= | ability={...} | parsed={chips, mult, xmult} | effect=<text>
  PRE_PLAY chips_in_round= / POST_PLAY chips_in_round=, delta=
```

## Where to look

Paths under `src/balatro_bot/`:
- `kernel/core/src/jokers.rs` — the joker's effect (`TABLE` row, `card_effect`, or its `joker_effect` arm); `lineup.rs` — card triggers, held-in-hand phase, Midas Mask / Vampire (repo root, not under `src/`; rebuild after a fix)
- `domain/scoring/kernel.py` — what Python hands the kernel (joker numbers, card records, blind settings)
- `joker_effects/parsers.py` — `parse_effect_value`
- `scaling.py` — the joker's `ScalingProfile`
- `domain/scoring/classify.py` — `_scoring_cards_for`
- `context.py` — boss mutations; the kernel's `Blind` (`jokers.rs`) covers The Hook and The Tooth
- Mod-side field wrong or missing: the fork's `src/lua/utils/gamestate.lua` (`C:\github vs\balatrobot`)
