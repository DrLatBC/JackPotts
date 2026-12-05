---
name: mismatch
description: Investigate Balatro bot scoring mismatches, where the bot's estimated chips (est=) differ from the game's actual score, for one or more batches. Use when the mismatch rate rises, a joker/enhancement/seal/edition/boss shows high mismatch lift, or a specific hand scored differently than predicted. Ranks suspects from the stats report, pulls per-hand forensic dumps from scoring logs, and hands back root-cause candidates with file:line. Research only; fixes go to /balatrobot after Tyler decides.
---

# Mismatch investigator

Find why `est=` ≠ `actual=` and explain the pattern. Research only: present findings, write no fixes.

## MISMATCH vs MISMATCH_NOISE

`log_played_hand` (`src/balatro_bot/bot_logging.py`) tags each diverging hand:

| Tag | Meaning | Investigate |
|---|---|---|
| `MISMATCH(diff=±N)` | estimator wrong, \|diff\| > 1 | yes |
| `MISMATCH_NOISE(diff=±N, <sources>)` | expected divergence: game rolls dice or Hook picks cards | no |
| `(actual unreliable)` | actual ≤ 0, skipped | no |

Noise sources: `misprint`, `bloodstone`, `space`, `lucky` (Lucky card scored), `rounding` (\|diff\| ≤ 1), and under The Hook: `hook+castle`, `hook+hit_the_road`, `hook+ride_the_bus`, `hook+runner`, `hook+square`, `hook+trousers`, `hook+wee`, `hook+lucky_cat`, `hook+obelisk`, `hook+steel`, `hook+baron`, `hook+smiley`, `hook+blackboard`.

Grep `MISMATCH(diff=` (the `(` excludes noise), never bare `MISMATCH`. The stats report and `stats/scoring.py` already drop noise.

`diff = actual - est`: negative = over-estimate, positive = under-estimate.

## Steps

1. **Report first**: `bot_log/stats_output/batch_<N>.md` → "## Scoring Accuracy" (rate, avg diff, over/under split, bias, magnitude, rate by hand type, lift tables). Missing → `python -m stats <N>`. Compare 3–5 prior batches to tell regression from baseline.
2. **Suspects** from the lift tables: lift × appearances. Joker lift > 3x with many mismatches is usually the cause; enhancement/seal/edition lift points card-side; blind lift points at boss handling; pair/triple combo lift points at interactions.
3. **Examples**: grep the raw `bot_log/<port>/scoring_<N>.log`, read the forensic dump after each line ([greps.md](references/greps.md)).
4. **Hypothesis**: match against [patterns.md](references/patterns.md).
5. **Confirm** on 2–3 of the cleanest examples (fewest cards, fewest jokers): `parsed=` disagreeing with `ability=`, a `debuff=True` card that still contributed, a wrong trigger count.
6. **Check the code** (patterns.md "Where to look"). When a card or joker interaction is ambiguous, ask Tyler rather than guessing from Balatro source.

## Present

1. Mismatch rate vs recent batches.
2. Top 1–3 suspects ranked by lift × appearances.
3. Mechanism: what the estimate does vs what the game does, with file:line.
4. One quoted mismatch line plus the key dump lines.
5. Open questions for Tyler.

Regression hunting: `git log --oneline --since=<last clean batch date>` on `joker_effects/`, `scaling.py`, `domain/scoring/`, `bot_logging.py`.
