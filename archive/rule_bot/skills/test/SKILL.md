---
name: test
description: Write and run tests for the JackPotts Balatro bot. Use for pytest unit tests (scoring math, hand classification, joker effects, boss transforms, policy and shop logic, characterization snapshots) and standalone integration scripts against a live balatrobot server (estimate-vs-actual scoring checks, forced bosses, bot decisions, bucket scaling tests). Covers fixtures, harness helpers, card/joker keys and test gotchas.
---

# Tests

| System | Location | Runner | Needs game |
|---|---|---|---|
| Unit | `tests/test_*.py` | `pytest` | no |
| Integration | `tests/integration/test_*.py` | `python <script>` | yes, live balatrobot server |

Unit tests validate scoring, classification and policy on fake data. Integration scripts play against a real game and compare the bot's estimate with the game's score.

## Run

```
pytest                                   # all unit tests (integration ignored by pyproject addopts)
pytest tests/test_scoring_accuracy.py
pytest -k flush -v
python tests/integration/test_force_boss.py --start-server       # launches its own server on TEST_PORT (12846)
python tests/integration/test_acrobat.py --port 12346             # against a running server
python tests/integration/test_boss.py "The Hook" --port 12346
```

`--start-server` / `start_server()` runs the fork's CLI from the venv (`SupervisorConfig.balatrobot_path` + `serve --headless --fast`), the same server the supervisor uses, waits for health and kills it at exit. From a Claude session, launch the script outside the desktop app's sandbox or Lovely crashes (see `/batch`).

Default scope: targeted tests for what changed. Full suite when asked.

## Routing

| Need | Read |
|---|---|
| Fixtures, unit patterns, import paths, signatures | [unit.md](references/unit.md) |
| Integration boilerplate, harness and diagnostics helpers, buckets, card keys | [integration.md](references/integration.md) |

## Gotchas

- Integration scripts never run under pytest.
- Four Fingers / Shortcut / Smeared change classification: pass `four_fingers=True` etc. to `classify_hand()` and `_scoring_cards_for()`.
- `score_hand_detailed` needs the full context (money, discards_left, hands_left, joker_limit, blind_name, deck_count, idol_rank/suit...); omitting it mismatches Bull, Blue Joker, Supernova, Idol and friends.
- Hands refill on a new blind: after `force_boss` + `select`, re-inject cards if the test needs specific ones.
- `wait_for_state` auto-advances through BLIND_SELECT, SHOP, ROUND_EVAL; don't advance by hand around it.
- Wrap `take_screenshot` in `try/except Exception: pass`; it can time out.
