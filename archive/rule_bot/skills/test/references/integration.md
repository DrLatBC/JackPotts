# Integration tests

```
tests/integration/
├── conftest.py               adds support/ to sys.path
├── support/harness.py        server lifecycle, game setup, fast-forward, injection, bosses
├── support/scoring_diagnostics.py   estimate vs actual, dumps
├── support/bucket_defs.py    bucket configs for test_hook_scaling.py
└── test_*.py                 ~35 scripts (force_boss smoke, boss runs, joker cases, scoring regressions)
```

`TEST_PORT` = supervisor base port + 500 (12846). Scripts take `--port`, `--seed`, and usually `--start-server` (launches the fork's `balatrobot serve` on TEST_PORT).

## Boilerplate

```python
#!/usr/bin/env python3
"""Test <what>.  Usage: python test_name.py [--port PORT] [--seed SEED]"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "support"))

from balatrobot.cli.client import BalatroClient
from balatro_bot.domain.scoring.classify import classify_hand, _scoring_cards_for
from balatro_bot.domain.scoring.estimate import score_hand_detailed
from harness import TEST_PORT, ensure_server, stop_server, setup_game_full
from scoring_diagnostics import dump_hand_detail


def run_case(client, label, seed, joker_keys, card_configs=None):
    card_configs = card_configs or [{"key": k} for k in ("S_K", "H_K", "D_3", "C_4", "S_5")]
    state = setup_game_full(client, seed, joker_keys=joker_keys, card_configs=card_configs)
    hand = state["hand"]["cards"]; jokers = state["jokers"]["cards"]; rnd = state.get("round", {})
    idx = list(range(min(5, len(hand))))
    played = [hand[i] for i in idx]; held = [c for i, c in enumerate(hand) if i not in idx]
    name = classify_hand(played); scoring = _scoring_cards_for(name, played)
    detail = score_hand_detailed(
        name, scoring, hand_levels=state["hands"], jokers=jokers,
        played_cards=played, held_cards=held, money=state.get("money", 0),
        discards_left=rnd.get("discards_left", 0), hands_left=rnd.get("hands_left", 1),
        joker_limit=state.get("jokers", {}).get("limit", 5),
    )
    pre = rnd.get("chips", 0)
    actual = client.call("play", {"cards": idx}).get("round", {}).get("chips", 0) - pre
    diff = actual - detail["total"]
    print(f"  [{'MATCH' if diff == 0 else 'MISMATCH'}] {label}: est={detail['total']:,} actual={actual:,} diff={diff:+,}")
    if diff:
        dump_hand_detail(detail, played, held, scoring, jokers, state, pre, actual)
    return diff


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=12346)
    p.add_argument("--seed", default="TEST001")
    a = p.parse_args()
    client, proc = ensure_server(a.port)
    try:
        diffs = [run_case(client, "baseline", a.seed, []), run_case(client, "with X", a.seed, ["j_joker"])]
        sys.exit(1 if any(diffs) else 0)
    finally:
        if proc:
            stop_server(proc)


if __name__ == "__main__":
    main()
```

## Harness (`support/harness.py`)

| Function | Does |
|---|---|
| `ensure_server(port, **kw)` | connect to a running server or start one → `(client, proc or None)` |
| `start_server(port, headless=True, fast=True)` / `stop_server(proc)` | launch / kill a server |
| `setup_game(client, seed, deck=, stake=)` | menu → start → SELECTING_HAND |
| `setup_game_full(client, seed, joker_keys=, card_configs=, hands_left=, deck=, stake=)` | fresh game, sell starting jokers, discard hand, inject jokers/cards. The usual entry point |
| `wait_for_state(client, targets, max_tries=40)` | poll to a state, auto-advancing BLIND_SELECT/SHOP/ROUND_EVAL |
| `beat_blind_fast(client, state)` | set chips huge, play → instant win |
| `cheat_win_if_needed(client, blind_name)` | cheat past a stuck blind |
| `advance_to_boss_select(client, target_ante)` | set ante, clear SB+BB, arrive at boss select |
| `advance_through_post_blind(client)` | ROUND_EVAL → SHOP → next blind |
| `force_boss(client, name)` → bool | set the boss via API and verify; `BOSS_KEYS` name→key, `BOSS_MIN_ANTE` name→ante |
| `get_current_blind(state)` → (name, key), `get_boss_name(state)`, `is_boss_blind_select(state)` | |
| `inject_jokers(client, keys)` → failed keys | replace jokers |
| `inject_god_mode(client, power_jokers=None, pluto_levels=30)` | High Card levels + power jokers |
| `inject_god_mode_complex(client, saturn_levels=15)` | Straight levels + 9 editioned jokers |
| `setup_god_mode_ante8(client, seed)` | god-mode game at ante 8 |
| `inject_milk_trigger(client)` | add Green Joker |
| `burn_discards(client, target_discards=20)` | repeat discards to advance discard trackers |
| `set_ante(client, ante)`, `snapshot_jokers(state, track_keys)`, `take_screenshot(client, label)` | |

`setup_game_full` args: `joker_keys=["j_hiker"]` or `[{"key": "j_hiker", "edition": "POLYCHROME"}]`; `card_configs=[{"key": "H_T", "enhancement": "WILD", "edition": "FOIL", "seal": "RED"}]`; `hands_left` via the `set` API.

## Diagnostics (`support/scoring_diagnostics.py`)

`fmt_card(c)` → `"K♠[WILD/FOIL]"`, `fmt_joker_ability(j)`, `dump_hand_detail(detail, played, held, scoring, jokers, state, pre_chips, actual)`, `dump_joker_diff(pre, post)`, `play_hand_and_score(client, state, play_indices, blind_name="")` (play + compare → result dict), `build_snapshot(state, params, hand_name)`, `score_snapshot(snapshot)` → `(detail, scoring_cards)`.

## Test shapes

1. **Scoring accuracy**: `setup_game_full` with jokers + known cards, play, compare, dump on mismatch.
2. **Boss**: `advance_to_boss_select(ante)` → `force_boss("The Hook")` → `client.call("select")` → `wait_for_state(client, {"SELECTING_HAND"})` → play by hand or `run_bot(client, engine, start_game=False)`.
3. **Decision**: build the state, call the engine's `decide(state)` or `run_bot`, assert the action.
4. **Bucket scaling**: add to `bucket_defs.py`, run `python tests/integration/test_hook_scaling.py --bucket F --start-server`:
   ```python
   "F": {"label": "Hook + Blackboard", "boss": "The Hook", "jokers": ["j_blackboard"],
         "track_keys": ["j_blackboard"],
         # optional: "ante": 3, "no_god_mode": True, "burn_discards": True
   },
   ```

## Keys

Cards `{suit}_{rank}`: suits H D C S, ranks 2-9 T J Q K A (`H_K`, `S_T`, `D_A`). Jokers `j_` prefix (`j_four_fingers`, `j_blueprint`). Bosses by display name via `BOSS_KEYS`.
