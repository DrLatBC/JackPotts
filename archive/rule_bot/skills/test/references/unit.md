# Unit tests

Config (`pyproject.toml`): `pythonpath = ["src"]`, `testpaths = ["tests"]`, `addopts = "--ignore=tests/integration"`.

## Fixtures (`tests/conftest.py`)

```python
from tests.conftest import card, joker, stone_card, wild_card, debuffed_card
```

| Factory | Returns |
|---|---|
| `card(rank, suit, enhancement=None)` | `Card` |
| `stone_card()` | STONE Card, no rank/suit |
| `wild_card(rank, suit)` | WILD Card |
| `debuffed_card(rank, suit, enhancement=None)` | Card with `state.debuff=True` |
| `joker(key, label="", rarity=None)` | minimal joker dict `{key, label, set, cost}` |

Joker dicts with effect text or ability are built per file; copy the local helper:
```python
def _joker_with_ability(key, ability, **extra):
    j = joker(key); j["value"] = {"ability": ability}; j.update(extra); return j

def _joker_with_effect(key, label, effect):   # tests/test_characterization.py
    ...  # "value": {"effect": "... (Currently X2.5 Mult)"} for parser-driven scaling jokers
```

## Signatures that bite

- `score_hand(hand_name, scoring_cards, hand_levels=None, jokers=None, ...) -> (chips, mult, total)`
- `score_hand_detailed(...)` same args → dict (`total`, `chips`, `mult`, `hand_name`, joker details, ...)
- `classify_hand(cards, four_fingers=False, shortcut=False, smeared=False) -> str`
- `best_hand(hand_cards, hand_levels=None, max_select=5, ..., jokers=None, ...) -> HandCandidate | None` (`hand_name, cards, card_indices, scoring_cards, chips, mult, total, priority`)
- Hand levels: `{"Pair": {"chips": 10, "mult": 2, "level": 1}}`

## Patterns

```python
def test_pair_level3():
    cards = [card("T", "H"), card("T", "S")]
    chips, mult, total = score_hand("Pair", cards, hand_levels={"Pair": {"chips": 40, "mult": 4, "level": 3}})
    assert (chips, mult) == (60, 4)

def test_arm_reduces_level():
    reduced = arm_reduce_hand_levels({"Pair": {"chips": 40, "mult": 4, "level": 3}})
    assert reduced["Pair"]["level"] == 2

def test_joker_effect():
    _, mult, _ = score_hand("High Card", [card("A", "H")], jokers=[_joker_with_ability("j_flower_pot", {...})])
```

Characterization tests (`tests/test_characterization.py`) lock exact current outputs so refactors can't silently change results.

## Imports

```python
from balatro_bot.domain.scoring.classify import classify_hand, _scoring_cards_for
from balatro_bot.domain.scoring.estimate import score_hand, score_hand_detailed
from balatro_bot.domain.scoring.search import best_hand, enumerate_hands, discard_candidates
from balatro_bot.domain.scoring.draws import flush_draw, straight_draw, flush_draw_quality, straight_draw_quality  # + *_draw_quality per hand
from balatro_bot.domain.scoring.base import flint_halve_hand_levels, arm_reduce_hand_levels
from balatro_bot.cards import card_chip_value, card_rank, card_suit, card_suits, is_debuffed, is_joker_debuffed, joker_key
from balatro_bot.joker_effects.parsers import parse_effect_value
from balatro_bot.strategy import compute_strategy
from balatro_bot.domain.models.card import Card, CardValue, CardModifier, CardState
```

Existing test files are named by area (`test_scoring_accuracy`, `test_joker_valuation`, `test_shop_swap`, `test_exploration`, `test_decision_logging`, `test_gui`, ...); add to the matching one before creating a new file.
