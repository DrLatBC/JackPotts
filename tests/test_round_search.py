"""Round search: the round's rules apply to every hand search."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

from balatro_bot.domain.models.card import CardState
from balatro_bot.domain.policy.round_search import RoundSearch
from balatro_bot.infrastructure.state_adapter import adapt_state
from tests.conftest import card, joker

SRC = Path(__file__).resolve().parent.parent / "src" / "balatro_bot"
SEARCH_FUNCTIONS = {"best_hand", "enumerate_hands", "play_rows"}


def _imports_search(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "balatro_bot.domain.scoring.search":
            if SEARCH_FUNCTIONS & {alias.name for alias in node.names}:
                return True
    return False


def test_searches_go_through_the_round_search():
    files = [*SRC.rglob("*.py"), *(SRC.parents[1] / "rl").glob("*.py")]
    offenders = sorted(
        str(p) for p in files
        if p.name not in ("round_search.py", "search.py") and _imports_search(p)
    )
    assert offenders == []


HAND = [card("K", "H"), card("K", "D"), card("9", "C"), card("7", "S"), card("2", "H")]


def test_forced_card_follows_the_cards_searched():
    forced = HAND[2]
    search = RoundSearch(hand_cards=HAND, hand_levels={}, jokers=[], forced_card=forced)

    assert 2 in search.best().card_indices
    # Elsewhere in the list, the forced card is still required at its new position.
    moved = [HAND[2], HAND[0], HAND[1]]
    assert 0 in search.best(moved).card_indices
    # Absent from the list, nothing is required.
    assert search.best(HAND[:2]).hand_name == "Pair"


def test_the_eye_leaves_out_the_types_played():
    search = RoundSearch(hand_cards=HAND, hand_levels={}, jokers=[], eye_used={"Pair"})
    assert search.best().hand_name == "High Card"
    assert all(p.hand_name != "Pair" for p in search.enumerate())


def test_the_mouth_lock_and_the_forced_card_both_hold():
    search = RoundSearch(hand_cards=HAND, hand_levels={}, jokers=[], mouth_hand="Pair",
                         forced_card=HAND[2])
    plays = search.enumerate()
    assert plays and all(p.hand_name == "Pair" and 2 in p.card_indices for p in plays)
    assert RoundSearch(hand_cards=HAND, hand_levels={}, jokers=[], mouth_hand="Flush").best() is None


def _search(hand=HAND, jokers=(), **fields) -> RoundSearch:
    return RoundSearch(hand_cards=list(hand), hand_levels={}, jokers=list(jokers), money=5,
                       hands_left=fields.pop("hands_left", 4),
                       discards_left=fields.pop("discards_left", 3), **fields)


def test_stencil_counts_open_slots_in_every_search():
    search = _search(jokers=[joker("j_stencil")], joker_limit=3)
    alone = _search(jokers=[joker("j_stencil")], joker_limit=1)
    # Three empty slots counting the Stencil itself: X3.
    assert search.best().total == 3 * alone.best().total
    assert search.enumerate()[0].total == search.best().total


def test_the_idol_scores_in_the_finisher():
    with_idol = _search(jokers=[joker("j_idol")], idol_rank="K", idol_suit="H")
    without = _search(jokers=[joker("j_idol")])
    assert with_idol.best(hands_left=1).total > without.best(hands_left=1).total


def _boss_state(name: str, played: str | None = None, *, disabled: bool = False,
                highlight: int | None = None) -> dict:
    hand = [card("K", "H"), card("K", "D"), card("3", "C"), card("5", "S"), card("7", "H")]
    if highlight is not None:
        hand[highlight] = replace(hand[highlight], state=CardState(highlight=True))
    levels = {"High Card": {"chips": 5, "mult": 1, "level": 1},
              "Pair": {"chips": 10, "mult": 2, "level": 1}}
    if played:
        levels[played]["played_this_round"] = 1
    return {
        "state": "SELECTING_HAND",
        "_boss_disabled": disabled,
        "money": 10,
        "hand": {"cards": hand},
        "jokers": {"cards": [], "limit": 5},
        "cards": {"cards": [card("A", "S")], "count": 30},
        "round": {"chips": 0, "hands_left": 3, "discards_left": 2},
        "blinds": {"boss": {"key": "bl_x", "status": "CURRENT", "score": 600, "name": name}},
        "hands": levels,
    }


def test_from_snapshot_applies_the_game_rules():
    psychic = RoundSearch.from_snapshot(adapt_state(_boss_state("The Psychic")))
    assert psychic.min_cards == 5 and psychic.blind_name == "The Psychic"
    eye = RoundSearch.from_snapshot(adapt_state(_boss_state("The Eye", "Pair")))
    assert eye.eye_used == {"Pair"}
    bell = RoundSearch.from_snapshot(adapt_state(_boss_state("Cerulean Bell", highlight=2)))
    assert bell.forced_card is bell.hand_cards[2]


def test_a_disabled_boss_sets_no_rule():
    search = RoundSearch.from_snapshot(adapt_state(_boss_state("The Psychic", disabled=True)))
    assert search.blind_name == "" and search.min_cards == 1


def test_the_mouth_locks_only_once_a_hand_is_played():
    before = RoundSearch.from_snapshot(adapt_state(_boss_state("The Mouth")))
    assert before.mouth_hand is None
    assert {p.hand_name for p in before.enumerate()} == {"High Card", "Pair"}
    after = RoundSearch.from_snapshot(adapt_state(_boss_state("The Mouth", "Pair")))
    assert after.mouth_hand == "Pair"
    assert {p.hand_name for p in after.enumerate()} == {"Pair"}

