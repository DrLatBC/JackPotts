"""Tests for the internal state adapter seam."""

import pytest

from balatro_bot.domain.policy.round_search import RoundSearch
from balatro_bot.infrastructure.state_adapter import adapt_state
from tests.conftest import card, joker


def _make_state() -> dict:
    return {
        "state": "SELECTING_HAND",
        "seed": "ABC123",
        "ante_num": 2,
        "round_num": 5,
        "money": 17,
        "hand": {"cards": [
            card("K", "H"), card("K", "D"), card("3", "C"), card("5", "S"), card("7", "H"),
        ]},
        "jokers": {"cards": [joker("j_duo")], "limit": 6},
        "cards": {"cards": [card("A", "S")], "count": 33},
        "round": {"chips": 120, "hands_left": 2, "discards_left": 1, "ancient_suit": "D"},
        "blinds": {
            "boss": {"key": "bl_psychic", "status": "CURRENT", "score": 500, "name": "The Psychic"},
        },
        "hands": {
            "High Card": {"chips": 5, "mult": 1, "level": 1},
            "Pair": {"chips": 10, "mult": 2, "level": 1},
        },
    }


def test_adapt_state_extracts_current_blind_and_round_fields():
    snapshot = adapt_state(_make_state())

    assert snapshot.state_name == "SELECTING_HAND"
    assert snapshot.seed == "ABC123"
    assert snapshot.ante == 2
    assert snapshot.round_num == 5
    assert snapshot.money == 17
    assert snapshot.joker_limit == 6
    assert snapshot.deck_count == 33
    assert snapshot.round.chips == 120
    assert snapshot.round.hands_left == 2
    assert snapshot.round.discards_left == 1
    assert snapshot.round.ancient_suit == "D"
    assert snapshot.current_blind.key == "bl_psychic"
    assert snapshot.current_blind.name == "The Psychic"
    assert snapshot.current_blind.score == 500


def test_round_search_from_snapshot_matches_round_rules():
    search = RoundSearch.from_snapshot(adapt_state(_make_state()))

    assert search.blind_name == "The Psychic"
    assert search.min_cards == 5
    assert search.money == 17
    assert search.hands_left == 2
    assert search.discards_left == 1
    assert search.joker_limit == 6
    assert search.ancient_suit == "D"
    assert search.best() is not None


def test_adapt_state_computes_joker_current_values_the_state_lacks():
    steel = {"key": "j_steel_joker", "value": {"ability": {"extra": 0.2, "steel_tally": 3}}}
    told = {"key": "j_steel_joker", "value": {"ability": {"extra": 0.2, "steel_tally": 3},
                                              "current": {"xmult": 9.0}}}
    jokers = adapt_state({"jokers": {"cards": [steel, told]}}).jokers
    assert jokers[0].value.current == {"xmult": pytest.approx(1.6)}
    assert jokers[1].value.current == {"xmult": 9.0}
