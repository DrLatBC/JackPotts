"""Tests for sort_play_order and play_plan: the order played cards score in."""

from __future__ import annotations

import itertools
from dataclasses import replace as dc_replace

import pytest

from balatro_bot.domain.models.card import CardModifier
from balatro_bot.domain.scoring.kernel import KernelScorer
from balatro_bot.domain.scoring.play_order import play_plan, reorders, sort_play_order
from balatro_bot.domain.scoring.search import best_hand
from tests.conftest import card, joker


def two_pair_at(level: int) -> dict:
    """Two Pair's chips and mult at ``level``: 20 / 2, then +20 / +1 a level."""
    return {"Two Pair": {"chips": 20 + 20 * (level - 1), "mult": 2 + (level - 1), "level": level}}


def order_totals(hand, jokers, levels=None):
    """The best play out of ``hand`` (all of it), what ``sort_play_order`` scores it at,
    and the most any order of the same cards scores."""
    scorer = KernelScorer(levels, jokers)
    found = best_hand(hand, levels, jokers=jokers, min_select=len(hand))
    scoring = {id(c) for c in found.scoring_cards}
    indices = list(found.card_indices)

    def total(order):
        played = [hand[i] for i in order]
        return scorer.score(found.hand_name, [c for c in played if id(c) in scoring], played, [])[2]

    order = sort_play_order(indices, hand, jokers, levels)
    return order, total(order), max(total(o) for o in itertools.permutations(indices))


def glass(rank, suit):
    return card(rank, suit, enhancement="GLASS")


def edition(c, name, **values):
    return dc_replace(c, modifier=CardModifier(edition=name, **values))


@pytest.mark.parametrize(("hand", "jokers", "levels"), [
    # A multiplier first wins once Two Pair's own mult is high, though flat bonuses win at level 1.
    pytest.param([card("T", "S"), card("T", "H"), card("K", "S"), card("K", "H")],
                 ["j_hanging_chad", "j_photograph", "j_walkie_talkie"], two_pair_at(10), id="chad-photograph-walkie"),
    pytest.param([card("A", "S"), card("A", "H"), glass("9", "S"), card("9", "H")],
                 ["j_hanging_chad", "j_scholar"], two_pair_at(10), id="chad-glass-over-scholar"),
    pytest.param([card("8", "S"), card("8", "H"), glass("Q", "S"), card("Q", "H")],
                 ["j_hanging_chad", "j_fibonacci"], two_pair_at(10), id="chad-glass-over-fibonacci"),
    pytest.param([card("T", "S"), card("T", "H"), card("K", "S"), card("K", "H")],
                 ["j_hanging_chad", "j_photograph", "j_walkie_talkie"], two_pair_at(1), id="chad-flat-bonus-level-1"),
    # Hanging Chad retriggers the first card that scores, so a kicker never takes its place.
    pytest.param([card("7", "S"), card("7", "H"), card("K", "S"), card("K", "H"), card("A", "D")],
                 ["j_hanging_chad", "j_photograph", "j_scholar"], None, id="chad-kicker"),
    pytest.param([card("3", "H"), card("3", "D"), card("8", "S"), card("8", "C")],
                 ["j_hanging_chad", "j_even_steven", "j_wrathful_joker"], None, id="chad-even-spade"),
    # Cards that add mult score before cards that multiply it.
    pytest.param([glass("A", "S"), card("A", "H"), card("9", "S", enhancement="MULT"), card("9", "H")],
                 [], None, id="glass-after-mult-card"),
    pytest.param([edition(card("A", "S"), "POLYCHROME", edition_x_mult=1.5), edition(card("A", "H"), "HOLO")],
                 [], None, id="polychrome-after-holographic"),
    pytest.param([card("K", "H"), card("K", "S")], ["j_bloodstone", "j_wrathful_joker"], None,
                 id="bloodstone-heart-after-spade-mult"),
    pytest.param([card("K", "H"), card("K", "S", enhancement="MULT")], ["j_photograph"], None,
                 id="photograph-face-after-mult-card"),
    pytest.param([glass("A", "S"), card("A", "H"), card("9", "S", enhancement="MULT"), card("9", "H")],
                 ["j_dna"], None, id="dna-plays-glass-after-mult"),
])
def test_the_play_order_scores_the_most_any_order_does(hand, jokers, levels):
    _, chosen, best = order_totals(hand, [joker(k) for k in jokers], levels)
    assert chosen == best


def test_a_multiplier_moves_first_under_hanging_chad_at_high_levels():
    hand = [card("T", "S"), card("T", "H"), card("K", "S"), card("K", "H")]
    jokers = [joker(k) for k in ("j_hanging_chad", "j_photograph", "j_walkie_talkie")]
    order, _, _ = order_totals(hand, jokers, two_pair_at(10))
    assert hand[order[0]].value.rank == "K"
    assert order != sorted(order)


def test_a_kicker_keeps_its_place():
    hand = [card("7", "S"), card("7", "H"), card("K", "S"), card("K", "H"), card("A", "D")]
    order, _, _ = order_totals(hand, [joker(k) for k in ("j_hanging_chad", "j_photograph", "j_scholar")])
    assert order[-1] == 4


def test_hand_order_stays_when_nothing_depends_on_it():
    """Chips only add, so cards stay in hand order when no card multiplies mult."""
    hand = [card("A", "S"), card("A", "H"), card("9", "S", enhancement="MULT"), card("9", "H")]
    assert sort_play_order([0, 1, 2, 3], hand, [joker("j_even_steven")]) == [0, 1, 2, 3]


def test_glass_stays_in_hand_order_when_nothing_adds_mult():
    hand = [glass("A", "S"), card("A", "H"), card("K", "D"), card("K", "C")]
    assert sort_play_order([0, 1, 2, 3], hand, []) == [0, 1, 2, 3]


@pytest.mark.parametrize(("joker", "enhancement", "edition", "expected"), [
    ("j_hanging_chad", None, None, True),
    ("j_triboulet", None, None, True),
    ("j_idol", None, None, True),
    ("j_joker", None, None, False),
    ("j_blueprint", None, None, False),
    (None, "GLASS", None, True),
    (None, "STEEL", None, False),
    (None, None, "POLYCHROME", True),
    (None, None, "HOLO", False),
    (None, None, None, False),
])
def test_reorders_answers_for_the_multipliers_the_kernel_orders_around(joker, enhancement, edition, expected):
    assert reorders(joker, enhancement, edition) is expected


@pytest.mark.parametrize(("order", "hand_size", "rearrange", "played"), [
    ([0, 2, 4], 8, None, [0, 2, 4]),
    ([3], 5, None, [3]),
    ([4, 1], 6, [0, 4, 2, 3, 1, 5], [1, 4]),
    ([2, 0, 1], 3, [2, 0, 1], [0, 1, 2]),
    ([5, 1, 3], 8, [0, 5, 2, 1, 4, 3, 6, 7], [1, 3, 5]),
])
def test_play_plan(order, hand_size, rearrange, played):
    """Played cards swap among their own slots; every other card stays put."""
    assert play_plan(order, hand_size) == (rearrange, played)

