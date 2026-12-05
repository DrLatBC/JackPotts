"""Cerulean Bell forces one hand card into every play and every discard: the round's
best hand contains it, the kept hand does not, and every discard candidate carries it."""

from __future__ import annotations

from dataclasses import replace

from balatro_bot.context import RoundContext
from balatro_bot.domain.models.card import CardState
from balatro_bot.domain.scoring.search import discard_candidates
from tests.conftest import card

HAND_LEVELS = {
    name: {"chips": chips, "mult": mult, "level": 1}
    for name, chips, mult in [
        ("High Card", 5, 1), ("Pair", 10, 2), ("Two Pair", 20, 2), ("Three of a Kind", 30, 3),
        ("Straight", 30, 4), ("Flush", 35, 4), ("Full House", 40, 4), ("Four of a Kind", 60, 7),
        ("Straight Flush", 100, 8),
    ]
}
SUITS = "HDCS"


def _ctx(hand, forced=None, jokers=(), score=300, hands_left=4, discards_left=3, bell=True,
         deck=None) -> RoundContext:
    """A round context; ``forced`` is the hand position Cerulean Bell forces."""
    cards = list(hand)
    if forced is not None:
        cards[forced] = replace(cards[forced], state=CardState(highlight=True))
    blind = ({"key": "bl_final_bell", "name": "Cerulean Bell"} if bell
             else {"key": "bl_big", "name": "Big Blind"})
    deck = deck if deck is not None else [card(r, s) for r in "2468TQ" for s in SUITS]
    return RoundContext.from_state({
        "hand": {"cards": cards},
        "jokers": {"cards": list(jokers), "limit": 5},
        "cards": {"cards": deck, "count": len(deck)},
        "round": {"chips": 0, "hands_left": hands_left, "discards_left": discards_left},
        "blinds": {"boss": {**blind, "status": "CURRENT", "score": score}},
        "hands": HAND_LEVELS,
        "money": 10, "ante_num": 8, "round_num": 24,
    })


# Kings at 0 and 1, junk after. Forcing a King makes the forced card part of the best hand.
PAIR_HAND = [card("K", "H"), card("K", "D"), card("9", "C"), card("7", "S"),
             card("5", "H"), card("4", "D"), card("3", "C"), card("2", "S")]


class TestContext:
    def test_without_a_forced_card_nothing_changes(self):
        ctx = _ctx(PAIR_HAND, bell=False)
        assert ctx.forced_card_idx is None and ctx.required_cards is None
        assert ctx.kept_best is ctx.best
        assert ctx.with_forced([3, 4, 6]) == [3, 4, 6]
        assert ctx.with_forced([7, 6, 5, 4, 3, 2], 5) == [7, 6, 5, 4, 3]

    def test_the_forced_card_is_in_the_best_hand_and_not_in_the_kept_one(self):
        ctx = _ctx(PAIR_HAND, forced=6)
        assert ctx.forced_card_idx == 6 and ctx.required_cards == {6}
        assert 6 in ctx.best.card_indices
        assert ctx.best_without_forced.hand_name == "Pair"
        assert sorted(ctx.kept_indices) == [0, 1]  # the Kings, by their places in the full hand

    def test_kept_hand_gives_up_a_forced_card_it_would_have_used(self):
        ctx = _ctx(PAIR_HAND, forced=0)
        assert ctx.best.hand_name == "Pair" and 0 in ctx.best.card_indices
        assert 0 not in ctx.kept_indices
        assert ctx.kept_best.hand_name == "High Card"
        assert ctx.kept_best.total < ctx.best.total

    def test_with_forced_puts_the_card_first_and_keeps_to_the_limit(self):
        ctx = _ctx(PAIR_HAND, forced=6)
        assert ctx.with_forced([3, 4, 5]) == [6, 3, 4, 5]
        assert ctx.with_forced([3, 6, 5]) == [6, 3, 5]
        assert ctx.with_forced([7, 5, 4, 3, 2]) == [6, 7, 5, 4, 3]
        assert ctx.with_forced([7], 1) == [6]


class TestDiscardCandidates:
    def test_every_candidate_discards_the_forced_card_and_keeps_the_rest_of_its_plan(self):
        hand = [card("K", "H"), card("9", "H"), card("7", "H"), card("5", "H"),
                card("4", "D"), card("3", "C"), card("K", "S"), card("2", "S")]
        deck = [card(r, "H") for r in "23468TJQA"]
        forced = 4
        found = discard_candidates(hand, HAND_LEVELS, max_discard=5, deck_cards=deck,
                                   chips_remaining=10_000, forced_index=forced)
        assert found
        for c in found:
            assert c.discard_indices[0] == forced
            assert forced not in c.keep_indices
            assert len(c.discard_indices) <= 5 and len(set(c.discard_indices)) == len(c.discard_indices)
            assert not set(c.discard_indices) & set(c.keep_indices)
            assert all(0 <= i < len(hand) for i in c.discard_indices + c.keep_indices)

    def test_matches_the_candidates_of_the_hand_without_that_card(self):
        hand = [card("K", "H"), card("9", "H"), card("7", "H"), card("5", "H"),
                card("4", "D"), card("3", "C"), card("K", "S"), card("2", "S")]
        deck = [card(r, "H") for r in "23468TJQA"]
        rest = hand[:4] + hand[5:]
        plain = discard_candidates(rest, HAND_LEVELS, max_discard=4, deck_cards=deck,
                                   chips_remaining=10_000)
        forced = discard_candidates(hand, HAND_LEVELS, max_discard=5, deck_cards=deck,
                                    chips_remaining=10_000, forced_index=4)
        shift = lambda i: i if i < 4 else i + 1  # noqa: E731
        assert [(c.chase_hand, [shift(i) for i in c.keep_indices]) for c in plain] == [
            (c.chase_hand, c.keep_indices) for c in forced]
        assert [[4] + [shift(i) for i in c.discard_indices] for c in plain] == [
            c.discard_indices for c in forced]
