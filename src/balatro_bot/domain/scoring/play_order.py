"""Left-to-right play order for a chosen hand."""

from __future__ import annotations

from balatro_bot.domain.models.card import Card, CardModifier, CardValue
from balatro_bot.domain.scoring.kernel import KernelScorer


def sort_play_order(
    indices: list[int],
    hand_cards: list,
    jokers: list,
    hand_levels: dict | None = None,
    **surroundings,
) -> list[int]:
    """The order to play the hand cards at ``indices`` in: the one that scores most,
    hand order on ties. Played cards score left to right, so the order changes a play
    only through Hanging Chad, Photograph or a card that multiplies mult; the kernel
    scores every order of the scoring cards then. ``surroundings`` are KernelScorer's
    round settings (money, hands_left, blind_name, idol_rank, ...)."""
    if len(indices) <= 1 or len(indices) > 5:
        return sorted(indices)
    return KernelScorer(hand_levels, jokers, **surroundings).play_order(hand_cards, indices)


def reorders(joker: str | None = None, enhancement: str | None = None,
             edition: str | None = None) -> bool:
    """Whether ``sort_play_order`` ever leaves hand order for a pair of Kings of Hearts,
    one a Mult card, the other carrying ``enhancement`` and ``edition``, with ``joker``
    (a key) the only joker. A King of Hearts meets the condition of every card multiplier
    the kernel knows: a face, a King, a Heart, and The Idol's and Ancient Joker's card as
    set here. A copy joker alone answers False, though it may copy a joker that answers
    True. Enhancement and edition names are the bot's ("GLASS", "POLYCHROME")."""
    def king(modifier: CardModifier) -> Card:
        return Card(key="H_K", value=CardValue(rank="K", suit="H"), modifier=modifier)

    tested = king(CardModifier(enhancement=enhancement, edition=edition))
    adds_mult = king(CardModifier(enhancement="MULT"))
    jokers = [{"key": joker, "label": joker, "set": "JOKER"}] if joker else []
    scorer = KernelScorer(None, jokers, ancient_suit="H", idol_rank="K", idol_suit="H")
    return any(scorer.play_order(hand, [0, 1]) != [0, 1]
               for hand in ([tested, adds_mult], [adds_mult, tested]))


def hand_order_for_play(order: list[int], hand_size: int) -> list[int]:
    """The hand rearrangement that plays ``order`` left to right: the played cards swap
    among their own slots and every other card stays put. ``result[k]`` is the current
    index of the card for position k; the play is then the slots ``sorted(order)``."""
    result = list(range(hand_size))
    for slot, idx in zip(sorted(order), order):
        result[slot] = idx
    return result


def play_plan(order: list[int], hand_size: int) -> tuple[list[int] | None, list[int]]:
    """How to play ``order`` left to right: the hand rearrangement to make first (None
    when the cards already sit in that order) and the hand positions to play after it."""
    played = sorted(order)
    if list(order) == played:
        return None, played
    return hand_order_for_play(order, hand_size), played
