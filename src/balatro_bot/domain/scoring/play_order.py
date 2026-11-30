"""Left-to-right play order for a chosen hand."""

from __future__ import annotations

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
