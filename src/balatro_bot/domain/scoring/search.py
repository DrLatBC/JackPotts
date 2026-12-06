"""Hand enumeration and best-hand selection, through the compiled kernel."""

from __future__ import annotations

from balatro_bot.constants import HAND_INFO
from balatro_bot.domain.scoring.kernel import KernelScorer


class HandCandidate:
    """A possible hand to play, with scoring details."""

    __slots__ = (
        "hand_name", "cards", "card_indices", "scoring_cards",
        "chips", "mult", "total", "priority",
    )

    def __init__(
        self,
        hand_name: str,
        cards: list[dict],
        card_indices: list[int],
        scoring_cards: list[dict],
        chips: int,
        mult: int,
        total: int,
    ) -> None:
        self.hand_name = hand_name
        self.cards = cards
        self.card_indices = card_indices
        self.scoring_cards = scoring_cards
        self.chips = chips
        self.mult = mult
        self.total = total
        self.priority = HAND_INFO[hand_name][2]

    def __repr__(self) -> str:
        labels = [c.label if hasattr(c, "label") else c.get("label", "?") for c in self.cards]
        return f"HandCandidate({self.hand_name}, total={self.total}, cards={labels})"


def _scorer(
    hand_levels, max_select, min_select, jokers, money, discards_left, hands_left, joker_limit,
    required_hand, required_card_indices, ancient_suit, excluded_hands, deck_count, blind_name,
    ox_most_played, idol_rank, idol_suit, hand_affinity,
) -> tuple[KernelScorer, tuple]:
    """The kernel scorer for a round's settings, and the search's limits on the plays."""
    scorer = KernelScorer(
        hand_levels, jokers, money=money, discards_left=discards_left, hands_left=hands_left,
        joker_limit=joker_limit, ancient_suit=ancient_suit, deck_count=deck_count,
        blind_name=blind_name, ox_most_played=ox_most_played,
        idol_rank=idol_rank, idol_suit=idol_suit,
    )
    return scorer, (max_select, min_select, required_hand, required_card_indices, excluded_hands,
                    hand_affinity)


def _plays(
    best_only: bool,
    hand_cards: list[dict],
    hand_levels: dict[str, dict] | None,
    max_select: int,
    min_select: int,
    jokers: list[dict] | None,
    money: int,
    discards_left: int,
    hands_left: int,
    joker_limit: int,
    required_hand: str | None,
    required_card_indices: set[int] | None,
    ancient_suit: str | None,
    excluded_hands: set[str] | None,
    deck_count: int,
    blind_name: str,
    ox_most_played: str | None,
    idol_rank: str | None,
    idol_suit: str | None,
    hand_affinity: dict[str, float] | None,
) -> list[HandCandidate]:
    """Every allowed play best first, or just the best, from the compiled kernel."""
    scorer, limits = _scorer(
        hand_levels, max_select, min_select, jokers, money, discards_left, hands_left,
        joker_limit, required_hand, required_card_indices, ancient_suit, excluded_hands,
        deck_count, blind_name, ox_most_played, idol_rank, idol_suit, hand_affinity,
    )
    if best_only:
        best = scorer.best(hand_cards, *limits)
        found = [] if best is None else [best]
    else:
        found = scorer.search(hand_cards, *limits)
    return [
        HandCandidate(
            hand_name, [hand_cards[i] for i in indices], list(indices),
            [hand_cards[i] for i in scoring], chips, mult, total,
        )
        for hand_name, indices, chips, mult, total, scoring in found
    ]


def enumerate_hands(
    hand_cards: list[dict],
    hand_levels: dict[str, dict] | None = None,
    max_select: int = 5,
    min_select: int = 1,
    jokers: list[dict] | None = None,
    money: int = 0,
    discards_left: int = 0,
    hands_left: int = 1,
    joker_limit: int = 5,
    required_hand: str | None = None,
    required_card_indices: set[int] | None = None,
    ancient_suit: str | None = None,
    excluded_hands: set[str] | None = None,
    deck_count: int = 0,
    blind_name: str = "",
    ox_most_played: str | None = None,
    idol_rank: str | None = None,
    idol_suit: str | None = None,
    hand_affinity: dict[str, float] | None = None,
) -> list[HandCandidate]:
    """Enumerate all valid poker hands from the cards in hand, best first.

    With jokers, total score is king; without, hand type priority comes first.
    ``hand_affinity`` (optional) is a ``{hand_name: weight}`` dict used as a
    tiebreaker after that — when two candidates score identically, prefer the
    one that matches the roster's strategic plan — then fewer cards.
    """
    return _plays(
        False, hand_cards, hand_levels, max_select, min_select, jokers, money,
        discards_left, hands_left, joker_limit, required_hand, required_card_indices,
        ancient_suit, excluded_hands, deck_count, blind_name,
        ox_most_played, idol_rank, idol_suit, hand_affinity,
    )


def best_hand(
    hand_cards: list[dict],
    hand_levels: dict[str, dict] | None = None,
    max_select: int = 5,
    min_select: int = 1,
    jokers: list[dict] | None = None,
    money: int = 0,
    discards_left: int = 0,
    hands_left: int = 1,
    joker_limit: int = 5,
    required_hand: str | None = None,
    required_card_indices: set[int] | None = None,
    ancient_suit: str | None = None,
    excluded_hands: set[str] | None = None,
    deck_count: int = 0,
    blind_name: str = "",
    ox_most_played: str | None = None,
    idol_rank: str | None = None,
    idol_suit: str | None = None,
    hand_affinity: dict[str, float] | None = None,
) -> HandCandidate | None:
    """Return the single best hand playable from the given cards: enumerate_hands(...)[0]."""
    found = _plays(
        True, hand_cards, hand_levels, max_select, min_select, jokers, money,
        discards_left, hands_left, joker_limit, required_hand, required_card_indices,
        ancient_suit, excluded_hands, deck_count, blind_name,
        ox_most_played, idol_rank, idol_suit, hand_affinity,
    )
    return found[0] if found else None



def play_rows(
    hand_cards: list[dict],
    hand_levels: dict[str, dict] | None = None,
    max_select: int = 5,
    min_select: int = 1,
    jokers: list[dict] | None = None,
    money: int = 0,
    discards_left: int = 0,
    hands_left: int = 1,
    joker_limit: int = 5,
    required_hand: str | None = None,
    required_card_indices: set[int] | None = None,
    ancient_suit: str | None = None,
    excluded_hands: set[str] | None = None,
    deck_count: int = 0,
    blind_name: str = "",
    ox_most_played: str | None = None,
    idol_rank: str | None = None,
    idol_suit: str | None = None,
    hand_affinity: dict[str, float] | None = None,
) -> list[tuple]:
    """``enumerate_hands``' plays as the kernel returns them, without a ``HandCandidate``
    each: (hand id in ``kernel.HAND_NAMES``, played cards as bits, scoring card indices,
    chips, mult, total)."""
    scorer, limits = _scorer(
        hand_levels, max_select, min_select, jokers, money, discards_left, hands_left,
        joker_limit, required_hand, required_card_indices, ancient_suit, excluded_hands,
        deck_count, blind_name, ox_most_played, idol_rank, idol_suit, hand_affinity,
    )
    return scorer.search_rows(hand_cards, *limits)
