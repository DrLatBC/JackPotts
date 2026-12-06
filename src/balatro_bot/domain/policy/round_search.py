"""Round search: hand search with the round's rules already in force."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from balatro_bot.domain.scoring.base import arm_reduce_hand_levels, flint_halve_hand_levels
from balatro_bot.domain.scoring.play_order import sort_play_order
from balatro_bot.domain.scoring.search import HandCandidate, best_hand, enumerate_hands, play_rows

if TYPE_CHECKING:
    from balatro_bot.domain.models.snapshot import Snapshot

__all__ = ["RoundSearch", "scoring_hand_levels"]


def scoring_hand_levels(snapshot: Snapshot) -> dict:
    """The hand levels plays score at this round: The Flint halves them and The Arm
    lowers them, unless the boss is disabled."""
    hand_levels = snapshot.hand_levels
    blind = snapshot.current_blind
    if not blind.boss_disabled:
        if blind.name == "The Flint":
            hand_levels = flint_halve_hand_levels(hand_levels)
        if blind.name == "The Arm":
            hand_levels = arm_reduce_hand_levels(hand_levels)
    return hand_levels


def _played_this_round(hand_levels: dict) -> list[str]:
    return [ht for ht, data in hand_levels.items()
            if hasattr(data, "get") and data.get("played_this_round", 0) > 0]


@dataclass(frozen=True)
class RoundSearch:
    """The round's rules for every hand search and play order.

    A search may name other cards or fewer hands left; card positions in results
    refer to the cards searched (the hand by default).
    """

    hand_cards: list
    hand_levels: dict
    jokers: list
    joker_limit: int = 5
    money: int = 0
    hands_left: int = 1
    discards_left: int = 0
    min_cards: int = 1
    blind_name: str = ""
    mouth_hand: str | None = None
    forced_card: object | None = None
    eye_used: frozenset[str] | set[str] | None = None
    ancient_suit: str | None = None
    idol_rank: str | None = None
    idol_suit: str | None = None
    ox_most_played: str | None = None

    @classmethod
    def from_snapshot(cls, snapshot: Snapshot) -> RoundSearch:
        """The search for the round in ``snapshot`` with only the game's own rules in
        force: the boss's effect on hand levels, play size and hand types,
        Cerulean Bell's forced card, and this round's Idol, Ancient Joker and Ox
        targets. The Mouth holds plays to a type only once the round's first hand is
        played. A disabled boss sets no rule, and its name is left out so the scorer
        applies none of its effects either."""
        blind = snapshot.current_blind
        boss = "" if blind.boss_disabled else blind.name
        hand_levels = scoring_hand_levels(snapshot)
        hand_cards = snapshot.hand_cards
        played = _played_this_round(hand_levels)
        forced = None
        if boss == "Cerulean Bell":
            forced = next((c for c in hand_cards if c.state.highlight), None)
        return cls(
            hand_cards=hand_cards,
            hand_levels=hand_levels,
            jokers=snapshot.jokers,
            joker_limit=snapshot.joker_limit,
            money=snapshot.money,
            hands_left=snapshot.round.hands_left,
            discards_left=snapshot.round.discards_left,
            min_cards=5 if boss == "The Psychic" else 1,
            blind_name=boss,
            mouth_hand=played[0] if boss == "The Mouth" and played else None,
            forced_card=forced,
            eye_used=set(played) if boss == "The Eye" else None,
            ancient_suit=snapshot.round.ancient_suit,
            idol_rank=snapshot.round.idol_rank,
            idol_suit=snapshot.round.idol_suit,
            ox_most_played=snapshot.round.most_played_poker_hand if boss == "The Ox" else None,
        )

    def _params(self, cards: list | None, hands_left: int | None) -> dict:
        hand = self.hand_cards if cards is None else cards
        forced = None
        if self.forced_card is not None:
            # The forced card is matched by identity: it may sit at any position, or be
            # absent, in the cards searched.
            forced = {i for i, c in enumerate(hand) if c is self.forced_card} or None
        return dict(
            hand_cards=hand,
            hand_levels=self.hand_levels,
            min_select=self.min_cards,
            jokers=self.jokers,
            money=self.money,
            discards_left=self.discards_left,
            hands_left=self.hands_left if hands_left is None else hands_left,
            joker_limit=self.joker_limit,
            required_hand=self.mouth_hand,
            required_card_indices=forced,
            ancient_suit=self.ancient_suit,
            excluded_hands=self.eye_used,
            blind_name=self.blind_name,
            ox_most_played=self.ox_most_played,
            idol_rank=self.idol_rank,
            idol_suit=self.idol_suit,
        )

    def enumerate(self, cards: list | None = None, *,
                  hands_left: int | None = None) -> list[HandCandidate]:
        """Every allowed play, best first."""
        return enumerate_hands(**self._params(cards, hands_left))

    def rows(self, cards: list | None = None, *, hands_left: int | None = None) -> list[tuple]:
        """``enumerate``'s plays as the kernel returns them (``search.play_rows``)."""
        return play_rows(**self._params(cards, hands_left))

    def best(self, cards: list | None = None, *,
             hands_left: int | None = None) -> HandCandidate | None:
        """The best allowed play, or None when no play is allowed."""
        return best_hand(**self._params(cards, hands_left))

    def order(self, indices: list[int]) -> list[int]:
        """The order to play the hand cards at ``indices`` in: the one that scores most."""
        return sort_play_order(
            indices, self.hand_cards, self.jokers, self.hand_levels,
            money=self.money, discards_left=self.discards_left, hands_left=self.hands_left,
            joker_limit=self.joker_limit, ancient_suit=self.ancient_suit,
            blind_name=self.blind_name, ox_most_played=self.ox_most_played,
            idol_rank=self.idol_rank, idol_suit=self.idol_suit,
        )
