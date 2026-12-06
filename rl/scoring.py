"""Every legal play of a decision, scored the way the bot scores it.

The bot's round search (``balatro_bot.domain.policy.round_search``, through the compiled
kernel) enumerates each card selection the game's rules for the round allow and scores
it with the jokers, hand levels, enhancements, editions, seals and boss in force, chance
effects at their expected value. Only the game's rules narrow the plays, never a choice
of the bot's. The model reads these scores as inputs; it never sees the game's own rolls.
"""

from __future__ import annotations

from functools import cached_property

from rl.jackdaw_access import cards, compact_view, scoring_snapshot
from rl.ordering import REPO  # noqa: F401  (puts src and the fork view on the path)

from balatro_bot.domain.models.snapshot import Snapshot  # noqa: E402
from balatro_bot.domain.policy.round_search import RoundSearch  # noqa: E402
from balatro_bot.domain.scoring.kernel import HAND_NAMES  # noqa: E402,F401  (the hand ids of play rows)
from balatro_bot.infrastructure.state_adapter import adapt_state  # noqa: E402
from fork_view import augment  # noqa: E402


class Reading:
    """One decision point's reads of a game, each made once. Jackdaw hands every read
    over as text to parse, and the view (``rl.features.view_from``), its play previews
    and the play order (``rl.ordering.put_in_order``) all read the same state. Only valid
    until the game moves."""

    def __init__(self, game) -> None:
        self.game = game

    @cached_property
    def bot(self) -> dict:
        """The bot's view of the game, its draw pile counted instead of listed
        (``jackdaw_access.compact_view``); reading ``state`` adds balatrobot's fork's fields."""
        return compact_view(self.game)

    @cached_property
    def jokers(self) -> tuple:
        return cards(self.game, "jokers")

    @cached_property
    def hand(self) -> tuple:
        return cards(self.game, "hand")

    @cached_property
    def snap(self) -> dict:
        """The parts of the game's snapshot that scoring reads."""
        return scoring_snapshot(self.game)

    @cached_property
    def state(self) -> Snapshot:
        """The game as the bot's code reads it, without the draw pile's cards."""
        return adapt_state(augment(self.bot, self.snap))

    @cached_property
    def search(self) -> RoundSearch:
        """The round search with the game's rules for this round in force."""
        return RoundSearch.from_snapshot(self.state)


def enumerate_plays(reading: Reading) -> tuple[list[tuple], int]:
    """Each legal play best first, as the kernel returns it (``RoundSearch.rows``: hand id
    in ``kernel.HAND_NAMES``, played cards as bits, scoring card indices, chips, mult,
    total), and the chips still needed to beat the blind."""
    state = reading.state
    need = max(int(state.current_blind.score - state.round.chips), 0)
    return reading.search.rows(), need
