"""Every legal play of a decision, scored the way the bot scores it.

The bot's round search (``balatro_bot.domain.policy.round_search``, through the compiled
kernel) enumerates each card selection the game's rules for the round allow and scores
it with the jokers, hand levels, enhancements, editions, seals and boss in force, chance
effects at their expected value. Only the game's rules narrow the plays, never a choice
of the bot's. The model reads these scores as inputs; it never sees the game's own rolls.
"""

from __future__ import annotations

from rl.ordering import REPO  # noqa: F401  (puts src and the fork view on the path)

from balatro_bot.domain.policy.round_search import RoundSearch  # noqa: E402
from balatro_bot.infrastructure.state_adapter import adapt_state  # noqa: E402
from fork_view import augment  # noqa: E402


def enumerate_plays(bot: dict, snap: dict) -> list[tuple]:
    """Each legal play as ``(hand type, card positions, chips, mult, total, scoring
    cards, chips still needed)``, best first. ``bot`` is the game's ``bot_view`` and
    ``snap`` its ``to_dict``; ``bot`` gains the fork's fields."""
    snapshot = adapt_state(augment(bot, snap))
    need = max(int(snapshot.current_blind.score - snapshot.round.chips), 0)
    return [(p.hand_name, list(p.card_indices), int(p.chips), float(p.mult), int(p.total),
             len(p.scoring_cards), need) for p in RoundSearch.from_snapshot(snapshot).enumerate()]
