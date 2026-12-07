"""Play order: the cards a policy chose, played in their best left-to-right order.

Played cards score left to right, and a policy only says which cards to play. Once
the cards are chosen their best order is a calculation, so it is done for the policy:
the bot's round search (``RoundSearch.order``, the kernel scoring the orders under the
round's settings) picks it, and the hand is reordered on the game before the play, the
way ``bot.py`` does it. Jackdaw's environment can only move a card one place at a time,
at most ten moves in a row, so the reorder is applied to the environment's game directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "sim" / "jackdaw_adapter"))

from balatro_bot.domain.policy.round_search import RoundSearch  # noqa: E402
from balatro_bot.domain.scoring.play_order import play_plan, reorders  # noqa: E402
from balatro_bot.infrastructure.state_adapter import adapt_state  # noqa: E402
from fork_view import augment  # noqa: E402
from jackdaw.engine import actions as A  # noqa: E402
from jackdaw.engine.data import load as game_table  # noqa: E402

from rl.convert import left_moves  # noqa: E402

# The jokers, enhancements and editions with which the bot's play order can leave hand
# order, asked of the bot's own rule (``reorders``) over the game's whole table. Without
# any of them the game need not be turned into the bot's view.
_CENTERS = game_table("centers")
ORDER_JOKERS = frozenset(k for k, c in _CENTERS.items()
                         if c.get("set") == "Joker" and reorders(joker=k))
ORDER_CARDS = frozenset(k for k, c in _CENTERS.items()
                        if c.get("set") == "Enhanced" and reorders(enhancement=k[2:].upper()))
ORDER_EDITIONS = frozenset(k[2:] for k, c in _CENTERS.items()
                           if c.get("set") == "Edition" and reorders(edition=k[2:].upper()))


def order_can_change(game, cards, reading=None) -> bool:
    """Whether the bot's rule might play ``cards`` in other than hand order. With a face-down
    card among them it doesn't: the best order would come from the card's face. ``reading``
    (``rl.scoring.Reading``) holds the game's reads already made at this decision point."""
    if len(cards) < 2:
        return False
    hand = (reading or game).hand
    if any(hand[c].face_down for c in cards):
        return False
    if any(j.key in ORDER_JOKERS for j in (reading or game).jokers):
        return True
    return any(hand[c].key in ORDER_CARDS or hand[c].edition in ORDER_EDITIONS for c in cards)


def bot_state(game) -> dict:
    """The game state as the bot receives it from the simulator."""
    return augment(game.bot_view(), game.to_dict())


def bot_order(game, cards, reading=None) -> list[int]:
    """The hand positions ``cards`` in the order the bot would play them."""
    search = (reading.search if reading is not None
              else RoundSearch.from_snapshot(adapt_state(bot_state(game))))
    return search.order(list(cards))


def put_in_order(game, cards, step=None, reading=None) -> tuple[int, ...]:
    """Reorder the game's hand so ``cards`` sit in the bot's play order among their own
    slots, every other card where it was. Each single swap goes through ``step``
    (``game.step`` by default). ``reading`` (``rl.scoring.Reading``) holds the game's reads
    already made at this decision point. Returns the hand positions to play."""
    if not order_can_change(game, cards, reading):
        return tuple(sorted(cards))
    hand = (reading or game).hand
    rearrange, played = play_plan(bot_order(game, cards, reading), len(hand))
    if rearrange is not None:
        step = step or game.step
        for at in left_moves(rearrange):
            step(A.SwapHandLeft(at))
    return tuple(played)
