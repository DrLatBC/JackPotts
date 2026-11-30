"""Play order: the cards a policy chose, played in their best left-to-right order.

Played cards score left to right, and a policy only says which cards to play. Once
the cards are chosen their best order is a calculation, so it is done for the policy:
the bot's ``balatro_bot.domain.scoring.play_order`` (the kernel scores the orders)
picks it, and the hand is reordered on the game before the play, the way ``bot.py``
does it. Jackdaw's environment can only move a card one place at a time, at most ten
moves in a row, so the reorder is applied to the environment's game directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "sim" / "jackdaw_adapter"))

from balatro_bot.context import scoring_hand_levels  # noqa: E402
from balatro_bot.domain.scoring.play_order import play_plan, sort_play_order  # noqa: E402
from balatro_bot.infrastructure.state_adapter import adapt_state  # noqa: E402
from fork_view import augment  # noqa: E402
from jackdaw.engine import actions as A  # noqa: E402

from rl.convert import left_moves  # noqa: E402

# The order changes a play only through Hanging Chad or a card that multiplies mult:
# Photograph, Triboulet, Ancient Joker, Bloodstone and The Idol on a scored card, a
# copier that may copy one of them, or a Glass or Polychrome card. Without any of them
# the game need not be turned into the bot's view.
ORDER_JOKERS = frozenset({
    "j_hanging_chad", "j_photograph", "j_triboulet", "j_ancient", "j_bloodstone",
    "j_idol", "j_blueprint", "j_brainstorm",
})
ORDER_CARDS = frozenset({"m_glass"})


def order_can_change(game, cards) -> bool:
    """Whether the bot's rule might play ``cards`` in other than hand order."""
    if len(cards) < 2:
        return False
    if any(j.key in ORDER_JOKERS for j in game.jokers):
        return True
    hand = game.hand
    return any(hand[c].key in ORDER_CARDS or hand[c].edition == "polychrome" for c in cards)


def bot_state(game) -> dict:
    """The game state as the bot receives it from the simulator."""
    return augment(game.bot_view(), game.to_dict())


def bot_order(game, cards) -> list[int]:
    """The hand positions ``cards`` in the order the bot would play them."""
    snapshot = adapt_state(bot_state(game))
    blind, rnd = snapshot.current_blind, snapshot.round
    blind_name = "" if blind.boss_disabled else blind.name
    return sort_play_order(
        list(cards), snapshot.hand_cards, snapshot.jokers, scoring_hand_levels(snapshot),
        money=snapshot.money, discards_left=rnd.discards_left, hands_left=rnd.hands_left,
        joker_limit=snapshot.joker_limit, ancient_suit=rnd.ancient_suit, blind_name=blind_name,
        ox_most_played=rnd.most_played_poker_hand if blind_name == "The Ox" else None,
        idol_rank=rnd.idol_rank, idol_suit=rnd.idol_suit,
    )


def put_in_order(game, cards, step=None) -> tuple[int, ...]:
    """Reorder the game's hand so ``cards`` sit in the bot's play order among their own
    slots, every other card where it was. Each single swap goes through ``step``
    (``game.step`` by default). Returns the hand positions to play."""
    if not order_can_change(game, cards):
        return tuple(sorted(cards))
    rearrange, played = play_plan(bot_order(game, cards), len(game.hand))
    if rearrange is not None:
        step = step or game.step
        for at in left_moves(rearrange):
            step(A.SwapHandLeft(at))
    return tuple(played)
