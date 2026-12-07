"""Face-down hand cards, seen the way a player sees them.

The House, The Wheel, The Mark and The Fish deal cards face down. The engine knows their faces,
so anything computed from the hand, or from which cards the draw pile is missing, gives them
away. To a player such a card is still somewhere in the draw pile, and so is one discarded face
down. ``with_unknown_in_pile`` is the game with those cards put back there, for the inputs that
count the piles; ``guesses`` are hands with the face-down cards drawn from that pile, for the
inputs that score plays.
"""

from __future__ import annotations

import random

from jackdaw.core import Game

from rl.jackdaw_access import snapshot

GUESSES = 12
"""How many hands a play's score is averaged over."""
FACES = frozenset("JQK")


def face_down(cards: list[dict]) -> tuple[int, ...]:
    """The positions of the bot view's ``cards`` that lie face down."""
    # An empty ``state`` is a list in balatrobot's JSON.
    return tuple(i for i, c in enumerate(cards) if dict(c.get("state") or {}).get("hidden"))


def after_move(unseen: frozenset[int], discarded, hand, still_playing: bool) -> frozenset[int]:
    """The cards (sort ids) a player has discarded face down this round, after a move that
    discarded the positions ``discarded`` of ``hand`` (empty for any other move).
    ``still_playing``: the round goes on after it."""
    if not still_playing:
        return frozenset()
    return unseen | {hand[i].sort_id for i in discarded if hand[i].face_down}


def with_unknown_in_pile(game, down, unseen) -> Game:
    """A copy of ``game`` whose draw pile also holds the hand cards at ``down`` and the
    discarded cards ``unseen``."""
    snap = snapshot(game)
    areas = snap["areas"]
    down = set(down)
    moved = [c for i, c in enumerate(areas["hand"]) if i in down]
    moved += [c for c in areas["discard"] if c["sort_id"] in unseen]
    areas["hand"] = [c for i, c in enumerate(areas["hand"]) if i not in down]
    areas["discard"] = [c for c in areas["discard"] if c["sort_id"] not in unseen]
    areas["deck"] += [{**c, "facing": "front"} for c in moved]
    return Game.from_dict(snap)


def guesses(hand: list, down, pile: list, boss: str, pareidolia: bool, seed: str) -> list[list]:
    """``GUESSES`` hands like ``hand`` with the cards at ``down`` drawn from ``pile`` (all the
    cards they could be). The Mark hides exactly the face cards, so under it only those are
    drawn. The same ``seed`` and the same cards give the same hands."""
    pile = sorted(pile, key=repr)  # the pile's own order would tell where the cards really are
    if boss == "The Mark" and not pareidolia:
        faces = [c for c in pile if c.value.rank in FACES and c.modifier.enhancement != "STONE"]
        pile = faces if len(faces) >= len(down) else pile
    rng = random.Random(seed)
    out = []
    for _ in range(GUESSES):
        drawn = list(hand)
        for i, c in zip(down, rng.sample(pile, len(down))):
            drawn[i] = c
        out.append(drawn)
    return out
