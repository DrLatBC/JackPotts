"""The model can't tell which cards lie face down: exchanging one for a card it could be
(``rl.hidden``) changes none of its inputs."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from jackdaw.core import Game
from jackdaw.engine import actions as A
from jackdaw.env.action_space import ActionType, FactoredAction

from rl import dataset
from rl.model import Prepared
from rl.ordering import order_can_change
from rl.table import Table

BOSSES = ("bl_house", "bl_wheel", "bl_mark", "bl_fish")
FACES = ("Jack", "Queen", "King")


def under(boss: str, seed: str, jokers=("j_photograph", "j_baron", "j_raised_fist", "j_blue_joker")) -> Game:
    """The boss's round with face-down cards in hand, and upgraded cards all over the deck."""
    game = Game.new("b_blue", 1, seed)
    for key in jokers:
        game.debug_add(key)
    s = game.to_dict()
    s["round_resets"]["blind_choices"]["Boss"] = boss
    s["round_resets"]["blind_states"] = {"Small": "Defeated", "Big": "Defeated", "Boss": "Select"}
    s["game"]["blind_on_deck"] = "Boss"
    for k, c in enumerate(s["areas"]["deck"]):
        c["seal"] = ("Red", "Blue", None, None)[k % 4]
        c["ability"]["perma_bonus"] = 5 * (k % 3)
        c["base"]["times_played"] = k % 5
        if k % 5 == 0:
            c["edition"] = {"foil": True, "chips": 50, "type": "foil"}
    game = Game.from_dict(s)
    game.step(A.SelectBlind())
    if boss == "bl_fish":  # it hides what is drawn after a play, which mustn't end the round
        s = game.to_dict()
        s["blind"]["chips"] = 1_000_000
        game = Game.from_dict(s)
        game.step(A.PlayHand(card_indices=(0, 1)))
    return game


def down(game: Game) -> list[int]:
    return [i for i, c in enumerate(game.hand) if c.face_down]


def exchanged(game: Game, area: str, at: int, pile_at: int) -> Game:
    """``game`` with the card at ``at`` of ``area`` and one of the draw pile's exchanged."""
    s = copy.deepcopy(game.to_dict())
    a, b = s["areas"][area], s["areas"]["deck"]
    a[at], b[pile_at] = {**b[pile_at], "facing": a[at]["facing"]}, {**a[at], "facing": "front"}
    return Game.from_dict(s)


def inputs(table: Table) -> dict[str, np.ndarray]:
    prep = Prepared(dataset.examples_of([table.view]))
    return {**{k: v.numpy() for k, v in prep.tokens(np.array([0])).items()},
            "plays": prep.plays, "play_bits": prep.play_bits}


def differences(a: Table, b: Table) -> list[str]:
    x, y = inputs(a), inputs(b)
    return [k for k in x if not np.array_equal(x[k], y[k])]


@pytest.mark.parametrize("boss", BOSSES)
def test_a_face_down_card_could_be_any_card_it_might_be(boss):
    boards = 0
    for n in range(6):
        game = under(boss, f"HIDE{n}")
        cards = game.to_dict()["areas"]["deck"]
        could_be = [j for j, c in enumerate(cards) if boss != "bl_mark" or c["base"]["value"] in FACES]
        for i, j in zip(down(game)[:3], could_be[::5]):
            boards += 1
            other = exchanged(game, "hand", i, j)
            assert differences(Table.from_game("X", game.clone()), Table.from_game("X", other)) == []
    assert boards


def test_a_face_up_card_is_still_seen():
    game = Game.new("b_blue", 1, "HIDE")
    game.step(A.SelectBlind())
    other = exchanged(game, "hand", 0, 0)
    assert differences(Table.from_game("X", game), Table.from_game("X", other))


def test_a_card_discarded_face_down_stays_unknown():
    game = under("bl_house", "HIDE")
    table = Table.from_game("X", game)
    table.step(FactoredAction(ActionType.Discard, card_target=(0, 1)))
    unseen = table._unseen
    assert len(unseen) == 2
    other = exchanged(table.game, "discard", 0, 0)
    ids = frozenset(c["sort_id"] for c in other.to_dict()["areas"]["discard"])
    same = Table.from_game("X", other)
    same._unseen = ids
    assert differences(table, same) == []
    assert table.copy()._unseen == unseen
    assert differences(Table.from_game("X", table.game.clone()), Table.from_game("X", other))


def test_unknown_cards_are_forgotten_when_the_round_ends():
    table = Table.from_game("X", under("bl_house", "HIDE"))
    table.step(FactoredAction(ActionType.Discard, card_target=(0, 1)))
    table.game.debug_set(chips=1_000_000)
    table.step(FactoredAction(ActionType.PlayHand, card_target=(0,)))
    assert table._unseen == frozenset()


def test_a_play_with_a_face_down_card_keeps_hand_order():
    game = under("bl_wheel", "HIDE0")
    assert order_can_change(game, [i for i in range(len(game.hand)) if i not in down(game)][:2])
    s = game.to_dict()
    s["areas"]["hand"][0]["facing"] = "back"
    assert not order_can_change(Game.from_dict(s), [0, 1])
