"""rl.jackdaw_access: the one module that reads Jackdaw's private attributes."""

import importlib.metadata

import pytest
from jackdaw.core import Game

from rl import jackdaw_access as ja
from rl.features import EDITIONS, ENHANCEMENTS, RANKS, SEALS, SUITS
from rl.ordering import augment, bot_state
from rl.playback import make_env


class _Renamed:
    """A game whose engine handle Jackdaw has renamed."""

    _view = None


def test_a_missing_attribute_names_the_installed_jackdaw():
    with pytest.raises(ja.JackdawAPIError) as err:
        ja.env_view(_Renamed(), "vanilla", True)
    message = str(err.value)
    assert "Game._g" in message
    assert f"jackdaw {importlib.metadata.version('jackdaw')}" in message
    assert ja.WRITTEN_FOR in message


def test_setting_a_renamed_attribute_fails_instead_of_adding_it():
    env = make_env("b_red", 1)
    env.reset(seed="ACCESS01")
    with pytest.raises(ja.JackdawAPIError, match="DirectAdapter._renamed"):
        ja._set(env._adapter, "_renamed", None, "DirectAdapter._renamed")
    assert not hasattr(env._adapter, "_renamed")


def test_the_installed_jackdaw_has_every_attribute_read():
    game = Game.new("b_red", 1, "ACCESS01")
    obs, mask, state, splits = ja.env_view(game, "vanilla", True)
    assert mask.type_mask.any() and len(splits) == 3
    assert ja.snapshot(game) == game.to_dict()
    assert set(ja.played_this_round(game)) == set(game.hand_levels)
    env = make_env("b_red", 1)
    env.reset(seed="ACCESS01")
    copy, info = ja.copy_env(env)
    assert ja.ends_on_win(copy) and info["game"].state_hash() == game.state_hash()


def _edited_game() -> Game:
    """A run in its first hand, with jokers that count the whole deck and every kind of
    changed card in the draw pile."""
    from jackdaw.engine import actions as A
    game = Game.new("b_red", 1, "ACCESS01")
    game.step(A.SelectBlind())
    snap = game.to_dict()
    deck = snap["areas"]["deck"]
    for i, center in enumerate(("m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone",
                                "m_gold", "m_lucky")):
        deck[i]["center"] = center
    for i, seal in enumerate(("Gold", "Red", "Blue", "Purple")):
        deck[i + 3]["seal"] = seal
    game.replace_state(snap)
    return game


def test_the_compact_reads_say_what_the_full_ones_do():
    game = _edited_game()
    full, small = game.bot_view(), ja.compact_view(game)
    deck, pile = full["cards"], small["cards"]
    cards = deck.pop("cards")
    tally = pile.pop("tally")
    for hand in full["hands"].values():
        hand.pop("example")
    sight = small.pop("sight")
    assert small == full
    snap = game.to_dict()
    assert sight["hands_played"] == snap["game"]["hands_played"]
    assert sight["most_played"] == snap["current_round"]["most_played_poker_hand"]
    assert sight["targets"]["idol_card"]["suit"] == snap["current_round"]["idol_card"]["suit"]
    upgraded = [c for pile in ("deck", "discard") for c in snap["areas"][pile]
                if c["center"] != "c_base" or c["edition"] or c["seal"] or c["ability"]["perma_bonus"]]
    assert len(sight["special"]) == len(upgraded) > 0

    suit = dict(zip("SHCD", SUITS))
    rank = dict(zip("23456789TJQKA", RANKS))
    mods = [c["modifier"] if isinstance(c["modifier"], dict) else {} for c in cards]
    faces = [(rank[c["value"]["rank"]], suit[c["value"]["suit"]]) for c, m in zip(cards, mods)
             if m.get("enhancement") != "STONE"]
    assert tally == [
        *(faces.count((r, s)) for r in RANKS for s in SUITS),
        *(sum(m.get("enhancement") == e for m in mods) for e in ENHANCEMENTS),
        *(sum(m.get("edition") == e for m in mods) for e in EDITIONS),
        *(sum(m.get("seal") == e for m in mods) for e in SEALS),
    ]
    assert sum(tally[52:60]) == 8 and sum(tally[-4:]) == 4

    # The fork's fields come out the same from the scoring parts of the snapshot.
    whole, part = bot_state(game), augment(ja.compact_view(game), ja.scoring_snapshot(game))
    for state in (whole, part):
        state.pop("cards")
        state.pop("sight", None)
        for hand in state["hands"].values():
            hand.pop("example", None)
    assert part == whole


def test_a_fork_build_is_its_release_engine(monkeypatch):
    monkeypatch.setattr(ja, "jackdaw_version", lambda: "0.2.6+jackpotts.1")
    assert ja.engine_version() == "0.2.6"
