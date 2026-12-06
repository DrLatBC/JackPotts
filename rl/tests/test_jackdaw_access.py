"""rl.jackdaw_access: the one module that reads Jackdaw's private attributes."""

import importlib.metadata

import pytest
from jackdaw.core import Game

from rl import jackdaw_access as ja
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
