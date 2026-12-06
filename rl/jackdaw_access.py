"""The one place ``rl`` reads Jackdaw's private attributes.

Jackdaw's public API has no equivalent for these: the observation, mask and state summary
in one engine call (``env_view``), the raw snapshot text, the hands' this-round play counts,
and an environment set to an existing game. Each is reached here by name, so a Jackdaw
upgrade that renames one raises ``JackdawAPIError`` naming the installed version, instead
of failing somewhere else or silently creating a new attribute.
"""

from __future__ import annotations

import importlib.metadata
import json
from typing import Any

from jackdaw.core.views import CardView
from jackdaw.env import balatro_env
from jackdaw.env.balatro_env import BalatroEnvironment

WRITTEN_FOR = "0.2.6+jackpotts.1"


class JackdawAPIError(RuntimeError):
    """A private Jackdaw attribute ``rl`` relies on is missing from the installed Jackdaw."""


def jackdaw_version() -> str:
    try:
        return importlib.metadata.version("jackdaw")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def engine_version() -> str:
    """The Jackdaw release whose engine is installed. Our fork's builds of it (a ``+`` label)
    add reads and play the same runs, so saved policies and shards carry the release."""
    return jackdaw_version().split("+")[0]


def _missing(what: str) -> JackdawAPIError:
    return JackdawAPIError(
        f"jackdaw {jackdaw_version()} has no {what}, which rl reads; rl/jackdaw_access.py "
        f"was written for jackdaw {WRITTEN_FOR} and needs updating for this version")


def _get(obj: Any, name: str, what: str) -> Any:
    try:
        return getattr(obj, name)
    except AttributeError as e:
        raise _missing(what) from e


def _set(obj: Any, name: str, value: Any, what: str) -> None:
    """Sets an attribute that must already exist: assigning a renamed one would only add a
    new attribute nothing reads."""
    _get(obj, name, what)
    setattr(obj, name, value)


_rust_view = _get(balatro_env, "_rust_view", "jackdaw.env.balatro_env._rust_view")


def env_view(game, legality: str, free: bool) -> tuple:
    """``(observation, action mask, GameState, shop splits)`` for ``game`` (a
    ``jackdaw.core.Game``), read the way ``BalatroEnvironment`` reads them. ``free``: the
    mask may offer reordering moves."""
    read = _get(_get(game, "_g", "Game._g"), "env_view", "Game._g.env_view")
    return _rust_view(read(legality, free))


def snapshot(game) -> dict:
    """``game.to_dict()`` without its second pass over the whole tree: Jackdaw writes the
    rare non-finite number as ``{"$f": ...}``."""
    text = _get(_get(game, "_g", "Game._g"), "snapshot", "Game._g.snapshot")()
    return json.loads(text, object_hook=_special_float)


def compact_view(game) -> dict:
    """``game.bot_view()`` with the draw pile counted (``cards.tally``) instead of listed
    and without the hands' examples (the fork's read)."""
    return json.loads(_get(_get(game, "_g", "Game._g"), "bot_view_compact",
                           "Game._g.bot_view_compact")())


def scoring_snapshot(game) -> dict:
    """The sections and card fields of ``game.to_dict()`` that ``fork_view.augment`` and
    ``rl.features.round_targets`` read (the fork's read)."""
    text = _get(_get(game, "_g", "Game._g"), "scoring_snapshot", "Game._g.scoring_snapshot")()
    return json.loads(text, object_hook=_special_float)


def cards(game, area: str) -> tuple:
    """``game.hand``, ``game.jokers`` and the like (``area`` is the view's name) without
    their second pass over the whole tree, as ``snapshot``."""
    text = _get(_get(game, "_g", "Game._g"), "view", "Game._g.view")(area)
    return tuple(CardView.from_snapshot(c) for c in json.loads(text, object_hook=_special_float))


def _special_float(d: dict):
    return float(d["$f"]) if len(d) == 1 and "$f" in d else d


def played_this_round(game) -> dict[str, float]:
    """Each poker hand's times played this round, by name. ``game.hand_levels`` leaves the
    count out, and the game keeps it through the shop until the next blind."""
    hands = _get(game, "_view", "Game._view")("hands")
    return {name: h.get("played_this_round", 0) for name, h in hands.items()}


def pack_picks(game) -> float:
    """How many more cards may be taken from the opened pack; 0 when none is open."""
    pack = _get(game, "_view", "Game._view")("pack")
    return float(pack["choices_remaining"]) if pack else 0.0


def last_copied(game) -> str | None:
    """The Tarot or Planet card The Fool would copy now. Reads the whole snapshot, the only
    place Jackdaw shows it."""
    return snapshot(game)["game"]["last_tarot_planet"]


def orbital_hands(game) -> dict[str, str]:
    """The poker hand an Orbital Tag from this ante's ``"Small"`` and ``"Big"`` blind levels
    up. Reads the whole snapshot, as ``last_copied``."""
    snap = snapshot(game)
    return snap["game"]["orbital_choices"].get(str(int(snap["round_resets"]["ante"])), {})


def ends_on_win(env: BalatroEnvironment) -> bool:
    return _get(env, "_end_on_win", "BalatroEnvironment._end_on_win")


def attach(env: BalatroEnvironment, game) -> dict:
    """Make ``game`` (which ``env`` takes over) the environment's run, and return the step
    info for it, as ``reset`` would."""
    _set(_get(env, "_adapter", "BalatroEnvironment._adapter"), "_game", game,
         "DirectAdapter._game")
    legality = _get(env, "_legality", "BalatroEnvironment._legality")()
    free = _get(env, "_free_moves_allowed", "BalatroEnvironment._free_moves_allowed")()
    obs, mask, state, splits = env_view(game, legality, free)
    _set(env, "_state", state, "BalatroEnvironment._state")
    return {"game": game, "state": state, "shop_splits": splits, "observation": obs,
            "action_mask": mask}


def copy_env(env: BalatroEnvironment) -> tuple[BalatroEnvironment, dict]:
    """An independent environment at the same point of the same run (its settings, step
    and free-move counts, episode fields and a clone of its game), and its step info."""
    def field(name: str):
        return _get(env, name, f"BalatroEnvironment.{name}")

    new = BalatroEnvironment(
        field("_adapter_factory"), back_keys=field("_back_keys"), stakes=field("_stakes"),
        max_steps=field("_max_steps"), end_on_win=field("_end_on_win"),
        max_free_moves=env.max_free_moves, on_refusal=env.on_refusal,
    )
    for name in ("_step_count", "_free_moves"):
        _set(new, name, field(name), f"BalatroEnvironment.{name}")
    new.episode_length, new.episode_won, new.episode_ante = (
        env.episode_length, env.episode_won, env.episode_ante)
    return new, attach(new, field("_adapter").game.clone())
