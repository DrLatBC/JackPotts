"""Training examples on disk: one ``.npz`` shard per few hundred games.

A shard is a cache built from replays by ``rl.convert`` and can always be rebuilt;
it is stamped with the Jackdaw version and action-space version it was made on.
One example is one bot decision: the view before it (``rl.features.View``) and the
action the bot took. Lists that vary in length (hand, jokers, shop...) are stored
end to end with a count per example.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jackdaw.env.action_space import ACTION_VERSION, NUM_ACTION_TYPES
from jackdaw.env.game_spec import FactoredAction
from jackdaw.env.observation import D_CONSUMABLE, D_GLOBAL, D_JOKER, D_PLAYING_CARD, D_SHOP

from rl.jackdaw_access import engine_version
from rl.features import (
    D_CARD_EXTRA, D_CONS_EXTRA, D_DECK, D_HAND_SIGHT, D_ITEM, D_JOKER_EXTRA, D_LIVE, D_PACK_EXTRA,
    D_PLAY, D_ROUND, D_RUN_EXTRA, D_SHOP_CARD, D_SIGHT, D_SPECIAL, D_UPCOMING, ENTITY_SLOT,
    ENTITY_TYPES, View,
)

D_GLOB_EXTRA = D_DECK + D_UPCOMING

FORMAT = 1

# Example flags.
FOLDED = 1
"""A play the bot made after reordering its hand, stored as one play of the cards it
chose, seen from before the reorder."""
ORDER_MATTERS = 2
"""A folded play that scores differently in hand order than in the bot's order."""
BELL = 4
"""Cerulean Bell forces a card into the selection."""
CAPPED = 8
"""Reorder moves beyond the environment's cap come before this action, unseen."""
BOSS_ZEROED = 16
"""A play the boss scores 0 while another play scores: the game takes it, the model may
not make it (``rl.legal``), so imitation training leaves it out."""

# Reorder moves the examples leave out, replayed on the game before the action: a
# joker or hand card moving one place left.
PRE_JOKER_LEFT = 0
PRE_HAND_LEFT = 1000

RAGGED: dict[str, tuple[int, type]] = {
    "hand": (D_PLAYING_CARD, np.float32),
    "joker": (D_JOKER, np.float32),
    "cons": (D_CONSUMABLE, np.float32),
    "shop": (D_SHOP, np.float32),
    "pack": (D_PLAYING_CARD, np.float32),
    "cons_extra": (D_CONS_EXTRA, np.float32),
    "pack_extra": (D_PACK_EXTRA, np.float32),
    "card_mask": (0, np.bool_),
    "emask": (0, np.bool_),
    "pre": (0, np.int16),
    "zeroed": (0, np.int64),
    "hand_extra": (D_CARD_EXTRA, np.float32),
    "pack_card_extra": (D_CARD_EXTRA, np.float32),
    "joker_extra": (D_JOKER_EXTRA, np.float32),
    "plays": (D_PLAY, np.float32),
    "play_bits": (0, np.int64),
    "joker_live": (D_LIVE, np.float32),
    "cons_live": (D_LIVE, np.float32),
    "shop_live": (D_LIVE, np.float32),
    "pack_live": (D_LIVE, np.float32),
    "shop_card": (D_SHOP_CARD, np.float32),
    "hand_sight": (D_HAND_SIGHT, np.float16),
    "cons_item": (D_ITEM, np.float16),
    "pack_item": (D_ITEM, np.float16),
    "shop_aim": (D_JOKER_EXTRA, np.float16),
    "pack_aim": (D_JOKER_EXTRA, np.float16),
    "special": (D_SPECIAL, np.int16),
}
# Ragged fields added after shards were first written, each with the list it runs
# parallel to (None: its own length, empty in an old shard).
LATER: dict[str, str | None] = {
    "hand_extra": "hand", "pack_card_extra": "pack", "joker_extra": "joker",
    "plays": None, "play_bits": None,
    "joker_live": "joker", "cons_live": "cons", "shop_live": "shop", "pack_live": "pack", "shop_card": "shop",
    "hand_sight": "hand", "cons_item": "cons", "pack_item": "pack", "shop_aim": "shop", "pack_aim": "pack",
    "special": None,
}


def cards_to_bits(cards) -> int:
    bits = 0
    for c in cards or ():
        bits |= 1 << int(c)
    return bits


def bits_to_cards(bits: int) -> tuple[int, ...]:
    return tuple(i for i in range(int(bits).bit_length()) if (int(bits) >> i) & 1)


class ShardWriter:
    """Collects examples game by game and writes them as one shard."""

    def __init__(self) -> None:
        self._fixed: dict[str, list] = {k: [] for k in (
            "glob", "round", "glob_extra", "run_extra", "run_sight", "splits", "type_mask", "min_sel", "max_sel", "forced", "act_type",
            "act_entity", "act_cards", "exec_cards", "flags", "game", "emask_len",
        )}
        self._rag: dict[str, list] = {k: [] for k in RAGGED}
        self._rag_n: dict[str, list] = {k: [] for k in RAGGED}
        self._games: dict[str, list] = {k: [] for k in (
            "seed", "won", "final", "n_examples", "source", "deck", "stake",
        )}

    @property
    def n_games(self) -> int:
        return len(self._games["seed"])

    def start_game(self, seed: str, source: str, deck: str, stake: int) -> None:
        """Begin a game: its seed, the replay file it came from, and the deck key
        (``"b_blue"``) and stake number it was played on."""
        self._games["seed"].append(seed)
        self._games["source"].append(source)
        self._games["deck"].append(deck)
        self._games["stake"].append(stake)
        self._games["n_examples"].append(0)

    def end_game(self, won: bool, final: dict) -> None:
        self._games["won"].append(bool(won))
        self._games["final"].append((final["ante"], final["round"], final["money"]))

    def add(
        self,
        view: View,
        action: FactoredAction,
        *,
        exec_cards: tuple[int, ...] | None = None,
        pre: list[int] | None = None,
        flags: int = 0,
    ) -> None:
        obs, mask = view.obs, view.mask
        f = self._fixed
        f["glob"].append(obs.global_context.copy())
        f["round"].append(view.round_extra.copy())
        f["glob_extra"].append(np.zeros(D_GLOB_EXTRA, np.float32) if view.glob_extra is None
                               else view.glob_extra.copy())
        f["run_extra"].append(np.zeros(D_RUN_EXTRA, np.float32) if view.run_extra is None
                              else view.run_extra.copy())
        f["run_sight"].append(np.zeros(D_SIGHT, np.float32) if view.run_sight is None
                              else view.run_sight.copy())
        f["splits"].append(view.splits)
        f["type_mask"].append(mask.type_mask.copy())
        f["min_sel"].append(mask.min_card_select)
        f["max_sel"].append(mask.max_card_select)
        f["forced"].append(-1 if mask.forced_card is None else mask.forced_card)
        f["act_type"].append(int(action.action_type))
        f["act_entity"].append(-1 if action.entity_target is None else action.entity_target)
        f["act_cards"].append(cards_to_bits(action.card_target))
        f["exec_cards"].append(
            cards_to_bits(action.card_target if exec_cards is None else exec_cards)
        )
        f["flags"].append(flags)
        f["game"].append(self.n_games - 1)
        lens = np.zeros(len(ENTITY_TYPES), np.int16)
        parts = []
        for slot, t in enumerate(ENTITY_TYPES):
            m = mask.entity_masks.get(t)
            if m is not None:
                lens[slot] = len(m)
                parts.append(m)
        f["emask_len"].append(lens)
        rows = {
            "hand": obs.hand_cards, "joker": obs.jokers, "cons": obs.consumables,
            "shop": obs.shop_cards, "pack": obs.pack_cards, "cons_extra": view.cons_extra,
            "pack_extra": view.pack_extra, "card_mask": mask.card_mask,
            "emask": np.concatenate(parts) if parts else np.zeros(0, np.bool_),
            "pre": np.asarray(pre or [], np.int16),
            "zeroed": np.asarray(view.zeroed, np.int64),
            "hand_extra": _or_zeros(view.hand_extra, len(obs.hand_cards), D_CARD_EXTRA),
            "pack_card_extra": _or_zeros(view.pack_card_extra, len(obs.pack_cards), D_CARD_EXTRA),
            "joker_extra": _or_zeros(view.joker_extra, len(obs.jokers), D_JOKER_EXTRA),
            "plays": _or_zeros(view.plays, 0, D_PLAY),
            "play_bits": np.zeros(0, np.int64) if view.play_bits is None else view.play_bits,
            "joker_live": _or_zeros(view.joker_live, len(obs.jokers), D_LIVE),
            "cons_live": _or_zeros(view.cons_live, len(obs.consumables), D_LIVE),
            "shop_live": _or_zeros(view.shop_live, len(obs.shop_cards), D_LIVE),
            "pack_live": _or_zeros(view.pack_live, len(obs.pack_cards), D_LIVE),
            "shop_card": _or_zeros(view.shop_card, len(obs.shop_cards), D_SHOP_CARD),
            "hand_sight": _or_zeros(view.hand_sight, len(obs.hand_cards), D_HAND_SIGHT),
            "cons_item": _or_zeros(view.cons_item, len(obs.consumables), D_ITEM),
            "pack_item": _or_zeros(view.pack_item, len(obs.pack_cards), D_ITEM),
            "shop_aim": _or_zeros(view.shop_aim, len(obs.shop_cards), D_JOKER_EXTRA),
            "pack_aim": _or_zeros(view.pack_aim, len(obs.pack_cards), D_JOKER_EXTRA),
            "special": _or_zeros(view.special, 0, D_SPECIAL),
        }
        for name, arr in rows.items():
            self._rag[name].append(np.array(arr, copy=True))
            self._rag_n[name].append(len(arr))
        self._games["n_examples"][-1] += 1

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **self.arrays())
        tmp.replace(path)

    def arrays(self) -> dict[str, np.ndarray]:
        """Everything collected so far, as a shard's arrays."""
        out: dict[str, np.ndarray] = {
            "format": np.int64(FORMAT),
            "jackdaw": np.str_(engine_version()),
            "action_version": np.int64(ACTION_VERSION),
        }
        f = self._fixed
        n = len(f["act_type"])
        out["glob"] = np.asarray(f["glob"], np.float32).reshape(n, D_GLOBAL)
        out["round"] = np.asarray(f["round"], np.float32).reshape(n, D_ROUND)
        out["glob_extra"] = np.asarray(f["glob_extra"], np.float32).reshape(n, D_GLOB_EXTRA)
        out["run_extra"] = np.asarray(f["run_extra"], np.float32).reshape(n, D_RUN_EXTRA)
        out["run_sight"] = np.asarray(f["run_sight"], np.float32).reshape(n, D_SIGHT)
        out["splits"] = np.asarray(f["splits"], np.int16).reshape(n, 3)
        out["type_mask"] = np.asarray(f["type_mask"], np.bool_).reshape(n, NUM_ACTION_TYPES)
        for name, dtype in (("min_sel", np.int8), ("max_sel", np.int8), ("forced", np.int8),
                            ("act_type", np.int8), ("act_entity", np.int16),
                            ("act_cards", np.int64), ("exec_cards", np.int64),
                            ("flags", np.uint8), ("game", np.int32)):
            out[name] = np.asarray(f[name], dtype)
        out["emask_len"] = np.asarray(f["emask_len"], np.int16).reshape(n, len(ENTITY_TYPES))
        for name, (width, dtype) in RAGGED.items():
            shape = (-1, width) if width else (-1,)
            parts = self._rag[name]
            out[name] = (np.concatenate(parts).astype(dtype, copy=False).reshape(shape)
                         if parts else np.zeros((0, width) if width else (0,), dtype))
            out[name + "_n"] = np.asarray(self._rag_n[name], np.int32)
        g = self._games
        out["g_seed"] = np.asarray(g["seed"], np.str_)
        out["g_source"] = np.asarray(g["source"], np.str_)
        out["g_deck"] = np.asarray(g["deck"], np.str_)
        out["g_stake"] = np.asarray(g["stake"], np.int8)
        out["g_won"] = np.asarray(g["won"], np.bool_)
        out["g_final"] = np.asarray(g["final"], np.int32).reshape(len(g["seed"]), 3)
        out["g_n"] = np.asarray(g["n_examples"], np.int32)
        return out


def _or_zeros(rows: np.ndarray | None, n: int, width: int) -> np.ndarray:
    return np.zeros((n, width), np.float32) if rows is None else rows


def examples_of(views: list[View]) -> Examples:
    """Views with no action yet (a model is about to choose one), as examples."""
    writer = ShardWriter()
    writer.start_game("", "", "", 0)
    for view in views:
        writer.add(view, FactoredAction(action_type=0))
    writer.end_game(False, {"ante": 0, "round": 0, "money": 0})
    return Examples(writer.arrays())


@dataclass
class Examples:
    """Examples in memory: the arrays of one shard, or of several joined."""

    arrays: dict[str, np.ndarray]

    def __post_init__(self) -> None:
        if "round" not in self.arrays:  # shards without the round columns read as zeros
            self.arrays["round"] = np.zeros((len(self.arrays["act_type"]), D_ROUND), np.float32)
        if "zeroed" not in self.arrays:  # shards from before the boss-rule mask zero nothing
            self.arrays["zeroed"] = np.zeros(0, np.int64)
            self.arrays["zeroed_n"] = np.zeros(len(self.arrays["act_type"]), np.int32)
        n = len(self.arrays["act_type"])
        if "glob_extra" not in self.arrays:
            self.arrays["glob_extra"] = np.zeros((n, D_GLOB_EXTRA), np.float32)
        if "run_extra" not in self.arrays:
            self.arrays["run_extra"] = np.zeros((n, D_RUN_EXTRA), np.float32)
        if "run_sight" not in self.arrays:
            self.arrays["run_sight"] = np.zeros((n, D_SIGHT), np.float32)
        for name, along in LATER.items():  # older shards read these as zeros
            if name in self.arrays:
                continue
            width, dtype = RAGGED[name]
            counts = (self.arrays[along + "_n"] if along else np.zeros(n, np.int32)).astype(np.int32)
            shape = (int(counts.sum()), width) if width else (int(counts.sum()),)
            self.arrays[name], self.arrays[name + "_n"] = np.zeros(shape, dtype), counts
        self.start: dict[str, np.ndarray] = {}
        for name in RAGGED:
            n = self.arrays[name + "_n"].astype(np.int64)
            self.start[name] = np.concatenate([[0], np.cumsum(n)])
        self.g_start = np.concatenate([[0], np.cumsum(self.arrays["g_n"].astype(np.int64))])

    def __len__(self) -> int:
        return len(self.arrays["act_type"])

    def __getitem__(self, name: str) -> np.ndarray:
        return self.arrays[name]

    @property
    def n_games(self) -> int:
        return len(self.arrays["g_seed"])

    def rows(self, name: str, i: int) -> np.ndarray:
        s = self.start[name]
        return self.arrays[name][s[i]:s[i + 1]]

    def entity_mask(self, i: int, action_type: int) -> np.ndarray:
        """The mask over the items the action type points at, for example ``i``."""
        lens = self.arrays["emask_len"][i]
        slot = ENTITY_SLOT[int(action_type)]
        at = self.start["emask"][i] + int(lens[:slot].sum())
        return self.arrays["emask"][at:at + int(lens[slot])]

    def game_examples(self, g: int) -> range:
        return range(int(self.g_start[g]), int(self.g_start[g + 1]))

    def action(self, i: int) -> FactoredAction:
        """The bot's action for example ``i``, as the model is asked to predict it."""
        return self._action(i, "act_cards")

    def exec_action(self, i: int) -> FactoredAction:
        """The action that replays example ``i`` on a game the example's ``pre`` moves
        were applied to."""
        return self._action(i, "exec_cards")

    def _action(self, i: int, cards: str) -> FactoredAction:
        a = self.arrays
        bits = int(a[cards][i])
        entity = int(a["act_entity"][i])
        return FactoredAction(
            action_type=int(a["act_type"][i]),
            card_target=bits_to_cards(bits) if bits else None,
            entity_target=None if entity < 0 else entity,
        )


def load_shard(path: str | Path) -> Examples:
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    if int(arrays["format"]) != FORMAT:
        raise ValueError(f"{path}: shard format {arrays['format']}, expected {FORMAT}")
    return Examples(arrays)


def load_shards(paths) -> Examples:
    """Several shards joined into one set of examples, games renumbered in order."""
    shards = [load_shard(p).arrays for p in paths]
    if not shards:
        raise ValueError("no shards to load")
    return join(shards)


def join(shards: list[dict[str, np.ndarray]]) -> Examples:
    """Shards' arrays joined into one set of examples, games renumbered in order."""
    stamps = {(str(s["jackdaw"]), int(s["action_version"])) for s in shards}
    if len(stamps) != 1:
        raise ValueError(f"shards were made on different simulator versions: {sorted(stamps)}")
    out: dict[str, np.ndarray] = {k: shards[0][k] for k in ("format", "jackdaw", "action_version")}
    offset = 0
    games = []
    for s in shards:
        games.append(s["game"] + offset)
        offset += len(s["g_seed"])
    for key in shards[0]:
        if key in out:
            continue
        out[key] = np.concatenate(games if key == "game" else [s[key] for s in shards])
    return Examples(out)
