"""Which moves the model may make at a decision point.

Jackdaw's mask (``View.mask``) gives the action types and items the game takes, how
many hand cards a play or discard selects and the card Cerulean Bell forces. This
module adds the rest:

- how many hand cards a consumable or pack card targets (``targets``): Jackdaw's
  target info says Aura needs none, yet a use of it selects exactly one card, and that
  card must have no edition;
- the boss mask: no play the boss scores 0 while another play still scores
  (``ZEROING_BOSSES``).

One rule answers for a single view (``card_sets``, ``check``) and for a batch of stored
examples (``selections``), so conversion, training and play agree on every selection.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from jackdaw.env.action_space import ActionMask, ActionType, get_consumable_target_info
from jackdaw.env.game_spec import FactoredAction
from jackdaw.env.observation import center_key_id

from rl.features import HAND_EDITION, View, item_ids

MAX_SELECT = 5
PLAY, DISCARD = int(ActionType.PlayHand), int(ActionType.Discard)
USE, PICK = int(ActionType.UseConsumable), int(ActionType.PickPackCard)
AURA_ID = center_key_id("c_aura")

ZEROING_BOSSES = frozenset({"bl_eye", "bl_mouth", "bl_psychic"})
"""Bosses that score a play 0: The Eye (a hand type already played this round), The
Mouth (any type but the round's first), The Psychic (fewer than five cards)."""
_AFTER_FIRST_HAND = frozenset({"bl_eye", "bl_mouth"})
"""The zeroing bosses that zero nothing until the round's first hand is played."""

BOSS_ZEROED = "the boss scores this play 0 while another play scores"
"""``check``'s answer for a move the game takes and the boss mask leaves out."""


class Subsets:
    """Every selection of 1 to 5 cards from a hand of ``n``, in one fixed order."""

    _cache: dict[int, "Subsets"] = {}

    def __init__(self, n: int) -> None:
        sets = [c for size in range(1, MAX_SELECT + 1) for c in combinations(range(n), size)]
        self.member = np.zeros((len(sets), n), np.float32)
        self.bits = np.zeros(len(sets), np.int64)
        self.size = np.zeros(len(sets), np.int64)
        for row, cards in enumerate(sets):
            self.member[row, list(cards)] = 1.0
            self.bits[row] = sum(1 << c for c in cards)
            self.size[row] = len(cards)
        self.index = {int(b): row for row, b in enumerate(self.bits)}
        self._on: dict = {}

    def tensors(self, device):
        """``member`` and ``size`` as tensors on ``device``."""
        if device not in self._on:
            import torch

            self._on[device] = (torch.from_numpy(self.member).to(device),
                                torch.from_numpy(self.size).to(device))
        return self._on[device]

    @classmethod
    def of(cls, n: int) -> "Subsets":
        if n not in cls._cache:
            cls._cache[n] = cls(n)
        return cls._cache[n]


@dataclass
class Asked:
    """What the rule reads for a batch of moves, one row each: the move's type and item
    (-1 for none), the play and discard bounds, the item's ``(needs targets, min, max)``
    and item id (zeros and -1 without one), the hand cards the mask offers and those
    without an edition (as bits), the forced card (-1 for none), and the plays the boss
    scores 0 (as bits)."""

    types: np.ndarray
    entities: np.ndarray
    min_sel: np.ndarray
    max_sel: np.ndarray
    targets: np.ndarray
    items: np.ndarray
    cards: np.ndarray
    plain: np.ndarray
    forced: np.ndarray
    zeroed: list[np.ndarray]


def _bounds(asked: Asked):
    """Per row: whether the move selects cards, how many at least and at most, and which
    cards it may select (as bits)."""
    t, e = asked.types, asked.entities
    has = (t == PLAY) | (t == DISCARD)
    low = np.where(has, asked.min_sel, 0).astype(np.int64)
    high = np.where(has, asked.max_sel, 0).astype(np.int64)
    item = ((t == USE) | (t == PICK)) & (e >= 0)
    has = has | (item & (asked.targets[:, 0] > 0.5))
    low = np.where(item, asked.targets[:, 1], low).astype(np.int64)
    high = np.where(item, asked.targets[:, 2], high).astype(np.int64)
    selectable = np.where(item & (asked.items == AURA_ID), asked.cards & asked.plain, asked.cards)
    return has, low, high, selectable


def _legal(subsets: Subsets, asked: Asked, rows: np.ndarray, low, high, selectable) -> np.ndarray:
    """(rows, subsets): the selections each of ``rows`` may make."""
    size, bits = subsets.size[None, :], subsets.bits[None, :]
    ok = (size >= low[:, None]) & (size <= high[:, None])
    ok &= (bits & ~selectable[:, None]) == 0
    forced = asked.forced[rows]
    need = np.where(forced >= 0, np.int64(1) << np.maximum(forced, 0), 0)
    ok &= (bits & need[:, None]) == need[:, None]
    for k, row in enumerate(rows):
        if asked.types[row] == PLAY and len(asked.zeroed[row]):
            ok[k] &= ~np.isin(subsets.bits, asked.zeroed[row])
    return ok


def selections(prep, idx: np.ndarray, rows: np.ndarray, types: np.ndarray, entities: np.ndarray):
    """The card-selecting moves among ``rows`` (positions in the batch; example
    ``idx[row]``, move type ``types[row]``, item ``entities[row]``), grouped by hand
    size: ``(rows, subsets, legal)`` per group. ``prep`` is a ``rl.model.Prepared``."""
    asked = prep.asked(idx[rows], types[rows], entities[rows])
    has, low, high, selectable = _bounds(asked)
    keep = np.flatnonzero(has)
    sizes = prep.n_hand[idx[rows[keep]]]
    for n in np.unique(sizes):
        at = keep[sizes == n]
        subsets = Subsets.of(int(n))
        yield rows[at], subsets, _legal(subsets, asked, at, low[at], high[at], selectable[at])


def _bits(flags) -> int:
    return sum(1 << int(i) for i in np.flatnonzero(flags))


def _asked(view: View, action_type: int, entity: int | None) -> Asked:
    """The one move ``(action_type, entity)`` at ``view``."""
    targets, item = np.zeros(3, np.float32), -1
    if entity is not None and action_type == USE:
        targets, item = view.cons_extra[entity], int(item_ids(view.obs.consumables[entity, :1])[0])
    elif entity is not None and action_type == PICK:
        targets, item = view.pack_extra[entity, 1:], int(view.pack_extra[entity, 0])
    mask = view.mask
    return Asked(
        types=np.array([action_type]), entities=np.array([-1 if entity is None else entity]),
        min_sel=np.array([mask.min_card_select]), max_sel=np.array([mask.max_card_select]),
        targets=np.asarray(targets, np.float32)[None], items=np.array([item]),
        cards=np.array([_bits(mask.card_mask)], np.int64),
        plain=np.array([_bits(view.obs.hand_cards[:, HAND_EDITION] == 0)], np.int64),
        forced=np.array([-1 if mask.forced_card is None else mask.forced_card]),
        zeroed=[np.asarray(view.zeroed, np.int64)],
    )


def card_sets(view: View, action_type: int, entity: int | None) -> list[tuple[int, ...]]:
    """Every card selection the model may make for the move, as sorted index tuples;
    none for a move that selects no cards."""
    asked = _asked(view, action_type, entity)
    has, low, high, selectable = _bounds(asked)
    if not has[0]:
        return []
    subsets = Subsets.of(len(view.mask.card_mask))
    ok = _legal(subsets, asked, np.zeros(1, np.int64), low, high, selectable)[0]
    return [tuple(int(c) for c in np.flatnonzero(subsets.member[r])) for r in np.flatnonzero(ok)]


def check(view: View, action: FactoredAction) -> str | None:
    """Why the model may not make ``action`` at ``view``, or ``None`` when it may.
    ``BOSS_ZEROED`` is a move the game takes that the boss mask leaves out."""
    mask = view.mask
    t = action.action_type
    name = ActionType(t).name
    if not mask.type_mask[t]:
        return f"{name} is not in the type mask"
    entity = action.entity_target
    if entity is not None:
        entities = mask.entity_masks.get(ActionType(t))
        if entities is None or entity >= len(entities):
            return f"{name} has no item {entity}"
        if not entities[entity]:
            return f"{name} item {entity} is masked"
    asked = _asked(view, t, entity)
    has, low, high, selectable = _bounds(asked)
    cards = action.card_target
    if cards is None:
        return f"{name} without cards" if t in (PLAY, DISCARD) else None
    if not has[0]:
        return f"{name} takes no cards but has {cards}"
    if not low[0] <= len(cards) <= high[0]:
        return f"{name} selects {len(cards)} cards, bounds {(int(low[0]), int(high[0]))}"
    n = len(mask.card_mask)
    if any(c >= n or not (int(selectable[0]) >> c) & 1 for c in cards):
        return f"{name} selects a card it may not: {cards}"
    if mask.forced_card is not None and mask.forced_card not in cards:
        return f"{name} leaves out the forced card: {cards}"
    if t == PLAY and sum(1 << c for c in cards) in view.zeroed:
        return BOSS_ZEROED
    return None


def targets(game, area: str, index: int, item: int) -> tuple[float, int, int]:
    """``(needs targets, min, max)`` for the consumable at ``index`` of ``area``
    (``"consumables"`` or ``"pack_cards"``), whose item id is ``item``."""
    if item == AURA_ID:
        return 1.0, 1, 1
    low, high, needs = get_consumable_target_info(game, area, index)
    return float(needs), low, high


def zeroed_plays(game, mask: ActionMask) -> tuple[int, ...]:
    """The legal plays the boss in force scores 0, as card bits, when at least one legal
    play still scores; otherwise none. The engine's own preview judges each play, so a
    disabled boss or a joker that changes hand types is accounted for."""
    if not mask.type_mask[ActionType.PlayHand]:
        return ()
    blind = game._view("blind")
    key = blind.get("key") if blind else None
    if key not in ZEROING_BOSSES or blind.get("disabled"):
        return ()
    if key in _AFTER_FIRST_HAND and not any(
            h.get("played_this_round", 0) for h in game._view("hands").values()):
        return ()
    subsets = Subsets.of(len(mask.card_mask))
    need = 0 if mask.forced_card is None else 1 << mask.forced_card
    ok = ((subsets.size >= mask.min_card_select) & (subsets.size <= mask.max_card_select)
          & ((subsets.bits & ~_bits(mask.card_mask)) == 0) & ((subsets.bits & need) == need))
    sets = subsets.bits[ok]
    zeroed = tuple(int(b) for b, row in zip(sets, np.flatnonzero(ok))
                   if game.preview_play(np.flatnonzero(subsets.member[row]).tolist()).debuffed)
    return zeroed if len(zeroed) < len(sets) else ()


def without(view: View, refused: set[tuple[int, int | None]]) -> View:
    """The view with the refused moves taken out of its mask. A move without an item
    takes its whole type out; one with an item takes out that item."""
    if not refused:
        return view
    mask = view.mask
    types = mask.type_mask.copy()
    entities = {t: m.copy() for t, m in mask.entity_masks.items()}
    for t, e in refused:
        if e is None or ActionType(t) not in entities:
            types[t] = False
            continue
        entities[ActionType(t)][e] = False
        if not entities[ActionType(t)].any():
            types[t] = False
    return replace(view, mask=replace(mask, type_mask=types, entity_masks=entities))
