"""The policy network and how examples become its input.

Every hand card, joker, consumable, shop item and pack card is one token: its
observation row, plus learned embeddings of which item it is (jokers, consumables,
shop items, pack cards) or of its rank, suit, enhancement, edition and seal (playing
cards). One more token carries the run-level numbers (``D_RUN``). A small transformer reads
the tokens. Three heads then pick an action the way Jackdaw's factored interface
takes it:

- the action type, from the run token;
- the item it points at (which shop card, which joker...), as a pointer over that
  item list's tokens;
- the hand cards it selects, by scoring every legal set of cards as a whole.

``Prepared`` holds a set of examples in the layout the network batches from. Every move's
log-probability comes from one walk of the three heads (``Heads``), whether the policy
picks the move or is given it:

- playing: ``act`` (the likeliest move, or one drawn with a seeded generator), ``choose``,
  ``complete`` (a given move, what it leaves out filled in) and ``weigh`` (what the model
  weighed at one decision point);
- learning: ``heads`` (each head's scores against the stored move, for imitation) and
  ``scored`` (the stored move's log-probability, entropy and value, for PPO).

``save_model``, ``load_model``, ``save_optimizer`` and ``load_optimizer`` keep checkpoints;
a checkpoint saved before the network gained inputs or parts loads widened with zeros.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from jackdaw.env.action_space import ACTION_VERSION, NUM_ACTION_TYPES, ActionType
from jackdaw.env.game_spec import FactoredAction
from jackdaw.env.observation import (
    D_CONSUMABLE,
    D_GLOBAL,
    D_JOKER,
    D_PLAYING_CARD,
    D_SHOP,
    NUM_CENTER_KEYS,
)

from rl.dataset import D_GLOB_EXTRA, Examples, bits_to_cards, cards_to_bits
from rl.jackdaw_access import engine_version
from rl.legal import MAX_SELECT, Asked, Subsets, selections
from rl.text import D_TEXT, table as text_table
from rl.features import (
    CONSUMABLE,
    D_CARD_EXTRA,
    D_HAND_SIGHT,
    D_ITEM,
    D_JOKER_EXTRA,
    D_LIVE,
    D_PLAY,
    D_ROUND,
    D_RUN_EXTRA,
    D_SHOP_CARD,
    D_SIGHT,
    EDITIONS,
    ENHANCEMENTS,
    ENTITY_LIST,
    ENTITY_SLOT,
    ENTITY_TYPES,
    HAND,
    HAND_EDITION,
    HAND_TYPES,
    JOKER,
    PACK,
    RANKS,
    SEALS,
    SHOP,
    SUITS,
)

VALUE_SCALE = 8.0
"""The value head predicts points / VALUE_SCALE, so its targets stay near 0 to 2."""
BEST_HAND = 13
"""The column of a hand card's row that marks it as part of the best hand."""
D_BEST = 5 + len(HAND_TYPES)
"""What the run token reads of the hand's legal plays (``best_plays``), so the choice between
playing, discarding and the rest knows what a play scores: whether the kernel scored any, the
best one's log total and its log over the chips still needed, whether it clears the blind,
the share of plays that do, and the best one's hand type (one column per ``HAND_TYPES``)."""
D_RUN = D_GLOBAL + D_ROUND + D_GLOB_EXTRA + D_RUN_EXTRA + D_BEST + D_SIGHT
"""The run token's input: the observation's global row, the round columns, the draw pile and
this ante's boss (``rl.features.deck_facts``, ``upcoming_boss``), the tags, pack picks, The
Fool's card and Orbital Tags' hands (``run_extras``), the best plays, then ``run_sight``."""
PLAY, DISCARD = int(ActionType.PlayHand), int(ActionType.Discard)
USE, PICK = int(ActionType.UseConsumable), int(ActionType.PickPackCard)

# Where each list's numbers sit in a token's feature vector: its observation row,
# then three more numbers for consumables and pack cards (needs targets, min and max
# targets) and for shop items (card, voucher or booster).
# Every token then ends with what jokers make of a playing card (hand and pack cards), a
# joker's target (held jokers), a joker's or Temperance's live values, a shop playing
# card's face, whether a hand card is in the best play, is forced and was played this ante,
# the edition and stickers of a consumable or a pack's joker, and the target of a joker in
# the shop or a pack, each zero elsewhere: columns
# added after the first saves, so they sit last, in the order they were added, and a
# saved network takes them with zero weights.
_WIDTHS = (D_PLAYING_CARD, D_JOKER, D_CONSUMABLE + 3, D_SHOP + 3, D_PLAYING_CARD + 3)
_AT = np.concatenate([[0], np.cumsum(_WIDTHS)])
CARD_EXTRA_AT = int(_AT[-1])
JOKER_EXTRA_AT = CARD_EXTRA_AT + D_CARD_EXTRA
LIVE_AT = JOKER_EXTRA_AT + D_JOKER_EXTRA
SHOP_CARD_AT = LIVE_AT + D_LIVE
BEST_PLAY_AT = SHOP_CARD_AT + D_SHOP_CARD
HAND_SIGHT_AT = BEST_PLAY_AT + 1
ITEM_AT = HAND_SIGHT_AT + D_HAND_SIGHT
AIM_AT = ITEM_AT + D_ITEM
D_TOKEN = AIM_AT + D_JOKER_EXTRA
_SPECIAL_SIZES = (len(RANKS) + 2, len(SUITS) + 1, len(ENHANCEMENTS) + 1, len(EDITIONS) + 2, len(SEALS) + 1)
D_SPECIAL_IN = sum(_SPECIAL_SIZES) + 3
"""Per card in the draw or discard pile that isn't plain (``rl.features.D_SPECIAL``), as the
network reads it: its first five numbers one-hot, the log of its bonus chips, then the last two."""
D_PLAY_IN = 7
"""Per play the card head reads (``play_inputs``): log chips, log mult, log total, log of
total over the chips still needed, whether it clears the blind, scoring cards / 5, and
whether the kernel scored it."""
_SEAL_COLUMN = 5
"""The column of a playing card's observation row that holds its seal."""
_LISTS = ("hand", "joker", "cons", "shop", "pack")

# Per action type: the list its item is in (-1: it points at nothing) and which
# part of the shop rows it counts from.
_TYPE_LIST = np.full(NUM_ACTION_TYPES, -1, np.int64)
_TYPE_PART = np.zeros(NUM_ACTION_TYPES, np.int64)
_TYPE_SLOT = np.zeros(NUM_ACTION_TYPES, np.int64)
for _t, (_list, _part) in ENTITY_LIST.items():
    _TYPE_LIST[_t], _TYPE_PART[_t], _TYPE_SLOT[_t] = _list, _part, ENTITY_SLOT[_t]


def _bits(flags: np.ndarray, example: np.ndarray, within: np.ndarray, n: int) -> np.ndarray:
    """Per example, the flagged positions as a bit set."""
    weights = np.where(flags, np.exp2(within.astype(np.float64)), 0.0)
    return np.bincount(example, weights=weights, minlength=n).astype(np.int64)


def best_plays(plays: np.ndarray, bits: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per example, the ``D_BEST`` columns and the best play's cards as bits (0 without
    plays). ``plays`` and ``bits`` are the examples' legal plays end to end, example ``e``'s
    from ``start[e]`` to ``start[e + 1]``. Of plays with the same total, the one with the
    fewest cards is the best."""
    n = len(start) - 1
    out, cards = np.zeros((n, D_BEST), np.float32), np.zeros(n, np.int64)
    count = np.diff(start)
    scored = np.flatnonzero(count)
    for at in range(0, len(scored), 20_000):  # a whole recording's plays are over 100 million rows
        ex = scored[at:at + 20_000]
        lo, hi = start[ex[0]], start[ex[-1] + 1]
        first, per = start[ex] - lo, count[ex]
        total, selected = plays[lo:hi, 3], bits[lo:hi]
        need = plays[start[ex], 5]
        best = np.maximum.reduceat(total, first)
        size = np.where(total == np.repeat(best, per), np.bitwise_count(selected), 99)
        fewest = np.flatnonzero(size == np.repeat(np.minimum.reduceat(size, first), per))
        pick = fewest[np.searchsorted(fewest, first)]
        out[ex, 0] = 1.0
        out[ex, 1] = np.log1p(best) / 10
        out[ex, 2] = np.clip(np.log1p(best) - np.log1p(need), -5, 5) / 5
        out[ex, 3] = best >= need
        out[ex, 4] = np.add.reduceat((total >= np.repeat(need, per)).astype(np.float32), first) / per
        hand = plays[lo:hi, 0][pick].astype(np.int64)
        known = hand > 0
        out[ex[known], 4 + hand[known]] = 1.0
        cards[ex] = selected[pick]
    return out, cards


class Prepared:
    """Examples laid out for batching: one row per token, and per example where its
    tokens and masks start."""

    def __init__(self, ex: Examples) -> None:
        a = ex.arrays
        self.ex = ex
        n = self.n = len(ex)
        counts = np.stack([a[name + "_n"] for name in _LISTS], 1).astype(np.int64)
        self.counts = counts
        self.list_at = np.concatenate([np.zeros((n, 1), np.int64), np.cumsum(counts, 1)[:, :-1]], 1)
        self.tok_len = counts.sum(1)
        self.tok_start = np.concatenate([[0], np.cumsum(self.tok_len)])
        total = int(self.tok_start[-1])
        self.feat = np.zeros((total + 1, D_TOKEN), np.float32)  # the last row is padding
        # Per token: list (1-5), item id, rank, suit, enhancement, edition, seal.
        self.cats = np.zeros((total + 1, 7), np.int16)
        splits = a["splits"].astype(np.int64)
        self.plays, self.play_bits, self.plays_at = a["plays"], a["play_bits"], ex.start["plays"]
        self.best, best_cards = best_plays(self.plays, self.play_bits, self.plays_at)
        for li, name in enumerate(_LISTS):
            rows = a[name]
            cnt = counts[:, li]
            example = np.repeat(np.arange(n), cnt)
            within = np.arange(len(rows)) - np.repeat(ex.start[name][:-1], cnt)
            at = self.tok_start[example] + self.list_at[example, li] + within
            lo = int(_AT[li])
            self.feat[at, lo:lo + rows.shape[1]] = rows
            self.cats[at, 0] = li + 1
            if li in (HAND, PACK):
                seen = rows[:, 7] == 0  # a face-down card shows nothing
                self.cats[at, 2] = np.rint(rows[:, 0] * 14)
                self.cats[at, 3] = np.where(seen, np.rint(rows[:, 1] * 3) + 1, 0)
                self.cats[at, 4] = np.rint(rows[:, 3] * 8)
                self.cats[at, 5] = np.rint(rows[:, 4] * 4)
                self.cats[at, 6] = np.rint(rows[:, _SEAL_COLUMN] * 4)
            else:
                self.cats[at, 1] = np.rint(rows[:, 0] * NUM_CENTER_KEYS)
            if li in (HAND, PACK):
                self.feat[at, CARD_EXTRA_AT:JOKER_EXTRA_AT] = a["hand_extra" if li == HAND else "pack_card_extra"]
            elif li == JOKER:
                self.feat[at, JOKER_EXTRA_AT:LIVE_AT] = a["joker_extra"]
            if li in (JOKER, CONSUMABLE, SHOP, PACK):
                self.feat[at, LIVE_AT:SHOP_CARD_AT] = a[name + "_live"]
            if li == HAND:
                self.feat[at, BEST_PLAY_AT] = (best_cards[example] >> within) & 1
                self.feat[at, HAND_SIGHT_AT:ITEM_AT] = a["hand_sight"]
                self.card_bits = _bits(a["card_mask"], example, within, n)
                self.plain_bits = _bits(rows[:, HAND_EDITION] == 0, example, within, n)
                self.best_bits = _bits(rows[:, BEST_HAND] > 0.5, example, within, n)
            elif li == CONSUMABLE:
                extra = a["cons_extra"]
                self.feat[at, lo + D_CONSUMABLE:lo + D_CONSUMABLE + 3] = extra / (1, 5, 5)
                self.feat[at, ITEM_AT:AIM_AT] = a["cons_item"]
            elif li == SHOP:
                s = splits[example]
                part = (within >= s[:, 0]).astype(np.int64) + (within >= s[:, 0] + s[:, 1])
                self.feat[at, lo + D_SHOP + part] = 1.0
                self.feat[at, SHOP_CARD_AT:BEST_PLAY_AT] = a["shop_card"]
                self.feat[at, AIM_AT:] = a["shop_aim"]
            elif li == PACK:
                extra = a["pack_extra"]
                self.cats[at, 1] = extra[:, 0]
                self.feat[at, lo + D_PLAYING_CARD:lo + D_PLAYING_CARD + 3] = extra[:, 1:] / (1, 5, 5)
                self.feat[at, ITEM_AT:AIM_AT] = a["pack_item"]
                self.feat[at, AIM_AT:] = a["pack_aim"]
        self.part_at = np.concatenate(
            [np.zeros((n, 1), np.int64), splits[:, :1], splits[:, :1] + splits[:, 1:2]], 1
        )
        emask_len = a["emask_len"].astype(np.int64)
        self.emask_len = emask_len
        self.emask_at = ex.start["emask"][:-1, None] + np.concatenate(
            [np.zeros((n, 1), np.int64), np.cumsum(emask_len, 1)[:, :-1]], 1
        )
        self.emask = np.concatenate([a["emask"], [False]])
        self.n_hand = counts[:, HAND]
        self.act_type = a["act_type"].astype(np.int64)
        self.act_entity = a["act_entity"].astype(np.int64)
        self.act_cards = a["act_cards"].astype(np.int64)
        self.forced = a["forced"].astype(np.int64)
        self.zeroed, self.zeroed_at = a["zeroed"].astype(np.int64), ex.start["zeroed"]

    # -- per batch ---------------------------------------------------------------

    def without_seals(self) -> "Prepared":
        """The same examples with the hand and pack cards' seals hidden from the network."""
        out = copy.copy(self)
        out.feat, out.cats = self.feat.copy(), self.cats.copy()
        for li in (HAND, PACK):
            cards = out.cats[:, 0] == li + 1
            out.cats[cards, 6] = 0
            out.feat[cards, int(_AT[li]) + _SEAL_COLUMN] = 0.0
        return out

    def tokens(self, idx: np.ndarray, device: torch.device | None = None) -> dict[str, torch.Tensor]:
        """The network's input for the examples ``idx``, on ``device`` (the CPU by default)."""
        lens = self.tok_len[idx]
        width = max(int(lens.max()), 1)
        pos = np.arange(width)[None, :]
        real = pos < lens[:, None]
        at = np.where(real, self.tok_start[idx][:, None] + pos, len(self.feat) - 1)
        out = {
            "glob": np.concatenate([self.ex["glob"][idx], self.ex["round"][idx],
                                    self.ex["glob_extra"][idx], self.ex["run_extra"][idx],
                                    self.best[idx], self.ex["run_sight"][idx]], 1),
            "special": self.special_cards(idx),
            "feat": self.feat[at],
            "cats": self.cats[at].astype(np.int64),
            "pad": ~real,
            "type_mask": self.ex["type_mask"][idx],
        }
        return {k: torch.from_numpy(v).to(device) for k, v in out.items()}

    def special_cards(self, idx: np.ndarray) -> np.ndarray:
        """(examples, cards, D_SPECIAL): each example's cards in the draw and discard piles that
        aren't plain, all zeros past its last."""
        start = self.ex.start["special"]
        lens = start[idx + 1] - start[idx]
        pos = np.arange(int(lens.max()))[None, :]
        real = pos < lens[:, None]
        out = np.zeros((*real.shape, self.ex["special"].shape[1]), np.int64)
        out[real] = self.ex["special"][(start[idx][:, None] + pos)[real]]
        return out

    def entity_base(self, idx: np.ndarray, types: np.ndarray) -> np.ndarray:
        """The token position of item 0 for each example's action type."""
        lists = np.maximum(_TYPE_LIST[types], 0)
        base = self.list_at[idx, lists]
        return base + np.where(lists == SHOP, self.part_at[idx, _TYPE_PART[types]], 0)

    def entity_mask(self, idx: np.ndarray, types: np.ndarray, width: int) -> np.ndarray:
        """(examples, tokens): the tokens each example's action type may point at."""
        slot = _TYPE_SLOT[types]
        points = _TYPE_LIST[types] >= 0
        lens = np.where(points, self.emask_len[idx, slot], 0)
        span = max(int(lens.max()), 1)
        pos = np.arange(span)[None, :]
        real = pos < lens[:, None]
        legal = self.emask[np.where(real, self.emask_at[idx, slot][:, None] + pos, -1)]
        token = self.entity_base(idx, types)[:, None] + pos
        rows = np.broadcast_to(np.arange(len(idx))[:, None], real.shape)
        out = np.zeros((len(idx), width), bool)
        out[rows[real], token[real]] = legal[real]
        return out

    def asked(self, idx: np.ndarray, types: np.ndarray, entities: np.ndarray) -> Asked:
        """What ``rl.legal`` reads for the move ``(types[k], entities[k])`` of each example
        ``idx[k]``."""
        a = self.ex.arrays
        n = len(idx)
        targets = np.zeros((n, 3), np.float32)
        items = np.full(n, -1, np.int64)
        for action, name, list_id, col in ((USE, "cons_extra", CONSUMABLE, 0), (PICK, "pack_extra", PACK, 1)):
            rows = np.flatnonzero((types == action) & (entities >= 0))
            if not len(rows):
                continue
            ex_rows = idx[rows]
            targets[rows] = a[name][self.ex.start[name][ex_rows] + entities[rows]][:, col:col + 3]
            token = self.tok_start[ex_rows] + self.list_at[ex_rows, list_id] + entities[rows]
            items[rows] = self.cats[token, 1]
        zeroed = [self.zeroed[self.zeroed_at[e]:self.zeroed_at[e + 1]] for e in idx]
        return Asked(types=types, entities=entities, min_sel=a["min_sel"][idx], max_sel=a["max_sel"][idx],
                     targets=targets, items=items, cards=self.card_bits[idx],
                     plain=self.plain_bits[idx], forced=self.forced[idx], zeroed=zeroed)

    def play_inputs(self, examples: np.ndarray, plays: np.ndarray, subsets: "Subsets"):
        """For each of ``examples`` and each of ``subsets``' selections: ``D_PLAY_IN``
        numbers and the hand type (``HAND_TYPES`` index + 1, 0 for none), from the kernel's
        scores of the example's legal plays. Only rows where ``plays`` is true (a play, not
        a discard or a target pick) get them; the rest stay zero."""
        feats = np.zeros((len(examples), len(subsets.bits), D_PLAY_IN), np.float32)
        types = np.zeros((len(examples), len(subsets.bits)), np.int64)
        for k in np.flatnonzero(plays):
            e = examples[k]
            lo, hi = self.plays_at[e], self.plays_at[e + 1]
            if lo == hi:
                continue
            rows = np.array([subsets.index.get(int(b), -1) for b in self.play_bits[lo:hi]])
            found = rows >= 0
            p = self.plays[lo:hi][found]
            rows = rows[found]
            hand, scoring = p[:, 0], p[:, 4]
            chips, mult, total, need = p[:, [1, 2, 3, 5]].T
            types[k, rows] = hand.astype(np.int64)
            feats[k, rows] = np.stack([
                np.log1p(chips) / 10, np.log1p(mult) / 10, np.log1p(total) / 10,
                np.clip(np.log1p(total) - np.log1p(need), -5, 5) / 5,
                (total >= need).astype(np.float32), scoring / 5, np.ones_like(total),
            ], 1)
        return feats, types


class Policy(nn.Module):
    def __init__(self, width: int = 128, layers: int = 2, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.width = width
        self.config = {"width": width, "layers": layers, "heads": heads, "dropout": dropout}
        """What ``Policy(**config)`` builds this network again from; saved with it."""
        self.run_in = nn.Sequential(nn.Linear(D_RUN, width), nn.ReLU(), nn.Linear(width, width))
        self.token_in = nn.Linear(D_TOKEN, width)
        sizes = (6, NUM_CENTER_KEYS + 1, 15, 5, 9, 5, 5)
        self.embed = nn.ModuleList(nn.Embedding(s, width, padding_idx=0) for s in sizes)
        layer = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.type_head = nn.Linear(width, NUM_ACTION_TYPES)
        self.type_embed = nn.Embedding(NUM_ACTION_TYPES, width)
        self.pointer = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, width))
        self.card_in = nn.Linear(width, width)
        self.set_context = nn.Sequential(nn.Linear(3 * width, width), nn.ReLU(), nn.Linear(width, width))
        self.size_embed = nn.Embedding(MAX_SELECT + 1, width)
        self.set_score = nn.Sequential(
            nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1)
        )
        self.value_head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
        # Added after the first saves, so registered last; each starts at zero, so a saved
        # network acts as it did until training moves them.
        self.register_buffer("text", torch.from_numpy(text_table()))
        self.text_in = nn.Linear(D_TEXT, width, bias=False)
        self.hand_embed = nn.Embedding(len(HAND_TYPES) + 1, width, padding_idx=0)
        self.play_in = nn.Linear(D_PLAY_IN, width, bias=False)
        self.special_in = nn.Sequential(nn.Linear(D_SPECIAL_IN, width), nn.ReLU(),
                                        nn.Linear(width, width, bias=False))
        for added in (self.text_in.weight, self.hand_embed.weight, self.play_in.weight,
                      self.special_in[2].weight):
            nn.init.zeros_(added)

    @property
    def device(self) -> torch.device:
        return self.type_head.weight.device

    def encode(self, t: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """The run token and the item tokens after the transformer."""
        x = self.token_in(t["feat"]) + self.text_in(self.text[t["cats"][..., 1]])
        for column, embed in enumerate(self.embed):
            x = x + embed(t["cats"][..., column])
        run = self.run_in(t["glob"]) + self.pile(t["special"])
        x = torch.cat([run[:, None, :], x], 1)
        pad = torch.cat([torch.zeros_like(t["pad"][:, :1]), t["pad"]], 1)
        x = self.norm(self.encoder(x, src_key_padding_mask=pad))
        return x[:, 0], x[:, 1:]

    def pile(self, cards: torch.Tensor) -> torch.Tensor:
        """The sum of what each special card of the draw and discard piles adds to the run
        token (``cards``: ``Prepared.special_cards``). Each is read whole, so a Steel King
        differs from a Steel card and a King."""
        real = cards.any(-1, keepdim=True)
        faces = [nn.functional.one_hot(cards[..., k], size) for k, size in enumerate(_SPECIAL_SIZES)]
        bonus = torch.log1p(cards[..., 5:6].float()) / 5
        x = torch.cat([torch.cat(faces, -1).float(), bonus, cards[..., 6:].float()], -1)
        return (self.special_in(x) * real).sum(1) / 4

    def value(self, run: torch.Tensor) -> torch.Tensor:
        """The points the rest of the game is expected to bring, divided by
        ``VALUE_SCALE``."""
        return self.value_head(run).squeeze(-1)

    def type_logits(self, run: torch.Tensor, type_mask: torch.Tensor) -> torch.Tensor:
        return self.type_head(run).masked_fill(~type_mask, -torch.inf)

    def entity_logits(self, run, tokens, types, mask) -> torch.Tensor:
        """A score for every token as the item the action points at."""
        query = self.pointer(torch.cat([run, self.type_embed(types)], -1))
        scores = torch.einsum("bld,bd->bl", tokens, query) / self.width ** 0.5
        return scores.masked_fill(~mask, -torch.inf)

    def set_logits(self, run, hand, types, item, subsets: Subsets, legal, play) -> torch.Tensor:
        """A score for every selection of the hand's cards. ``item`` is the token the
        action points at (zeros when it points at none); ``play`` is each selection's
        kernel numbers and hand type as a play (``Prepared.play_inputs``)."""
        cards = self.card_in(hand)
        member, size = subsets.tensors(cards.device)
        pooled = torch.einsum("sn,bnd->bsd", member, cards)
        context = self.set_context(torch.cat([run, self.type_embed(types), item], -1))
        feats, hands = play
        x = (pooled + context[:, None, :] + self.size_embed(size)[None, :, :]
             + self.play_in(feats) + self.hand_embed(hands))
        return self.set_score(x).squeeze(-1).masked_fill(~legal, -torch.inf)


def pick_device(name: str) -> torch.device:
    """``"cpu"``, or for ``"gpu"`` the first GPU that runs a kernel: a Ryzen's built-in
    graphics is listed as a GPU too, and a ROCm build made for another chip fails on it."""
    if name == "cpu":
        return torch.device("cpu")
    for i in range(torch.cuda.device_count() if torch.cuda.is_available() else 0):
        dev = torch.device("cuda", i)
        try:
            (torch.ones(2, device=dev) * 2).sum().item()
            return dev
        except RuntimeError:
            continue
    raise SystemExit("no usable GPU: run from .venv-gpu (docs/installation.md), or pass --device cpu")


def _pad_columns(t: torch.Tensor, width: int) -> torch.Tensor:
    return torch.cat([t, t.new_zeros(*t.shape[:-1], width - t.shape[-1])], -1)


ADDED = ("text", "text_in.", "hand_embed.", "play_in.", "special_in.")
"""State keys a network saved before them lacks; they keep their zero start (``text`` is
read from ``rl.text``)."""


def widen_inputs(state: dict) -> dict:
    """A saved network state whose run or token input is narrower than ``D_RUN`` or
    ``D_TOKEN``, with zero weights on the missing columns: the network acts exactly as
    saved until training moves them."""
    out = dict(state)
    for key, width in (("run_in.0.weight", D_RUN), ("token_in.weight", D_TOKEN)):
        w = out.get(key)
        if w is not None and w.shape[1] < width:
            out[key] = _pad_columns(w, width)
    return out


def widen_optimizer_state(saved: dict, opt: torch.optim.Optimizer) -> dict:
    """An optimizer state saved before the network gained parameters, made to fit ``opt``:
    the parameters registered since (``ADDED``, always last) join its one group with no
    moments yet, and moments of a widened input are padded with zeros."""
    params = opt.param_groups[0]["params"]
    group = saved["param_groups"][0]
    have = len(group["params"])
    group = {**group, "params": list(group["params"]) + list(range(have, len(params)))}
    state = {}
    for i, moments in saved["state"].items():
        p = params[int(i)]
        state[i] = {k: _pad_columns(v, p.shape[-1])
                    if torch.is_tensor(v) and v.dim() == p.dim() and v.shape != p.shape else v
                    for k, v in moments.items()}
    return {"state": state, "param_groups": [group]}


def save_model(path: Path, model: Policy, meta: dict) -> None:
    """Save a policy with its settings, ``meta`` and the simulator and action space it
    plays (``load_model`` refuses it under others)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state": {k: v.cpu() for k, v in model.state_dict().items()}, "config": model.config,
        "meta": meta, "jackdaw": engine_version(),
        "action_version": ACTION_VERSION,
    }, path)


def load_model(path: str | Path) -> tuple[Policy, dict]:
    """A saved policy on the CPU, ready to play, and its meta; checked against the
    simulator and action space installed here."""
    saved = torch.load(path, weights_only=False, map_location="cpu")
    here = (engine_version(), ACTION_VERSION)
    if (saved["jackdaw"], saved["action_version"]) != here:
        raise ValueError(f"{path} was trained on jackdaw {saved['jackdaw']} action version "
                         f"{saved['action_version']}; this is {here}")
    model = Policy(**saved["config"])
    # A policy trained only to copy the bot has no value head; it starts untrained. A
    # policy saved before the network's later parts (ADDED) keeps their zero start.
    missing, unexpected = model.load_state_dict(widen_inputs(saved["state"]), strict=False)
    if unexpected or any(not k.startswith(("value_head.", *ADDED)) for k in missing):
        raise ValueError(f"{path} does not fit this network: missing {missing}, "
                         f"unexpected {unexpected}")
    model.eval()
    return model, saved["meta"]


def save_optimizer(path: Path, opt: torch.optim.Optimizer) -> None:
    torch.save(opt.state_dict(), path)


def load_optimizer(path: Path, opt: torch.optim.Optimizer) -> None:
    """Load a saved optimizer state into ``opt``, on its parameters' device, widened to
    fit when it was saved before the network gained parameters."""
    device = opt.param_groups[0]["params"][0].device
    opt.load_state_dict(widen_optimizer_state(torch.load(path, map_location=device), opt))


def play_tensors(prep: Prepared, examples: np.ndarray, types: np.ndarray, subsets: Subsets,
                 device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """``Prepared.play_inputs`` for a group of examples, on ``device``: the kernel's
    numbers for the selections of the examples whose action is a play."""
    feats, hands = prep.play_inputs(examples, types == PLAY, subsets)
    return on(device, feats), on(device, hands)


def item_tokens(tokens: torch.Tensor, rows, position) -> torch.Tensor:
    """The token each of ``rows`` points at; zeros where ``position`` is negative."""
    position = torch.as_tensor(position, device=tokens.device)
    picked = tokens[torch.as_tensor(rows, device=tokens.device), position.clamp(min=0)]
    return picked * (position >= 0)[:, None]


def on(device: torch.device, a: np.ndarray) -> torch.Tensor:
    """A numpy array as a tensor on ``device``."""
    return torch.from_numpy(np.ascontiguousarray(a)).to(device)


def _choose(logits: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    """Per row, the top choice, or with a ``generator`` one drawn in proportion to its
    probability. Draws happen on the CPU, where the generator lives, so a seeded run
    draws alike on every device."""
    if generator is None:
        return logits.argmax(-1)
    probs = torch.softmax(logits, -1).cpu()
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1).to(logits.device)


def _given_or_chosen(logits: torch.Tensor, given: np.ndarray,
                     generator: torch.Generator | None) -> torch.Tensor:
    """Per row, ``given`` where it is 0 or more, else ``_choose``'s pick."""
    need = given < 0
    if need.all():
        return _choose(logits, generator)
    chosen = on(logits.device, given)
    if need.any():
        rows = on(logits.device, np.flatnonzero(need))
        chosen[rows] = _choose(logits[rows], generator)
    return chosen


def _taken(logits: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits, -1).gather(-1, chosen.to(logits.device)[:, None]).squeeze(-1)


def _entropy(logits: torch.Tensor) -> torch.Tensor:
    # Illegal choices have -inf logits; their log-probability is replaced before the
    # product so neither the value nor its gradient meets 0 x inf.
    logp = torch.log_softmax(logits, -1)
    safe = torch.where(torch.isfinite(logp), logp, torch.zeros_like(logp))
    return -(safe.exp() * safe).masked_fill(~torch.isfinite(logp), 0.0).sum(-1)


@dataclass
class Heads:
    """One pass of a batch through the three heads: each head's scores and the choice
    taken there, picked by the policy or given."""

    type: tuple[torch.Tensor, torch.Tensor]
    """The type head's scores and each row's type."""
    type_mask: torch.Tensor
    item: tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor] | None
    """For the rows whose type points at an item: those rows, their scores over the
    tokens, the token taken and the legal tokens. None when no row points."""
    sets: list[tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]]
    """Per hand size among the rows that select cards: those rows, their scores over the
    selections (``Subsets``), the selection taken and the legal selections."""
    value: torch.Tensor
    """The value head, divided by ``VALUE_SCALE`` as the network gives it."""
    types: np.ndarray
    entities: np.ndarray
    """Per row, the item taken (-1 for none)."""
    cards: dict[int, int]
    """Per row that selects cards, the selection taken as bits."""

    def logp(self, with_type: bool = True) -> torch.Tensor:
        """Per row, the log-probability of the whole move taken, or of its item and cards
        given its type."""
        logits, chosen = self.type
        logp = _taken(logits, chosen) if with_type else logits.new_zeros(len(chosen))
        for rows, logits, chosen, _ in self._after_type():
            logp = logp.index_add(0, torch.as_tensor(rows, device=logp.device), _taken(logits, chosen))
        return logp

    def logp_and_entropy(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per row, the whole move's log-probability and the entropy of each choice it
        went through, summed."""
        logits, chosen = self.type
        logp, ent = _taken(logits, chosen), _entropy(logits)
        for rows, logits, chosen, _ in self._after_type():
            rows = torch.as_tensor(rows, device=logp.device)
            logp = logp.index_add(0, rows, _taken(logits, chosen))
            ent = ent.index_add(0, rows, _entropy(logits))
        return logp, ent

    def _after_type(self) -> list[tuple]:
        return ([self.item] if self.item is not None else []) + self.sets

    def actions(self) -> list[FactoredAction]:
        return [
            FactoredAction(
                action_type=int(self.types[row]),
                card_target=bits_to_cards(self.cards[row]) if row in self.cards else None,
                entity_target=None if self.entities[row] < 0 else int(self.entities[row]),
            )
            for row in range(len(self.types))
        ]


def _heads(model: Policy, prep: Prepared, idx: np.ndarray, run, tokens, type_mask, *,
           types: np.ndarray | None = None, entities: np.ndarray | None = None,
           cards: np.ndarray | None = None, generator: torch.Generator | None = None,
           fill: bool = True) -> Heads:
    """Walk the heads for the examples ``idx`` (encoded as ``run`` and ``tokens``): the
    type, then the item it points at, then the cards. ``types``, ``entities`` (-1: none)
    and ``cards`` (bits, 0: none) give choices; with ``fill`` every choice not given is
    the policy's (the likeliest, or drawn with a ``generator``), without it a head is
    asked only about the rows that give its choice."""
    dev = run.device
    n = len(idx)
    type_logits = model.type_logits(run, type_mask)
    # Taken before the other heads: the gradients reaching ``run`` sum in the order its
    # uses are built, and PPO's update matches its saved numbers only in this order.
    value = model.value(run)
    chosen_types = (_choose(type_logits, generator) if types is None
                    else on(dev, np.asarray(types, np.int64)))
    types = chosen_types.cpu().numpy() if types is None else np.asarray(types, np.int64)
    given_entities = np.full(n, -1, np.int64) if entities is None else np.asarray(entities, np.int64)
    given_cards = np.zeros(n, np.int64) if cards is None else np.asarray(cards, np.int64)

    out_entities = np.full(n, -1, np.int64)
    position = np.full(n, -1, np.int64)
    item = None
    points = _TYPE_LIST[types] >= 0
    rows = np.flatnonzero(points if fill else points & (given_entities >= 0))
    if len(rows):
        mask = prep.entity_mask(idx[rows], types[rows], tokens.shape[1])
        if fill and not mask.any(1).all():
            raise RuntimeError("an action type is legal but none of its items is")
        mask_t = on(dev, mask)
        logits = model.entity_logits(run[rows], tokens[rows], on(dev, types[rows]), mask_t)
        base = prep.entity_base(idx[rows], types[rows])
        given = np.where(given_entities[rows] >= 0, base + given_entities[rows], -1)
        chosen = _given_or_chosen(logits, given, generator)
        position[rows] = chosen.cpu().numpy()
        out_entities[rows] = position[rows] - base
        item = (rows, logits, chosen, mask_t)

    sets, out_cards = [], {}
    asked = np.arange(n) if fill else np.flatnonzero(given_cards != 0)
    for group, subsets, legal in selections(prep, idx, asked, types, out_entities):
        if fill and not legal.any(1).all():
            raise RuntimeError("an action selects cards but no selection is legal")
        n_cards = subsets.member.shape[1]
        legal_t = on(dev, legal)
        logits = model.set_logits(
            run[group], tokens[group, :n_cards], on(dev, types[group]),
            item_tokens(tokens, group, position[group]), subsets, legal_t,
            play_tensors(prep, idx[group], types[group], subsets, dev),
        )
        bits = given_cards[group]
        given = np.array([subsets.index[int(b)] if b else -1 for b in bits], np.int64)
        has = given >= 0
        if not legal[np.flatnonzero(has), given[has]].all():
            raise ValueError("a given card selection is not among the legal ones")
        chosen = _given_or_chosen(logits, given, generator)
        for row, k in zip(group, chosen.cpu().numpy()):
            out_cards[int(row)] = int(subsets.bits[k])
        sets.append((group, logits, chosen, legal_t))
    return Heads(type=(type_logits, chosen_types), type_mask=type_mask, item=item, sets=sets,
                 value=value, types=types, entities=out_entities, cards=out_cards)


def _encoded(model: Policy, prep: Prepared, idx: np.ndarray):
    t = prep.tokens(idx, model.device)
    run, tokens = model.encode(t)
    return run, tokens, t["type_mask"]


@torch.no_grad()
def act(model: Policy, prep: Prepared, idx: np.ndarray | None = None,
        generator: torch.Generator | None = None):
    """An action for each example: the type first, then the item that type points at,
    then the cards, each the most likely legal choice or, with a ``generator``, drawn
    from the policy. Returns the actions, their log-probabilities and the value in
    points."""
    idx = np.arange(prep.n) if idx is None else idx
    h = _heads(model, prep, idx, *_encoded(model, prep, idx), generator=generator)
    return h.actions(), h.logp().cpu().numpy(), h.value.cpu().numpy() * VALUE_SCALE


@torch.no_grad()
def complete(model: Policy, prep: Prepared, idx: np.ndarray,
             moves: list[FactoredAction]) -> tuple[list[FactoredAction], np.ndarray]:
    """Per example ``idx[row]``, the move ``moves[row]`` with what it leaves out filled in
    with the policy's likeliest choice: its item when it gives only a type, its cards
    when it needs some and gives none. With the whole move's log-probability."""
    h = _heads(model, prep, idx, *_encoded(model, prep, idx),
               types=np.array([m.action_type for m in moves], np.int64),
               entities=np.array([-1 if m.entity_target is None else m.entity_target
                                  for m in moves], np.int64),
               cards=np.array([cards_to_bits(m.card_target) for m in moves], np.int64))
    return h.actions(), h.logp().cpu().numpy()


def heads(model: Policy, prep: Prepared, idx: np.ndarray) -> Heads:
    """Every head's scores for a batch, asked about the stored move: its type, its item
    and its cards."""
    return _heads(model, prep, idx, *_encoded(model, prep, idx), types=prep.act_type[idx],
                  entities=prep.act_entity[idx], cards=prep.act_cards[idx], fill=False)


def scored(model: Policy, prep: Prepared, idx: np.ndarray):
    """Per example: the log-probability of its stored move, the entropy of the choices
    that move went through, and the value (divided by ``VALUE_SCALE``)."""
    h = heads(model, prep, idx)
    return *h.logp_and_entropy(), h.value


@dataclass
class Weighed:
    """What the model weighed at one decision point."""

    value: float
    """The points the rest of the game is expected to bring."""
    types: dict[int, float]
    """Every legal action type's probability."""
    options: list[tuple[FactoredAction, float]]
    """The likeliest action of each of the likeliest types, with the probability of its
    item and cards given its type; the first is ``choose``'s pick."""


@torch.no_grad()
def weigh(model: Policy, prep: Prepared, i: int = 0, top: int = 3) -> Weighed:
    """Example ``i`` as the model weighs it, with the options of its ``top`` likeliest
    action types."""
    run, tokens, type_mask = _encoded(model, prep, np.array([i]))
    type_logp = torch.log_softmax(model.type_logits(run, type_mask), -1)[0]
    probs = type_logp.exp().cpu()
    order = torch.argsort(probs, descending=True, stable=True)
    order = order[probs[order] > 0][:top].numpy()
    k = len(order)
    h = _heads(model, prep, np.full(k, i), run.expand(k, -1), tokens.expand(k, -1, -1),
               type_mask.expand(k, -1), types=order)
    return Weighed(
        value=float(model.value(run)[0]) * VALUE_SCALE,
        types={int(ty): float(probs[ty]) for ty in torch.nonzero(probs > 0).flatten()},
        options=[(a, float(p)) for a, p in zip(h.actions(), h.logp(with_type=False).exp())],
    )


def choose(model: Policy, prep: Prepared, idx: np.ndarray | None = None) -> list[FactoredAction]:
    """The most likely legal action for each example."""
    return act(model, prep, idx)[0]
