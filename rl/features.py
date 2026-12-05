"""What the model sees at one decision: Jackdaw's observation and legal-action mask.

``view_of`` reads both from a ``jackdaw.core.Game`` the same way
``jackdaw.env.BalatroEnvironment`` does (one ``env_view`` call under "vanilla"
legality), and adds what the observation leaves out for an opened pack. The
converter calls it on a replayed game and the evaluator on the environment's
game, so training and play see the same numbers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from jackdaw.engine.data import load
from jackdaw.env.action_space import (
    DEFAULT_MAX_FREE_MOVES,
    ActionMask,
    ActionType,
)
from jackdaw.env.balatro_env import _rust_view
from jackdaw.env.game_interface import GameState
from jackdaw.env.observation import NUM_CENTER_KEYS, Observation, center_key_id

LEGALITY = "vanilla"
MAX_FREE_MOVES = DEFAULT_MAX_FREE_MOVES

D_PACK_EXTRA = 4
"""Per pack card: item id, needs targets, min targets, max targets."""
D_CONS_EXTRA = 3
"""Per consumable: needs targets, min targets, max targets, as the engine judges a use
(the observation's own minimum is not the engine's)."""

BOSS_KEYS: tuple[str, ...] = tuple(sorted(k for k in load("blinds") if k not in ("bl_small", "bl_big")))
HAND_TYPES: tuple[str, ...] = tuple(sorted(load("hands")))
_BOSS_AT = {k: i for i, k in enumerate(BOSS_KEYS)}
_HAND_AT = {h: len(BOSS_KEYS) + i for i, h in enumerate(HAND_TYPES)}
D_ROUND = len(BOSS_KEYS) + len(HAND_TYPES)
"""Per decision, what the observation leaves out of a round: the boss whose effect is in
force (one column per ``BOSS_KEYS``), then each of ``HAND_TYPES`` played this round (1 or
0). All zero outside a blind."""

SUITS: tuple[str, ...] = ("Spades", "Hearts", "Clubs", "Diamonds")
RANKS: tuple[str, ...] = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace")
_BOT_SUIT = {"S": "Spades", "H": "Hearts", "C": "Clubs", "D": "Diamonds"}
_BOT_RANK = {"T": "10", "J": "Jack", "Q": "Queen", "K": "King", "A": "Ace",
             **{str(n): str(n) for n in range(2, 10)}}
ENHANCEMENTS: tuple[str, ...] = ("BONUS", "MULT", "WILD", "GLASS", "STEEL", "STONE", "GOLD", "LUCKY")
EDITIONS: tuple[str, ...] = ("FOIL", "HOLO", "POLYCHROME")
SEALS: tuple[str, ...] = ("GOLD", "RED", "BLUE", "PURPLE")
_BOSS_BY_NAME = {v["name"]: k for k, v in load("blinds").items() if k in _BOSS_AT}

D_CARD_EXTRA = 9
"""Per playing card in hand or in a pack, what jokers make of it that its rank and suit
don't say: each suit it counts as (Wild Card, Smeared Joker; none for a Stone Card),
whether it counts as a face card (Pareidolia), and whether it is The Idol's card, Mail-In
Rebate's rank, Ancient Joker's suit or Castle's suit while that joker is held."""
D_JOKER_EXTRA = len(SUITS) + 1 + len(HAND_TYPES)
"""Per joker, the round's target it acts on: a suit (The Idol, Ancient Joker, Castle), a
rank / 13 (The Idol, Mail-In Rebate), a poker hand (To Do List)."""
D_DECK = len(RANKS) * len(SUITS) + len(ENHANCEMENTS) + len(EDITIONS) + len(SEALS) + 2
"""The draw pile: each rank and suit's count, the enhanced, edition and sealed cards'
counts (all / 13), then the draw pile's size and the whole deck's size (/ 52)."""
D_UPCOMING = len(BOSS_KEYS) + 1
"""This ante's boss while it is still to come or being played (one column per
``BOSS_KEYS``), then the log of its chip target over 10."""
D_PLAY = 6
"""Per legal play: hand type (``HAND_TYPES`` index + 1), chips, mult and total as the
scoring kernel predicts them (chance effects at their expected value), the number of
scoring cards, and the chips the blind still needs."""

# Action types that point at one item, with the list they index.
ENTITY_TYPES: tuple[int, ...] = (
    ActionType.BuyCard, ActionType.SellJoker, ActionType.SellConsumable,
    ActionType.UseConsumable, ActionType.RedeemVoucher, ActionType.OpenBooster,
    ActionType.PickPackCard, ActionType.SwapJokersLeft, ActionType.SwapJokersRight,
    ActionType.SwapHandLeft, ActionType.SwapHandRight, ActionType.BuyAndUse,
)
ENTITY_SLOT: dict[int, int] = {int(t): i for i, t in enumerate(ENTITY_TYPES)}

# The observation's lists, in token order.
HAND, JOKER, CONSUMABLE, SHOP, PACK = range(5)

HAND_EDITION = 4
"""The edition column of a hand card's row."""

# (list, which part of the shop rows) each entity action indexes. The shop rows are
# cards, then vouchers, then boosters; each buy action counts from its own part.
ENTITY_LIST: dict[int, tuple[int, int]] = {
    int(ActionType.BuyCard): (SHOP, 0),
    int(ActionType.BuyAndUse): (SHOP, 0),
    int(ActionType.RedeemVoucher): (SHOP, 1),
    int(ActionType.OpenBooster): (SHOP, 2),
    int(ActionType.SellJoker): (JOKER, 0),
    int(ActionType.SwapJokersLeft): (JOKER, 0),
    int(ActionType.SwapJokersRight): (JOKER, 0),
    int(ActionType.SellConsumable): (CONSUMABLE, 0),
    int(ActionType.UseConsumable): (CONSUMABLE, 0),
    int(ActionType.PickPackCard): (PACK, 0),
    int(ActionType.SwapHandLeft): (HAND, 0),
    int(ActionType.SwapHandRight): (HAND, 0),
}


@dataclass
class View:
    """One decision point as the model sees it."""

    obs: Observation
    mask: ActionMask
    state: GameState
    splits: tuple[int, int, int]
    """How many shop rows are cards, vouchers and boosters."""
    pack_extra: np.ndarray
    """(n_pack, D_PACK_EXTRA): what the observation's blank pack rows leave out."""
    cons_extra: np.ndarray
    """(n_consumables, D_CONS_EXTRA): each consumable's targeting needs."""
    round_extra: np.ndarray
    """(D_ROUND,): the boss in force and the hand types played this round."""
    zeroed: tuple[int, ...] = ()
    """The plays (card selections as bits) the boss would score 0 while some other play
    scores (``rl.legal.zeroed_plays``). A model never makes them."""
    hand_extra: np.ndarray | None = None
    """(n_hand, D_CARD_EXTRA): what the jokers make of each hand card."""
    pack_card_extra: np.ndarray | None = None
    """(n_pack, D_CARD_EXTRA): the same for an opened pack's playing cards (0 for others)."""
    joker_extra: np.ndarray | None = None
    """(n_jokers, D_JOKER_EXTRA): each joker's target this round."""
    glob_extra: np.ndarray | None = None
    """(D_DECK + D_UPCOMING,): the draw pile, then this ante's boss."""
    plays: np.ndarray | None = None
    """(n_plays, D_PLAY): every legal play the kernel scores, when a play is legal."""
    play_bits: np.ndarray | None = None
    """(n_plays,): each of ``plays``' cards as bits."""


def view_of(game, free: bool = True) -> View:
    """The decision point a run is at. ``free`` is whether reordering moves are still
    offered (the environment stops offering them after ``MAX_FREE_MOVES`` in a row)."""
    return view_from(game, *_rust_view(game._g.env_view(LEGALITY, free)))


def view_from(game, obs: Observation, mask: ActionMask, state: GameState, splits) -> View:
    """The view for an observation and mask already read from ``game`` (the
    environment returns both with every step)."""
    from rl.legal import targets, zeroed_plays  # rl.legal reads View from here

    n_pack = obs.pack_cards.shape[0]
    extra = np.zeros((n_pack, D_PACK_EXTRA), np.float32)
    if n_pack:
        for i, card in enumerate(game.pack_cards):
            item = center_key_id(card.key)
            extra[i] = (item, *targets(game, "pack_cards", i, item))
    n_cons = obs.consumables.shape[0]
    cons = np.zeros((n_cons, D_CONS_EXTRA), np.float32)
    for i, item in enumerate(item_ids(obs.consumables[:, 0])):
        cons[i] = targets(game, "consumables", i, item)
    bot = game.bot_view()
    jokers = game.jokers
    held = {j.key for j in jokers if not j.debuff}
    play_legal = bool(mask.type_mask[ActionType.PlayHand])
    snap = snapshot(game) if play_legal or held & TARGET_JOKERS else None
    aims = round_targets(snap)
    hand = card_extras((bot.get("hand") or {}).get("cards") or [], held, aims)
    pack = card_extras((bot.get("pack") or {}).get("cards") or [], held, aims)
    if len(hand) != obs.hand_cards.shape[0] or len(pack) != n_pack:
        raise RuntimeError("the bot view's hand or pack differs from the observation's")
    plays, bits = (play_previews(bot, snap) if play_legal
                   else (np.zeros((0, D_PLAY), np.float32), np.zeros(0, np.int64)))
    return View(obs, mask, state, tuple(splits), extra, cons, round_facts(game),
                zeroed_plays(game, mask), hand_extra=hand, pack_card_extra=pack,
                joker_extra=joker_extras(jokers, aims),
                glob_extra=np.concatenate([deck_facts(bot), upcoming_boss(bot)]),
                plays=plays, play_bits=bits)


TARGET_JOKERS = frozenset({"j_idol", "j_mail", "j_ancient", "j_castle"})


def snapshot(game) -> dict:
    """``game.to_dict()`` without its second pass over the whole tree: Jackdaw writes the
    rare non-finite number as ``{"$f": ...}``."""
    return json.loads(game._g.snapshot(), object_hook=_special_float)


def _special_float(d: dict):
    return float(d["$f"]) if len(d) == 1 and "$f" in d else d


def round_targets(snap: dict | None) -> dict:
    """This round's joker targets from a game snapshot: ``idol`` (rank, suit), ``mail``
    (rank), ``ancient`` and ``castle`` (suit)."""
    cr = (snap or {}).get("current_round") or {}
    idol, mail = cr.get("idol_card") or {}, cr.get("mail_card") or {}
    return {"idol": (idol.get("rank"), idol.get("suit")), "mail": mail.get("rank"),
            "ancient": (cr.get("ancient_card") or {}).get("suit"),
            "castle": (cr.get("castle_card") or {}).get("suit")}


def counted_suits(suit: str | None, enhancement: str | None, held: set[str]) -> set[str]:
    """The suits a playing card counts as: none for a Stone Card, every suit for a Wild
    Card, and with Smeared Joker, Hearts with Diamonds and Spades with Clubs."""
    if enhancement == "STONE" or suit is None:
        return set()
    if enhancement == "WILD":
        return set(SUITS)
    if "j_smeared" in held:
        return {"Hearts", "Diamonds"} if suit in ("Hearts", "Diamonds") else {"Spades", "Clubs"}
    return {suit}


def card_extras(cards: list[dict], held: set[str], targets: dict) -> np.ndarray:
    """``D_CARD_EXTRA`` columns per card of the bot's view of an area; zeros for a card
    that isn't a playing card or lies face down."""
    out = np.zeros((len(cards), D_CARD_EXTRA), np.float32)
    idol_rank, idol_suit = targets["idol"]
    for i, c in enumerate(cards):
        value = c.get("value") or {}
        state = c.get("state") if isinstance(c.get("state"), dict) else {}
        if c.get("set") not in ("DEFAULT", "ENHANCED") or state.get("hidden"):
            continue
        mod = c.get("modifier") if isinstance(c.get("modifier"), dict) else {}
        enh = mod.get("enhancement")
        suit, rank = _BOT_SUIT.get(value.get("suit")), _BOT_RANK.get(value.get("rank"))
        suits = counted_suits(suit, enh, held)
        for k, s in enumerate(SUITS):
            out[i, k] = s in suits
        ranked = enh != "STONE" and rank is not None
        out[i, 4] = ranked and (rank in ("Jack", "Queen", "King") or "j_pareidolia" in held)
        out[i, 5] = "j_idol" in held and ranked and rank == idol_rank and idol_suit in suits
        out[i, 6] = "j_mail" in held and ranked and rank == targets["mail"]
        out[i, 7] = "j_ancient" in held and targets["ancient"] in suits
        out[i, 8] = "j_castle" in held and targets["castle"] in suits
    return out


def joker_extras(jokers, targets: dict) -> np.ndarray:
    """``D_JOKER_EXTRA`` columns per joker: the suit, rank and poker hand it targets."""
    out = np.zeros((len(jokers), D_JOKER_EXTRA), np.float32)
    rank_at = len(SUITS)
    for i, j in enumerate(jokers):
        if j.face_down:
            continue
        suit = rank = hand = None
        if j.key == "j_idol":
            rank, suit = targets["idol"]
        elif j.key == "j_mail":
            rank = targets["mail"]
        elif j.key == "j_ancient":
            suit = targets["ancient"]
        elif j.key == "j_castle":
            suit = targets["castle"]
        elif j.key == "j_todo_list":
            hand = ((j.ability or {}).get("extra") or {}).get("poker_hand")
        if suit in SUITS:
            out[i, SUITS.index(suit)] = 1.0
        if rank in RANKS:
            out[i, rank_at] = (RANKS.index(rank) + 1) / len(RANKS)
        if hand in HAND_TYPES:
            out[i, rank_at + 1 + HAND_TYPES.index(hand)] = 1.0
    return out


def deck_facts(bot: dict) -> np.ndarray:
    """``D_DECK`` columns from the bot's view of the game: the draw pile's cards by rank and
    suit and by enhancement, edition and seal, its size and the whole deck's."""
    out = np.zeros(D_DECK, np.float32)
    draw = (bot.get("cards") or {}).get("cards") or []
    at_enh = len(RANKS) * len(SUITS)
    at_ed, at_seal = at_enh + len(ENHANCEMENTS), at_enh + len(ENHANCEMENTS) + len(EDITIONS)
    for c in draw:
        value = c.get("value") or {}
        mod = c.get("modifier") if isinstance(c.get("modifier"), dict) else {}
        enh = mod.get("enhancement")
        if enh != "STONE":
            suit, rank = _BOT_SUIT.get(value.get("suit")), _BOT_RANK.get(value.get("rank"))
            if suit and rank:
                out[RANKS.index(rank) * len(SUITS) + SUITS.index(suit)] += 1
        if enh in ENHANCEMENTS:
            out[at_enh + ENHANCEMENTS.index(enh)] += 1
        if mod.get("edition") in EDITIONS:
            out[at_ed + EDITIONS.index(mod["edition"])] += 1
        if mod.get("seal") in SEALS:
            out[at_seal + SEALS.index(mod["seal"])] += 1
    out[:-2] /= 13.0
    whole = (bot.get("cards") or {}).get("limit") or len(draw)
    out[-2], out[-1] = len(draw) / 52.0, whole / 52.0
    return out


def upcoming_boss(bot: dict) -> np.ndarray:
    """``D_UPCOMING`` columns: this ante's boss until it is beaten, and its target."""
    out = np.zeros(D_UPCOMING, np.float32)
    boss = (bot.get("blinds") or {}).get("boss") or {}
    key = _BOSS_BY_NAME.get(boss.get("name"))
    if key is None or boss.get("status") in ("DEFEATED", "SKIPPED"):
        return out
    out[_BOSS_AT[key]] = 1.0
    out[-1] = float(np.log10(max(float(boss.get("score") or 1), 1.0))) / 10.0
    return out


def play_previews(bot: dict, snap: dict) -> tuple[np.ndarray, np.ndarray]:
    """Every legal play as the scoring kernel sees it (the bot's own round rules: The
    Psychic's five cards, The Eye, The Mouth, Cerulean Bell's forced card), as
    ``(plays (n, D_PLAY), bits (n,))``."""
    from rl.scoring import enumerate_plays
    found = enumerate_plays(bot, snap)
    plays = np.zeros((len(found), D_PLAY), np.float32)
    bits = np.zeros(len(found), np.int64)
    for i, (hand, cards, chips, mult, total, scoring, need) in enumerate(found):
        plays[i] = (HAND_TYPES.index(hand) + 1 if hand in HAND_TYPES else 0, chips, mult, total,
                    scoring, need)
        bits[i] = sum(1 << c for c in cards)
    return plays, bits


def round_facts(game) -> np.ndarray:
    """The ``D_ROUND`` columns for the blind being played. Hands' this-round counts
    stay set through the shop, so they are read only while a blind is in play."""
    out = np.zeros(D_ROUND, np.float32)
    blind = game._view("blind")
    if not blind or not blind.get("key"):
        return out
    if blind.get("boss") and not blind.get("disabled") and blind["key"] in _BOSS_AT:
        out[_BOSS_AT[blind["key"]]] = 1.0
    for hand, level in game._view("hands").items():
        if level.get("played_this_round", 0) > 0 and hand in _HAND_AT:
            out[_HAND_AT[hand]] = 1.0
    return out


def item_ids(column: np.ndarray) -> np.ndarray:
    """Item ids from an observation's item-id column (0 is unknown)."""
    return np.rint(column * NUM_CENTER_KEYS).astype(np.int64)
