"""What the model sees at one decision: Jackdaw's observation and legal-action mask.

``view_of`` reads both from a ``jackdaw.core.Game`` the same way
``jackdaw.env.BalatroEnvironment`` does (one ``env_view`` call under "vanilla"
legality), and adds what the observation leaves out for an opened pack. The
converter calls it on a replayed game and the evaluator on the environment's
game, so training and play see the same numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache

import numpy as np

from jackdaw.engine.data import load
from jackdaw.env.action_space import (
    DEFAULT_MAX_FREE_MOVES,
    ActionMask,
    ActionType,
)
from jackdaw.env.game_interface import GameState
from jackdaw.env.observation import NUM_CENTER_KEYS, Observation, center_key_id

from rl.jackdaw_access import env_view, pack_picks, played_this_round

LEGALITY = "vanilla"
MAX_FREE_MOVES = DEFAULT_MAX_FREE_MOVES

PILE_COLUMNS = (slice(159, 211), slice(230, 232))
"""The observation's global columns counted from the piles: the discard pile's cards, and the
chances of drawing into a flush and a straight."""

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

TAGS: tuple[str, ...] = tuple(sorted(load("tags")))
_TAG_AT = {k: i for i, k in enumerate(TAGS)}
_TAG_BY_NAME = {v["name"]: k for k, v in load("tags").items()}
COPIED: tuple[str, ...] = tuple(sorted(k for k, v in load("centers").items()
                                       if v.get("set") in ("Tarot", "Planet")))
D_RUN_EXTRA = 3 * len(TAGS) + 1 + len(COPIED) + 2 * len(HAND_TYPES)
"""Per decision: the tag skipping the Small Blind gives, then the Big Blind's (one column per
``TAGS``, while that blind is still to be played or skipped), how many of each tag is held,
the picks left in an opened pack / 2, the card The Fool would copy (one column per
``COPIED``, while a Fool is held or on offer), and at blind select the poker hand the Small
and then the Big Blind's Orbital Tag would level up (one column per ``HAND_TYPES``)."""
LIVE_VALUES: tuple[str, ...] = ("chips", "mult", "xmult", "dollars", "counter")
D_LIVE = len(LIVE_VALUES)
"""Per joker or Temperance, held, in the shop or in a pack: the numbers its description shows
now (``rl.scoring.Reading.shown``), scaled by ``live_values``."""
D_SHOP_CARD = len(RANKS) + len(SUITS) + len(SEALS)
"""Per shop item that is a playing card: its rank, suit and seal (zeros for a Stone Card's
rank and suit). Its enhancement is its item id, its edition is in the shop row."""

DECKS: tuple[str, ...] = tuple(sorted(k for k, v in load("centers").items() if v.get("set") == "Back"))
STAKES = 8
VOUCHERS: tuple[str, ...] = tuple(sorted(k for k, v in load("centers").items() if v.get("set") == "Voucher"))
D_SIGHT = len(HAND_TYPES) + len(BOSS_KEYS) + len(DECKS) + STAKES + len(VOUCHERS) + 12
"""Per decision: the poker hand most played when the last boss was beaten (The Ox's; one column
per ``HAND_TYPES``), how often each boss has appeared / 3, the deck, the stake, the unbought
voucher a shop has shown for this ante (one column per ``VOUCHERS``), then the logs of the hands
played and discards left unused this run (what the Handy and Garbage Tags pay), the hand size Ectoplasm
takes next / 5, the Small and the Big Blind's targets until they are beaten or skipped, whether
the run is won, the boss was rerolled this ante and Gros Michel is extinct, the tag packs
waiting to open / 2, a round's hands and discards before a boss's effect (/ 10), and the log of
what cashing out pays."""
D_HAND_SIGHT = 2
"""Per hand card: whether Cerulean Bell forces it, and whether it was played this ante (The
Pillar debuffs those)."""
D_ITEM = len(EDITIONS) + 4
"""Per held consumable or pack item that isn't a playing card: its edition (``EDITIONS``, then
Negative) and whether it is Eternal, Perishable or Rental."""
D_SPECIAL = 8
"""Per card in the draw or discard pile that isn't plain, or that The Pillar will debuff: rank
(2 to 14) and suit (``SUITS`` index + 1), 0 for a Stone Card, enhancement, edition and seal
(index + 1 in their lists, edition 4 Negative), bonus chips, whether it was played this ante
(while The Pillar is this ante's boss) and whether it is in the discard pile."""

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
    run_extra: np.ndarray | None = None
    """(D_RUN_EXTRA,): tags, picks left in a pack, The Fool's card and Orbital Tags' hands."""
    joker_live: np.ndarray | None = None
    """(n_jokers, D_LIVE): each held joker's numbers now."""
    cons_live: np.ndarray | None = None
    """(n_consumables, D_LIVE): the same for Temperance (0 for other consumables)."""
    shop_live: np.ndarray | None = None
    """(n_shop, D_LIVE): the same for the shop's jokers and Temperance (0 for other items)."""
    pack_live: np.ndarray | None = None
    """(n_pack, D_LIVE): the same for an opened pack's jokers and Temperance."""
    shop_card: np.ndarray | None = None
    """(n_shop, D_SHOP_CARD): the shop's playing cards (0 for other items)."""
    run_sight: np.ndarray | None = None
    """(D_SIGHT,): facts of the run a player knows that the observation leaves out."""
    hand_sight: np.ndarray | None = None
    """(n_hand, D_HAND_SIGHT): forced and already played cards."""
    cons_item: np.ndarray | None = None
    """(n_consumables, D_ITEM): each consumable's edition."""
    pack_item: np.ndarray | None = None
    """(n_pack, D_ITEM): the editions and stickers of an opened pack's jokers and consumables."""
    shop_aim: np.ndarray | None = None
    """(n_shop, D_JOKER_EXTRA): the round's target of each joker on sale."""
    pack_aim: np.ndarray | None = None
    """(n_pack, D_JOKER_EXTRA): the same for an opened pack's jokers."""
    special: np.ndarray | None = None
    """(n_special, D_SPECIAL): the draw and discard piles' cards that aren't plain."""


def view_of(game, free: bool = True) -> View:
    """The decision point a run is at. ``free`` is whether reordering moves are still
    offered (the environment stops offering them after ``MAX_FREE_MOVES`` in a row)."""
    return view_from(game, *env_view(game, LEGALITY, free))


def view_from(game, obs: Observation, mask: ActionMask, state: GameState, splits,
              reading=None) -> View:
    """The view for an observation and mask already read from ``game`` (the
    environment returns both with every step). ``reading`` (``rl.scoring.Reading``) holds
    the game's reads at this decision point, for the play order to reuse."""
    from rl.legal import targets, zeroed_plays  # rl.legal reads View from here
    from rl.scoring import Reading

    reading = reading or Reading(game)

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
    bot, piles = reading.bot, reading.piles.bot
    if reading.piles is not reading:
        known = env_view(reading.piles.game, LEGALITY, True)[0].global_context
        context = obs.global_context.copy()
        for at in PILE_COLUMNS:
            context[at] = known[at]
        obs = replace(obs, global_context=context)
    jokers = reading.jokers
    held = {j.key for j in jokers if not j.debuff}
    play_legal = bool(mask.type_mask[ActionType.PlayHand])
    sight = bot["sight"]
    aims = round_targets(sight["targets"])
    hand = card_extras((bot.get("hand") or {}).get("cards") or [], held, aims)
    pack = card_extras((bot.get("pack") or {}).get("cards") or [], held, aims)
    if len(hand) != obs.hand_cards.shape[0] or len(pack) != n_pack:
        raise RuntimeError("the bot view's hand or pack differs from the observation's")
    plays, bits = (play_previews(reading) if play_legal
                   else (np.zeros((0, D_PLAY), np.float32), np.zeros(0, np.int64)))
    hand_sight = np.array(sight["hand"], np.float32).reshape(-1, D_HAND_SIGHT)
    hand_sight[list(reading.face_down)] = 0.0
    return View(obs, mask, state, tuple(splits), extra, cons, round_facts(game),
                zeroed_plays(game, mask), hand_extra=hand, pack_card_extra=pack,
                joker_extra=joker_extras(jokers, aims),
                glob_extra=np.concatenate([deck_facts(bot, piles), upcoming_boss(bot)]),
                plays=plays, play_bits=bits, run_extra=run_extras(game, bot),
                joker_live=live_values(reading, "jokers", obs.jokers.shape[0]),
                cons_live=live_values(reading, "consumables", n_cons),
                shop_live=live_values(reading, "shop", obs.shop_cards.shape[0]),
                pack_live=live_values(reading, "pack", n_pack),
                shop_card=shop_cards(bot, obs.shop_cards.shape[0]),
                run_sight=run_sight(bot),
                hand_sight=hand_sight,
                cons_item=item_extras(_area(bot, "consumables"), n_cons),
                pack_item=item_extras(_area(bot, "pack"), n_pack),
                shop_aim=aims_on_offer(reading, "shop", aims, obs.shop_cards.shape[0]),
                pack_aim=aims_on_offer(reading, "pack", aims, n_pack),
                special=np.array(piles["sight"]["special"], np.int16).reshape(-1, D_SPECIAL))


def _area(bot: dict, name: str) -> list[dict]:
    return (bot.get(name) or {}).get("cards") or []


def _log(x: float) -> float:
    return float(np.log1p(max(float(x), 0.0))) / 10.0


def run_sight(bot: dict) -> np.ndarray:
    """The ``D_SIGHT`` columns."""
    sight = bot["sight"]
    parts = [np.zeros(len(HAND_TYPES)), np.zeros(len(BOSS_KEYS)), np.zeros(len(DECKS)), np.zeros(STAKES),
             np.zeros(len(VOUCHERS))]
    hand, bosses, deck, stake, voucher = parts
    hand[HAND_TYPES.index(sight["most_played"])] = 1.0
    for key, n in dict(sight["bosses_used"]).items():
        if key in _BOSS_AT:
            bosses[_BOSS_AT[key]] = n / 3.0
    if sight["back"] in DECKS:
        deck[DECKS.index(sight["back"])] = 1.0
    if 1 <= sight["stake"] <= STAKES:
        stake[int(sight["stake"]) - 1] = 1.0
    if sight["voucher"] is not None:
        voucher[VOUCHERS.index(sight["voucher"])] = 1.0
    blinds = bot.get("blinds") or {}
    targets = [float(np.log10(max(float(b.get("score") or 1), 1.0))) / 10.0
               if b.get("status") in ("SELECT", "UPCOMING", "CURRENT") else 0.0
               for b in (blinds.get("small") or {}, blinds.get("big") or {})]
    facts = [_log(sight["hands_played"]), _log(sight["unused_discards"]), sight["ecto_minus"] / 5.0, *targets,
             bool(bot.get("won")), sight["boss_rerolled"], sight["gros_michel_extinct"],
             sight["queued_packs"] / 2.0, sight["hands"] / 10.0, sight["discards"] / 10.0, _log(sight["cashout"])]
    return np.concatenate([*parts, np.array(facts, np.float64)]).astype(np.float32)


def item_extras(cards: list[dict], n: int) -> np.ndarray:
    """``D_ITEM`` columns for ``n`` rows, whose first are the bot view's ``cards``; zeros for
    playing cards, whose rows show their edition."""
    out = np.zeros((n, D_ITEM), np.float32)
    for i, c in enumerate(cards):
        mod = c.get("modifier")
        if not isinstance(mod, dict) or c.get("set") in ("DEFAULT", "ENHANCED"):
            continue
        if mod.get("edition"):
            out[i, (*EDITIONS, "NEGATIVE").index(mod["edition"])] = 1.0
        for k, sticker in enumerate(("eternal", "perishable", "rental")):
            out[i, len(EDITIONS) + 1 + k] = bool(mod.get(sticker))
    return out


def aims_on_offer(reading, area: str, targets: dict, n: int) -> np.ndarray:
    """``joker_extras`` for ``n`` rows, whose first are the cards of the bot view's ``area``."""
    out = np.zeros((n, D_JOKER_EXTRA), np.float32)
    if any(c.get("key") in AIMING_JOKERS for c in _area(reading.bot, area)):
        rows = joker_extras(getattr(reading, area), targets)
        out[:len(rows)] = rows
    return out


def run_extras(game, bot: dict) -> np.ndarray:
    """The ``D_RUN_EXTRA`` columns."""
    out = np.zeros(D_RUN_EXTRA, np.float32)
    n = len(TAGS)
    orbital = []
    for k, name in enumerate(("small", "big")):
        blind = (bot.get("blinds") or {}).get(name) or {}
        tag = _TAG_BY_NAME.get(blind.get("tag_name"))
        if tag is not None and blind.get("status") in ("SELECT", "UPCOMING"):
            out[k * n + _TAG_AT[tag]] = 1.0
            if tag == "tag_orbital" and bot.get("state") == "BLIND_SELECT":
                orbital.append((k, name.capitalize()))
    if orbital:
        hands = bot["sight"]["orbital"]
        for k, slot in orbital:
            at = 3 * n + 1 + len(COPIED) + k * len(HAND_TYPES)
            out[at + HAND_TYPES.index(hands[slot])] = 1.0
    for tag in game.tags:
        out[2 * n + _TAG_AT[tag]] += 1.0
    if _area(bot, "pack"):
        out[3 * n] = pack_picks(game) / 2.0
    if any(c.get("key") == "c_fool" for name in ("consumables", "shop", "pack") for c in _area(bot, name)):
        copied = bot["sight"]["last_tarot_planet"]
        if copied in COPIED:
            out[3 * n + 1 + COPIED.index(copied)] = 1.0
    return out


def live_values(reading, area: str, n: int) -> np.ndarray:
    """``D_LIVE`` columns for the ``n`` rows of an observation's list, whose first rows are the
    bot view's ``area``: what each face-up joker and Temperance shows, the logs of its amounts and its
    counter / 10; zeros for anything else."""
    out = np.zeros((n, D_LIVE), np.float32)
    for i, now in enumerate(reading.shown(area)):
        for name, value in now.items():
            v = max(float(value), 0.0)
            out[i, LIVE_VALUES.index(name)] = (
                v / 10.0 if name == "counter" else np.log1p(v) / (3.0 if name == "xmult" else 10.0))
    return out


def shop_cards(bot: dict, n: int) -> np.ndarray:
    """``D_SHOP_CARD`` columns for the shop's ``n`` rows, whose first rows are its cards."""
    out = np.zeros((n, D_SHOP_CARD), np.float32)
    for i, c in enumerate(_area(bot, "shop")):
        if c.get("set") not in ("DEFAULT", "ENHANCED"):
            continue
        value = c.get("value") or {}
        mod = c.get("modifier") if isinstance(c.get("modifier"), dict) else {}
        rank, suit = _BOT_RANK.get(value.get("rank")), _BOT_SUIT.get(value.get("suit"))
        if rank is not None and suit is not None and mod.get("enhancement") != "STONE":
            out[i, RANKS.index(rank)] = 1.0
            out[i, len(RANKS) + SUITS.index(suit)] = 1.0
        if mod.get("seal") in SEALS:
            out[i, len(RANKS) + len(SUITS) + SEALS.index(mod["seal"])] = 1.0
    return out


@cache
def _play_types() -> np.ndarray:
    """Each kernel hand id's ``HAND_TYPES`` column value: its index plus 1, 0 if absent."""
    from rl.scoring import HAND_NAMES
    return np.array([HAND_TYPES.index(n) + 1 if n in HAND_TYPES else 0 for n in HAND_NAMES],
                    np.float32)


AIMING_JOKERS = frozenset({"j_idol", "j_mail", "j_ancient", "j_castle", "j_todo_list"})
"""The jokers whose effect names a card, rank, suit or poker hand that changes by round."""


def round_targets(cards: dict) -> dict:
    """This round's joker targets from the bot view's ``sight.targets``: ``idol`` (rank, suit),
    ``mail`` (rank), ``ancient`` and ``castle`` (suit)."""
    return {"idol": (cards["idol_card"]["rank"], cards["idol_card"]["suit"]),
            "mail": cards["mail_card"]["rank"], "ancient": cards["ancient_card"]["suit"],
            "castle": cards["castle_card"]["suit"]}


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


def deck_facts(bot: dict, piles: dict) -> np.ndarray:
    """``D_DECK`` columns from the compact view (``jackdaw_access.compact_view``): the draw
    pile's cards by rank and suit and by enhancement, edition and seal, in the tally's order
    (``RANKS`` x ``SUITS``, ``ENHANCEMENTS``, ``EDITIONS``, ``SEALS``), its size and the whole
    deck's. The cards are counted in ``piles``, where the pile also holds the cards a player
    can't know (``rl.hidden``)."""
    deck = bot["cards"]
    out = np.zeros(D_DECK, np.float32)
    out[:-2] = piles["cards"]["tally"]
    out[:-2] /= 13.0
    out[-2], out[-1] = deck["count"] / 52.0, (deck["limit"] or deck["count"]) / 52.0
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


def play_previews(reading) -> tuple[np.ndarray, np.ndarray]:
    """Every legal play as the scoring kernel sees it (the game's round rules: The
    Psychic's five cards, The Eye, The Mouth once a hand is played, Cerulean Bell's
    forced card), as ``(plays (n, D_PLAY), bits (n,))``. With face-down cards a play's
    numbers are its means over the hands it could be, and its hand type the most common.
    ``reading`` is the decision point's ``rl.scoring.Reading``."""
    from rl.scoring import enumerate_plays
    hands, need = enumerate_plays(reading)
    tables = [_play_table(rows, need) for rows in hands]
    if len(tables) == 1:
        return tables[0]
    every = np.concatenate([plays for plays, _ in tables]).astype(np.float64)
    bits, at = np.unique(np.concatenate([b for _, b in tables]), return_inverse=True)
    total, types = np.zeros((len(bits), D_PLAY)), np.zeros((len(bits), len(HAND_TYPES) + 1))
    np.add.at(total, at, every)
    np.add.at(types, (at, every[:, 0].astype(np.int64)), 1.0)
    plays = (total / types.sum(1, keepdims=True)).astype(np.float32)
    plays[:, 0] = types.argmax(1)
    best = np.argsort(-plays[:, 3], kind="stable")
    return plays[best], bits[best]


def _play_table(rows: list[tuple], need: int) -> tuple[np.ndarray, np.ndarray]:
    """The kernel's ``rows`` for one hand as ``play_previews`` returns them."""
    plays = np.zeros((len(rows), D_PLAY), np.float32)
    bits = np.zeros(len(rows), np.int64)
    if rows:
        hand, played, scoring, chips, mult, total = zip(*rows)
        plays[:, 0] = _play_types()[list(hand)]
        plays[:, 1] = np.trunc(np.array(chips, np.float64))
        plays[:, 2] = mult
        plays[:, 3] = np.trunc(np.array(total, np.float64))
        plays[:, 4] = [len(s) for s in scoring]
        plays[:, 5] = need
        bits[:] = played
    return plays, bits


def round_facts(game) -> np.ndarray:
    """The ``D_ROUND`` columns for the blind being played. Hands' this-round counts
    stay set through the shop, so they are read only while a blind is in play."""
    out = np.zeros(D_ROUND, np.float32)
    blind = game.blind
    if blind is None or not blind.key:
        return out
    if blind.boss and not blind.disabled and blind.key in _BOSS_AT:
        out[_BOSS_AT[blind.key]] = 1.0
    for hand, played in played_this_round(game).items():
        if played > 0 and hand in _HAND_AT:
            out[_HAND_AT[hand]] = 1.0
    return out


def item_ids(column: np.ndarray) -> np.ndarray:
    """Item ids from an observation's item-id column (0 is unknown)."""
    return np.rint(column * NUM_CENTER_KEYS).astype(np.int64)
