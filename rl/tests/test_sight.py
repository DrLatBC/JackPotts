"""The model sees the whole game: every field of a run's snapshot either changes the network's
inputs when it changes, or is listed in ``UNSEEN`` with the reason it needn't. A field a new
engine adds, or an input that stops being read, fails ``test_every_field_is_seen_or_explained``."""

from __future__ import annotations

import copy
import fnmatch

import numpy as np
import torch
from jackdaw.core import Game
from jackdaw.engine import actions as A

from rl import dataset
from rl.features import (
    BOSS_KEYS, DECKS, D_HAND_SIGHT, D_SIGHT, EDITIONS, HAND_TYPES, STAKES, SUITS, VOUCHERS, view_of,
)
from rl.model import HAND_SIGHT_AT, ITEM_AT, Policy, Prepared

HANDS, SUIT_NAMES = ("Pair", "Flush House"), ("Hearts", "Spades")

UNSEEN: dict[str, str] = {
    # cards
    **{f"areas.*.ability.{name}": "a constant of the card's kind, which is seen" for name in (
        "d_size", "h_dollars", "h_mult", "h_size", "h_x_mult", "p_dollars", "t_chips", "t_mult")},
    **{f"areas.{kind}.ability.{name}": "not what this kind of card scores with" for kind in (
        "consumables.*", "*.playing", "shop_booster.*", "shop_vouchers.*", "pack_cards.consumable")
       for name in ("extra", "mult", "x_mult")},
    **{f"areas.{area}.ability.{name}": "a new joker's starting number, a constant of its kind"
       for area in ("shop_jokers.joker", "pack_cards.joker") for name in ("extra", "extra.*", "mult", "x_mult")},
    "areas.*.ability.bonus": "a constant of the enhancement, which is seen",
    "areas.*.ability.extra_value": "in a joker's sell value",
    "areas.*.ability.forced_selection": "only a hand card's is ever set, and it is seen",
    "areas.*.ability.hands_played_at_create": "only Loyalty Card counts from it, and shows its count",
    "areas.*.ability.perma_bonus": "only a playing card's is ever set, and it is seen",
    "areas.*.ability.to_do_poker_hand": "the same as ability.extra.poker_hand",
    "areas.*.added_to_deck": "bookkeeping",
    "areas.*.sort_id": "bookkeeping",
    "areas.*.base.suit_nominal_original": "the hand's sorting order",
    "areas.*.base.times_played": "no rule reads it",
    "areas.*.costs.*": "the buying price in the shop and a held item's selling price are seen",
    "areas.*.front": "a playing card's face; set on nothing else",
    "areas.*.seal": "on playing cards only, where it is seen",
    "areas.*.facing": "the piles and items other than jokers and hand cards have no hidden side",
    "areas.*.debuff": "the boss's rule, which is seen, applied to cards outside the hand",
    "areas.*.stickers.pinned": "challenges only",
    "areas.*.stickers.perish_tally": "counts only on a Perishable joker, where it is seen",
    "areas.*.stickers.perishable": "read from its countdown, which a Perishable joker always has",
    "areas.*.playing.stickers.*": "jokers only",
    # the blind and the round
    "blind.discards_sub": "the round's discards before The Water are seen",
    "blind.hands_sub": "the round's hands before The Needle are seen",
    "blind.dollars": "a constant of the blind, less the stake's rule; both are seen",
    "blind.mouth_hand": "the hand types played this round are seen",
    "blind.prepped": "set and used within a play",
    "blind.triggered": "set and used within a play",
    "current_round.*.id": "the rank beside it",
    "current_round.jokers_purchased": "no rule reads it",
    "current_round.reroll_cost_increase": "in the reroll's cost",
    "round_bonus.*": "in the hands and discards shown until the next blind",
    "round_resets.blind_ante": "in the blinds' targets",
    "round_resets.reroll_cost": "vouchers",
    "round_resets.temp_*": "a held tag, then the hand size or the reroll's cost",
    # the run
    **{f"game.{name}": "follows from the vouchers, jokers, deck and stake" for name in (
        "bankrupt_at", "base_reroll_cost", "edition_rate", "inflation", "interest_amount", "joker_rate",
        "perishable_rounds", "planet_rate", "playing_card_rate", "probabilities_normal", "rental_rate",
        "shop_joker_max", "spectral_rate", "starting_deck_size", "tarot_rate")},
    "game.first_shop_buffoon": "set by the first shop",
    "game.hand_sort": "the hand's order is seen",
    "game.last_hand_played": "used as the round ends, after the play that sets it",
    "game.orbital_choices.*.Boss": "a Boss Blind gives no tag",
    "game.pack_size": "the pack's cards are seen",
    "pack.dealt.*": "the hand's cards are seen",
    "run.win_ante": "always 8",
    "starting_params.*": "the deck and stake",
    "sim.hand_last_poll_size": "challenges only",
    "sim.last_blind_was_boss": "which blind comes next is seen",
    "sim.last_score.*": "the last hand's score; the round's chips are seen",
    "sim.next_sort_id": "bookkeeping",
    "sim.shop_*": "in the shop's prices",
}
"""The fields no input shows, by ``field_name`` pattern, and why none needs to."""


SEEN: tuple[str, ...] = (
    *(f"areas.hand.playing.{f}" for f in ("ability.bonus", "ability.forced_selection", "ability.perma_bonus",
                                          "debuff", "facing", "seal")),
    *(f"areas.pack_cards.playing.{f}" for f in ("ability.perma_bonus", "seal")),
    *(f"areas.{pile}.playing.{f}" for pile in ("deck", "discard") for f in ("ability.perma_bonus", "seal")),
    *(f"areas.jokers.joker.{f}" for f in ("costs.sell_cost", "debuff", "facing", "stickers.perishable")),
    "areas.consumables.consumable.costs.sell_cost", "areas.pack_cards.joker.stickers.perish_tally",
    "areas.shop_jokers.joker.stickers.perishable", "areas.shop_jokers.joker.costs.cost",
    "areas.shop_vouchers.item.costs.cost", "areas.shop_booster.item.costs.cost",
)
"""Fields an ``UNSEEN`` pattern matches for other cards, which the inputs must show for these."""


def edited(game: Game, edit) -> Game:
    snap = game.to_dict()
    edit(snap)
    return Game.from_dict(snap)


def playing(seed: str = "SIGHT") -> Game:
    game = Game.new("b_blue", 1, seed)
    game.step(A.SelectBlind())
    return game


def in_shop(seed: str = "SIGHT") -> Game:
    game = playing(seed)
    game.debug_set(chips=1_000_000, money=200)
    game.step(A.PlayHand(card_indices=(0,)))
    game.step(A.CashOut())
    return game


def in_pack(key: str) -> Game:
    game = in_shop()
    at = len(game.shop_boosters)
    game.debug_add(key)
    game.step(A.OpenBooster(card_index=at))
    return game


def prepared(game: Game) -> Prepared:
    return Prepared(dataset.examples_of([view_of(game)]))


def inputs(game: Game) -> list[bytes]:
    prep = prepared(game)
    return [x.numpy().tobytes() for x in prep.tokens(np.array([0])).values()] + [
        prep.plays.tobytes(), prep.play_bits.tobytes()]


def boards() -> list[Game]:
    """Rich decision points of every kind: a round with cards in the discard pile, blind select
    with Orbital Tags on offer, the payout, a shop and each kind of pack."""
    def rich(game: Game) -> Game:
        for key in ("j_idol", "j_todo_list", "j_mail", "j_ancient", "j_castle", "j_fortune_teller", "c_fool"):
            game.debug_add(key)
        return edited(game, pillar)

    def pillar(s: dict) -> None:
        s["round_resets"]["blind_choices"]["Boss"] = "bl_pillar"
        s["areas"]["deck"][0]["seal"] = "Red"

    def orbital(s: dict) -> None:
        s["round_resets"]["blind_tags"] = {"Small": "tag_orbital", "Big": "tag_orbital"}

    round_ = playing()
    round_.step(A.Discard(card_indices=(0, 1)))
    paid = playing()
    paid.debug_set(chips=1_000_000)
    paid.step(A.PlayHand(card_indices=(0,)))
    return [rich(round_), edited(rich(Game.new("b_blue", 1, "SIGHT")), orbital), paid, rich(in_shop()),
            *(rich(in_pack(f"p_{kind}_mega_1")) for kind in ("buffoon", "arcana", "standard"))]


NAMES = {"suit": SUIT_NAMES, "rank": ("5", "King"), "seal": (None, "Red", "Blue"), "facing": ("front", "back"),
         "front": ("H_5", "S_K"), "key": ("bl_small", "bl_hook"), "Boss": ("bl_hook", "bl_wall", "Defeated"),
         "back": ("b_red", "b_blue"), "voucher": ("v_grabber", "v_wasteful"), "last_tarot_planet": ("c_mars", "c_sun"),
         "blind_on_deck": ("Small", "Boss"), "hand_sort": ("desc", "suit desc")}


def others(path: tuple, value) -> list:
    """Values the field could hold instead."""
    name = path[-1]
    if name == "center":
        return [k for k in ("j_joker", "c_mars", "m_steel", "v_grabber", "p_arcana_normal_1")
                if k[0] == str(value)[0] or (value == "c_base" and k == "m_steel")]
    if name == "edition":
        return [None, {"negative": True, "type": "negative"}, {"foil": True, "chips": 50, "type": "foil"}]
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, (int, float)):
        return [value + 1]
    if value in HAND_TYPES or name in ("most_played_poker_hand", "last_hand_played", "mouth_hand"):
        return list(HANDS)
    if path[-2:-1] == ("blind_states",):
        return ["Defeated", "Upcoming"]
    if path[-2:-1] == ("blind_tags",):
        return ["tag_foil", "tag_handy"]
    if value is None and name not in NAMES:
        return [1, True]
    return list(NAMES.get(name, ()))


def fields(x, path: tuple = ()):
    """Every field's path and value, an edition as one field."""
    if isinstance(x, dict) and path[-1:] != ("edition",):
        for k, v in x.items():
            yield from fields(v, (*path, k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from fields(v, (*path, i))
    else:
        yield path, x


def field_name(snap: dict, path: tuple) -> str:
    """The field as ``UNSEEN`` names it: list positions and open-ended keys as ``*``, cards by
    area and by what they are."""
    out = [("*" if isinstance(k, int) or path[i - 1:i] in (("hands",), ("orbital_choices",), ("by_key",))
            else str(k)) for i, k in enumerate(path)]
    if path[0] == "areas":
        card = snap["areas"][path[1]][path[2]]
        out[2] = "playing" if card.get("base") else {"j": "joker", "c": "consumable"}.get(card["center"][0], "item")
    return ".".join(out)


def survey() -> dict[str, bool]:
    """Per field, whether some change to it on some board changes the inputs; a field the engine
    refuses every change to is left out."""
    seen: dict[str, bool] = {}
    for game in boards():
        snap = game.to_dict()
        before = inputs(Game.from_dict(snap))
        tried: dict[str, int] = {}
        for path, value in fields({k: v for k, v in snap.items() if k not in ("rng", "schema")}):
            name = field_name(snap, path)
            if seen.get(name) or tried.get(name, 0) >= 5:
                continue
            tried[name] = tried.get(name, 0) + 1
            for new in others(path, value):
                if new == value and type(new) is type(value):
                    continue
                changed = copy.deepcopy(snap)
                at = changed
                for k in path[:-1]:
                    at = at[k]
                at[path[-1]] = new
                try:
                    after = inputs(Game.from_dict(changed))
                except Exception:  # not a state the engine, or the reading of it, accepts
                    continue
                seen[name] = seen.get(name, False) or after != before
    return seen


def test_every_field_is_seen_or_explained():
    seen = survey()
    assert not [n for n in SEEN if not seen.get(n)]
    unseen = {name for name, shown in seen.items() if not shown}
    unexplained = sorted(n for n in unseen if not any(fnmatch.fnmatchcase(n, p) for p in UNSEEN))
    assert not unexplained, f"the model's inputs don't show {unexplained}"
    assert len(seen) > 400 and sum(seen.values()) > 150  # the survey changed what it meant to


NEGATIVE = {"negative": True, "type": "negative"}


def test_a_pack_joker_shows_its_edition_and_stickers():
    game = in_pack("p_buffoon_mega_1")
    assert not view_of(game).pack_item.any()

    def edit(s: dict) -> None:
        joker = s["areas"]["pack_cards"][1]
        joker["edition"] = NEGATIVE
        joker["stickers"].update(eternal=True, rental=True)

    rows = view_of(edited(game, edit)).pack_item
    assert rows[1].tolist() == [0] * len(EDITIONS) + [1, 1, 0, 1] and not rows[0].any()


def test_a_negative_consumable_shows_it():
    game = playing()
    game.debug_add("c_mars")
    assert not view_of(game).cons_item.any()
    game = edited(game, lambda s: s["areas"]["consumables"][0].update(edition=NEGATIVE))
    prep = prepared(game)
    token = prep.tok_start[0] + prep.list_at[0, 2]
    assert prep.feat[token, ITEM_AT + len(EDITIONS)] == 1


def test_forced_and_already_played_cards_are_marked():
    def edit(s: dict) -> None:
        s["areas"]["hand"][2]["ability"]["forced_selection"] = True
        s["areas"]["hand"][4]["ability"]["played_this_ante"] = True

    prep = prepared(edited(playing(), edit))
    marks = prep.feat[prep.tok_start[0] + np.arange(8), HAND_SIGHT_AT:HAND_SIGHT_AT + D_HAND_SIGHT]
    assert np.argwhere(marks).tolist() == [[2, 0], [4, 1]]


def test_the_piles_special_cards_are_read_whole_and_in_no_order():
    def steel(front: str):
        def edit(s: dict) -> None:
            for c in s["areas"]["deck"]:
                if c["front"] == front:
                    c["center"], c["seal"] = "m_steel", "Red"
        return edit

    fronts = [c["front"] for c in playing().to_dict()["areas"]["deck"]]
    a, b = (edited(playing(), steel(f)) for f in fronts[:2])
    rows = view_of(a).special
    assert len(rows) == 1 and rows[0, 2:].tolist() == [5, 0, 2, 0, 0, 0]
    assert rows.tolist() != view_of(b).special.tolist()  # which card it is
    both = edited(a, steel(fronts[1]))
    flipped = edited(both, lambda s: s["areas"]["deck"].reverse())
    assert len(view_of(both).special) == 2 and inputs(both) == inputs(flipped)  # not where it lies


def test_the_pile_changes_the_run_token_once_trained():
    torch.manual_seed(0)
    model = Policy(width=32, layers=1).eval()
    a = prepared(playing())
    b = prepared(edited(playing(), lambda s: s["areas"]["deck"][0].update(seal="Red")))
    cards = [p.tokens(np.array([0]))["special"] for p in (a, b)]
    assert cards[0].shape[1] == 0 and not model.pile(cards[0]).any() and not model.pile(cards[1]).any()
    torch.nn.init.normal_(model.special_in[2].weight)
    assert not model.pile(cards[0]).any() and model.pile(cards[1]).any()


def test_the_ox_hand_and_the_run_facts():
    at = {"bosses": len(HAND_TYPES), "deck": len(HAND_TYPES) + len(BOSS_KEYS)}
    game = edited(playing(), lambda s: s["current_round"].update(most_played_poker_hand="Full House"))
    row = view_of(game).run_sight
    assert row.shape == (D_SIGHT,)
    assert np.flatnonzero(row[:len(HAND_TYPES)]).tolist() == [HAND_TYPES.index("Full House")]
    assert np.flatnonzero(row[at["deck"]:at["deck"] + len(DECKS)]).tolist() == [DECKS.index("b_blue")]
    assert row[at["deck"] + len(DECKS)] == 1  # White Stake


def test_the_voucher_shows_only_once_a_shop_has_shown_it():
    at = len(HAND_TYPES) + len(BOSS_KEYS) + len(DECKS) + STAKES

    def shown(game: Game) -> list[int]:
        return np.flatnonzero(view_of(game).run_sight[at:at + len(VOUCHERS)]).tolist()

    assert not shown(Game.new("b_blue", 1, "SIGHT")) and not shown(playing())
    shop = in_shop()
    voucher = [VOUCHERS.index(shop.to_dict()["current_round"]["voucher"])]
    assert shown(shop) == voucher
    shop.step(A.NextRound())
    assert shown(shop) == voucher
    shop.step(A.SelectBlind())
    assert shown(shop) == voucher


def test_a_joker_on_offer_shows_its_target():
    game = in_pack("p_buffoon_mega_1")
    game = edited(game, lambda s: s["areas"]["pack_cards"][0].update(center="j_ancient"))
    suit = game.to_dict()["current_round"]["ancient_card"]["suit"]
    rows = view_of(game).pack_aim
    assert np.argwhere(rows).tolist() == [[0, SUITS.index(suit)]]
