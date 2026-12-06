"""``fork_view.augment`` against the fork's serializer, on a saved Jackdaw game.

The expected values follow the rules in the fork's ``src/lua/utils/gamestate.lua``
(DrLatBC/balatrobot): ``extract_card_modifier`` for the edition and enhancement
numbers, ``extract_card_value`` for ``rarity`` and ``ability``, ``extract_round_info``
for the round fields and the ``counters`` block. ``augment`` is meant to send what the
fork would for the same game, so a change on either side shows up here.

``fork_view_game.json`` holds one moment of a Jackdaw game (jackdaw 0.2.6, ``.venv-rl``):
``Game.new("b_red", 1, "AUGMENT1")``, ``debug_add`` a negative Hiker, select the Small
Blind, ``debug_set(chips=299)`` and play a plain pair (S_4, D_4: +5 chips each, which they
keep), cash out, next round, skip the Big Blind, force ``bl_club`` and select it;
``debug_add`` the other jokers (editions as listed in ``JOKERS``) and C_A polychrome, H_K
glass, S_9 steel, D_5 stone, H_2 holo; add and use ``c_hermit`` and ``c_pluto``. It stores
``bot_view()`` (deck list cut to three cards), ``to_dict()`` cut down to the keys
``augment`` reads (the full snapshot gives the same result), and the Jackdaw center data
``augment`` looks up for those cards, so the test needs no Jackdaw.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import types
from dataclasses import fields
from pathlib import Path
from unittest import mock

import pytest

from balatro_bot.domain.models.joker import JokerAbility
from balatro_bot.infrastructure.state_adapter import adapt_state

REPO = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((Path(__file__).parent / "fork_view_game.json").read_text())
KEPT = {f.name for f in fields(JokerAbility)}


@pytest.fixture(scope="module")
def fork_view():
    """``sim/jackdaw_adapter/fork_view.py`` loaded over the saved center data.

    Its import of ``jackdaw.engine.data`` is answered by a stand-in for the import
    alone; ``sys.modules`` is restored afterwards, so no other test sees a jackdaw."""
    data = types.ModuleType("jackdaw.engine.data")
    data.load = lambda name: FIXTURE["centers"]
    stand_ins = {"jackdaw": types.ModuleType("jackdaw"),
                 "jackdaw.engine": types.ModuleType("jackdaw.engine"),
                 "jackdaw.engine.data": data}
    spec = importlib.util.spec_from_file_location(
        "fork_view_under_test", REPO / "sim" / "jackdaw_adapter" / "fork_view.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stand_ins):
        spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def forked(fork_view):
    return fork_view.augment(copy.deepcopy(FIXTURE["view"]), FIXTURE["snapshot"])


def by_key(view: dict, area: str) -> dict:
    return {c["key"]: c for c in view[area]["cards"]}


# key: (edition added, value.ability, value.rarity, modifier numbers)
# The fork copies every scalar of ability.extra, t_mult/t_chips/mult/x_mult when not 0
# (so x_mult 1 is sent), and the named tallies (gamestate.lua:367-399).
JOKERS = {
    "j_hiker": ("negative", {"extra": 5, "x_mult": 1}, 2, {}),
    # Card:update: one x_mult per empty slot (16 slots, 15 jokers) plus one per Stencil.
    # Its center effect "Hand Size Mult" is not "Base", so the fork also sends the x_mult
    # as enhancement_x_mult (gamestate.lua:308-313).
    "j_stencil": (None, {"x_mult": 2}, 2, {"enhancement_x_mult": 2}),
    # Card:update: mult = the other jokers' sell values.
    "j_swashbuckler": ("foil", {"mult": 84, "x_mult": 1}, 1, {"edition_chips": 50}),
    # Card:update: x_mult = 1 + skips * extra, one Small Blind skipped.
    "j_throwback": ("holo", {"extra": 0.25, "x_mult": 1.25}, 2, {"edition_mult": 10}),
    "j_ancient": ("negative", {"extra": 1.5, "x_mult": 1}, 3, {}),
    "j_idol": ("polychrome", {"extra": 2, "x_mult": 1}, 2, {"edition_x_mult": 1.5}),
    # Tallies count G.playing_cards: the added Steel, Stone and Glass cards are the only
    # enhanced ones; the four 9s plus the added Steel 9 make five.
    "j_steel_joker": ("negative", {"extra": 0.2, "x_mult": 1, "steel_tally": 1}, 2, {}),
    "j_cloud_9": ("negative", {"extra": 1, "x_mult": 1, "nine_tally": 5}, 2, {}),
    "j_stone": ("negative", {"extra": 25, "x_mult": 1, "stone_tally": 1}, 2, {}),
    "j_drivers_license": ("negative", {"extra": 3, "x_mult": 1, "driver_tally": 3}, 3, {}),
    "j_loyalty_card": ("negative", {"Xmult": 4, "every": 5, "remaining": "5 remaining", "x_mult": 1,
                                    "loyalty_remaining": 5}, 2, {}),
    "j_todo_list": ("negative", {"dollars": 4, "poker_hand": "High Card", "x_mult": 1,
                                 "to_do_poker_hand": "Flush"}, 1, {}),
    "j_jolly": ("negative", {"t_mult": 8, "x_mult": 1}, 1, {}),
    "j_caino": ("negative", {"extra": 1, "x_mult": 1, "caino_xmult": 1}, 4, {}),
    "j_yorick": ("negative", {"discards": 23, "xmult": 1, "x_mult": 1, "yorick_discards": 23}, 4, {}),
}

# Modifier numbers fork_view adds (fork_view.MODIFIER_NUMBERS); the fork's other modifier
# keys come from upstream and are in the view already.
NUMBERS = ("edition_mult", "edition_chips", "edition_x_mult", "enhancement_x_mult")


def numbers(card: dict) -> dict:
    modifier = card["modifier"] if isinstance(card["modifier"], dict) else {}
    return {k: modifier[k] for k in NUMBERS if k in modifier}


def test_the_fixture_holds_the_jokers_listed():
    jokers = by_key(FIXTURE["view"], "jokers")
    assert set(jokers) == set(JOKERS)
    for key, (edition, *_rest) in JOKERS.items():
        assert (jokers[key]["modifier"] or {}).get("edition") == (edition.upper() if edition else None), key


@pytest.mark.parametrize("key", sorted(JOKERS))
def test_jokers_get_the_forks_ability_and_rarity(forked, key):
    _edition, ability, rarity, _numbers = JOKERS[key]
    value = by_key(forked, "jokers")[key]["value"]
    assert value["ability"] == ability
    assert value["rarity"] == rarity


@pytest.mark.parametrize("key", sorted(set(JOKERS) - {"j_throwback"}))
def test_jokers_get_the_forks_edition_and_enhancement_numbers(forked, key):
    assert numbers(by_key(forked, "jokers")[key]) == JOKERS[key][3]


def test_throwbacks_edition_numbers(forked):
    """Throwback's ``enhancement_x_mult`` is left out: the fork's ``effect ~= "Base"``
    test passes for its empty effect string, so it sends 1.25, and ``augment`` does not.
    Nothing reads that field on a joker."""
    assert numbers(by_key(forked, "jokers")["j_throwback"])["edition_mult"] == 10


# card id: (key, value.ability, value.perma_bonus, modifier numbers). Playing cards carry
# ability too: x_mult is 1, which the fork sends, and Glass adds its 1-in-4 break chance
# as extra. The fork sends perma_bonus when it is not 0 (gamestate.lua extract_card_value).
HAND = {
    46: ("S_8", {"x_mult": 1}, None, {}),
    42: ("S_4", {"x_mult": 1}, 5, {}),   # Hiker scored it in round 1
    16: ("D_4", {"x_mult": 1}, 5, {}),
    74: ("H_K", {"extra": 4, "x_mult": 2}, None, {"enhancement_x_mult": 2}),
    # The Club debuffs it, and Card:get_edition gives nothing for a debuffed card, so
    # its Polychrome x_mult is not sent (gamestate.lua:264-271).
    73: ("C_A", {"x_mult": 1}, None, {}),
    77: ("H_2", {"x_mult": 1}, None, {"edition_mult": 10}),
    75: ("S_9", {"x_mult": 1}, None, {}),
    76: ("D_5", {"x_mult": 1}, None, {}),
}


def by_id(view: dict, area: str) -> dict:
    return {c["id"]: c for c in view[area]["cards"]}


@pytest.mark.parametrize("card_id", sorted(HAND))
def test_hand_cards_get_the_forks_fields(forked, card_id):
    key, ability, perma_bonus, nums = HAND[card_id]
    card = by_id(forked, "hand")[card_id]
    assert card["key"] == key
    assert card["value"]["ability"] == ability
    assert card["value"].get("perma_bonus") == perma_bonus
    assert "rarity" not in card["value"]
    assert numbers(card) == nums


def test_the_debuffed_polychrome_card_is_the_one_the_boss_debuffs(forked):
    card = by_id(forked, "hand")[73]
    assert card["modifier"]["edition"] == "POLYCHROME" and card["state"]["debuff"] is True


def test_deck_cards_are_augmented_too(forked):
    assert forked["cards"]["cards"]
    for card in forked["cards"]["cards"]:
        assert card["value"]["ability"] == {"x_mult": 1}


def test_round_gets_the_forks_fields(forked):
    rnd = forked["round"]
    assert rnd["most_played_poker_hand"] == "High Card"
    assert rnd["ancient_suit"] == "C"
    assert rnd["idol_card"] == {"rank": "T", "suit": "H"}


def test_counters(forked):
    assert forked["counters"] == {
        "tarots_used": 1,           # Hermit
        "planets_used_unique": 1,   # Pluto
        "starting_deck_size": 52,
        "playing_cards": 57,        # 52 plus the five added
        "probabilities_normal": 1,
    }


def test_strip_gives_back_the_upstream_view(fork_view, forked):
    assert fork_view.strip(copy.deepcopy(forked)) == FIXTURE["view"]


def test_adapt_state_reads_the_augmented_view(forked):
    snap = adapt_state(copy.deepcopy(forked))
    jokers = {j.key: j for j in snap.jokers}
    assert set(jokers) == set(JOKERS)
    for key, (_edition, ability, rarity, nums) in JOKERS.items():
        joker = jokers[key]
        assert joker.value.rarity == rarity, key
        # JokerAbility keeps a fixed set of names: not the tallies Steel, Stone and
        # Cloud 9 use, nor Caino's or Yorick's counts.
        assert joker.value.ability.as_dict == {k: v for k, v in ability.items() if k in KEPT}, key
        for name, v in nums.items():
            assert getattr(joker.modifier, name) == v, (key, name)

    hand = {c.id: c for c in snap.hand_cards}
    assert hand[74].modifier.enhancement_x_mult == 2
    assert hand[77].modifier.edition_mult == 10
    assert hand[73].modifier.edition_x_mult == 0 and hand[73].state.debuff
    assert (hand[42].value.perma_bonus, hand[46].value.perma_bonus) == (5, 0)

    assert snap.round.most_played_poker_hand == "High Card"
    assert snap.round.ancient_suit == "C"
    assert (snap.round.idol_rank, snap.round.idol_suit) == ("T", "H")
    assert snap.joker_limit == 16



def test_adapt_state_gives_jokers_their_live_values(forked):
    """``value.current`` (``joker_effects.live_values``) from the fork's fields: what the
    scorer reads first for each joker."""
    current = {j.key: j.value.current for j in adapt_state(copy.deepcopy(forked)).jokers}
    assert current == {
        "j_hiker": {"chips": 5.0},
        "j_stencil": {"xmult": 2.0},
        "j_swashbuckler": {"mult": 84.0},
        "j_throwback": {"xmult": 1.25},
        "j_ancient": {"xmult": 1.5},
        "j_idol": {"xmult": 2.0},
        "j_steel_joker": {"xmult": pytest.approx(1.2)},     # 1 + 0.2 per Steel card
        "j_cloud_9": {"dollars": 5.0},                       # $1 per 9
        "j_stone": {"chips": 25.0},                          # 25 per Stone card
        "j_drivers_license": {"xmult": 3.0, "counter": 3.0},
        "j_loyalty_card": {"xmult": 4.0, "counter": 5.0},
        "j_todo_list": {},
        "j_jolly": {"mult": 8.0},
        "j_caino": {"xmult": 1.0},
        "j_yorick": {"xmult": 1.0, "counter": 23.0},
    }
