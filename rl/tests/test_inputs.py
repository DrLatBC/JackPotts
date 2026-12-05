"""What the model sees of scoring, jokers, the deck and the coming boss
(``rl.features``: card and joker extras, the draw pile, the upcoming boss, every legal
play scored by the kernel), on real game states."""

from __future__ import annotations

import numpy as np
import pytest
from jackdaw.core import Game
from jackdaw.engine import actions as A
from jackdaw.env.action_space import ActionType

from rl import dataset
from rl.features import (
    BOSS_KEYS, D_CARD_EXTRA, ENHANCEMENTS, EDITIONS, HAND_TYPES, RANKS, SEALS, SUITS, view_of,
)
from rl.legal import Subsets, card_sets
from rl.model import Prepared

AT_ENH = len(RANKS) * len(SUITS)
AT_ED = AT_ENH + len(ENHANCEMENTS)
AT_SEAL = AT_ED + len(EDITIONS)


def playing(seed: str = "INPUTS") -> Game:
    game = Game.new("b_blue", 1, seed)
    game.step(A.SelectBlind())
    return game


def hand_of(game: Game, fronts: list[tuple[str, str | None]]) -> list[int]:
    """Put new cards (front, enhancement) in hand, in order; returns their sort ids."""
    ids = [game.debug_add(front, enhancement=enh) for front, enh in fronts]
    game.debug_set_hand(ids)
    return ids


def extras(game: Game) -> np.ndarray:
    return view_of(game).hand_extra


def test_suits_follow_wild_stone_and_smeared():
    game = playing()
    hand_of(game, [("H_5", None), ("S_5", "m_wild"), ("C_5", "m_stone"), ("D_K", None)])
    x = extras(game)
    assert x[0, :4].tolist() == [0, 1, 0, 0]
    assert x[1, :4].tolist() == [1, 1, 1, 1]
    assert x[2, :4].tolist() == [0, 0, 0, 0]
    assert x[3, 4] == 1 and x[0, 4] == 0  # face card
    game.debug_add("j_smeared")
    x = extras(game)
    assert x[0, :4].tolist() == [0, 1, 0, 1]  # Hearts counts as Diamonds too
    assert x[2, :4].tolist() == [0, 0, 0, 0]


def test_pareidolia_makes_every_ranked_card_a_face_card():
    game = playing()
    hand_of(game, [("H_5", None), ("C_5", "m_stone")])
    game.debug_add("j_pareidolia")
    x = extras(game)
    assert x[0, 4] == 1 and x[1, 4] == 0


def test_targets_mark_the_cards_their_joker_wants():
    game = playing()
    cr = game.to_dict()["current_round"]
    idol = (cr["idol_card"]["rank"], cr["idol_card"]["suit"])
    letter = {"Spades": "S", "Hearts": "H", "Clubs": "C", "Diamonds": "D"}
    rank = {"10": "T", "Jack": "J", "Queen": "Q", "King": "K", "Ace": "A"}
    front = f"{letter[idol[1]]}_{rank.get(idol[0], idol[0])}"
    hand_of(game, [(front, None), ("S_2" if front != "S_2" else "H_3", None)])
    assert not extras(game)[:, 5].any()  # no Idol held, no target
    game.debug_add("j_idol")
    v = view_of(game)
    assert v.hand_extra[:, 5].tolist() == [1, 0]
    assert v.joker_extra[0, SUITS.index(idol[1])] == 1
    assert v.joker_extra[0, len(SUITS)] == (RANKS.index(idol[0]) + 1) / len(RANKS)


def test_to_do_list_names_its_poker_hand():
    game = playing()
    game.debug_add("j_todo_list")
    hand = game.jokers[0].ability["extra"]["poker_hand"]
    row = view_of(game).joker_extra[0]
    assert row[len(SUITS) + 1 + HAND_TYPES.index(hand)] == 1 and row[len(SUITS) + 1:].sum() == 1


def test_the_draw_pile_counts_its_ranks_suits_and_upgrades():
    game = playing()
    deck_before = view_of(game).glob_extra
    hand = [c.sort_id for c in game.hand]
    game.debug_add("H_A", seal="Red", edition="foil", enhancement="m_glass")
    game.debug_set_hand(hand)  # the new card goes to the draw pile
    after = view_of(game).glob_extra
    added = (after - deck_before) * 13
    assert round(added[RANKS.index("Ace") * len(SUITS) + SUITS.index("Hearts")]) == 1
    assert round(added[AT_ENH + ENHANCEMENTS.index("GLASS")]) == 1
    assert round(added[AT_ED + EDITIONS.index("FOIL")]) == 1
    assert round(added[AT_SEAL + SEALS.index("RED")]) == 1
    assert round(after[:AT_ENH].sum() * 13) == len(game.deck)


def test_the_coming_boss_shows_until_it_is_beaten():
    snap = Game.new("b_blue", 1, "INPUTS").to_dict()
    boss = snap["round_resets"]["blind_choices"]["Boss"]
    game = Game.from_dict(snap)
    v = view_of(game)
    assert np.flatnonzero(v.glob_extra[-len(BOSS_KEYS) - 1:-1]).tolist() == [BOSS_KEYS.index(boss)]
    assert v.glob_extra[-1] > 0


def test_every_legal_play_is_scored_with_the_hand_type_the_game_reads():
    game = playing()
    v = view_of(game)
    assert len(v.plays) == len(card_sets(v, int(ActionType.PlayHand), None))
    for row, bits in zip(v.plays, v.play_bits):
        cards = [i for i in range(16) if bits >> i & 1]
        assert HAND_TYPES[int(row[0]) - 1] == game.scoring_cards(cards)[0]
        assert row[3] > 0 and row[5] == game.blind.chips - game.chips


def test_the_card_head_gets_each_selections_score():
    game = playing()
    v = view_of(game)
    prep = Prepared(dataset.examples_of([v]))
    subsets = Subsets.of(len(game.hand))
    feats, hands = prep.play_inputs(np.array([0]), np.array([True]), subsets)
    best = int(np.argmax(v.plays[:, 3]))
    row = subsets.index[int(v.play_bits[best])]
    assert hands[0, row] == v.plays[best, 0]
    assert np.isclose(feats[0, row, 2], np.log1p(v.plays[best, 3]) / 10)
    assert (feats[0, :, 6] == 1).sum() == len(v.plays)  # every legal play is scored
    none, _ = prep.play_inputs(np.array([0]), np.array([False]), subsets)
    assert not none.any()  # a discard reads no scores


def test_a_shop_decision_has_no_plays_and_no_card_extras():
    game = playing()
    game.debug_set(chips=1_000_000)
    game.step(A.PlayHand(card_indices=(0,)))
    game.step(A.CashOut())
    v = view_of(game)
    assert len(v.plays) == 0 and v.hand_extra.shape == (0, D_CARD_EXTRA)


def test_money_jokers_add_nothing_in_debt():
    for joker in ("j_bootstraps", "j_bull"):
        for money in (20, -15):
            game = playing("DEBT")
            hand_of(game, [("H_5", None), ("S_5", None), ("C_9", None), ("D_2", None), ("H_K", None)])
            game.debug_add(joker)
            game.debug_set(money=money)
            v = view_of(game)
            pair = next(row for row, bits in zip(v.plays, v.play_bits) if int(bits) == 0b11)
            assert pair[3] == game.preview_play([0, 1], rolls="low").total, (joker, money)


def _pair_score(fronts: list[tuple[str, dict]], jokers: tuple[str, ...] = ()) -> tuple[float, float]:
    """The kernel's and the game's score for playing the first two cards as a Pair."""
    game = playing("HELD")
    ids = [game.debug_add(front, **mods) for front, mods in fronts]
    game.debug_set_hand(ids)
    for joker in jokers:
        game.debug_add(joker)
    v = view_of(game)
    pair = next(row for row, bits in zip(v.plays, v.play_bits) if int(bits) == 0b11)
    return pair[3], game.preview_play([0, 1], rolls="low").total


RED = {"seal": "Red"}
RED_STEEL = {"seal": "Red", "enhancement": "m_steel"}


@pytest.mark.parametrize("fronts, jokers", [
    ([("H_5", RED), ("S_5", {}), ("C_9", {})], ()),
    ([("H_5", {}), ("S_5", {}), ("C_9", {"enhancement": "m_steel"})], ()),
    ([("H_5", {}), ("S_5", {}), ("C_9", RED_STEEL)], ()),
    ([("H_5", {}), ("S_5", {}), ("C_9", RED_STEEL)], ("j_joker",)),
    ([("H_5", {}), ("S_5", {}), ("C_K", RED)], ("j_baron",)),
    ([("H_5", {}), ("S_5", {}), ("C_K", {})], ("j_raised_fist", "j_baron")),
    ([("H_5", {}), ("S_5", {}), ("C_K", {})], ("j_baron", "j_raised_fist")),
], ids=["red played", "steel held", "red steel held", "red steel held, joker",
        "red king held, Baron", "Fist then Baron", "Baron then Fist"])
def test_seals_and_held_cards_score_as_in_the_game(fronts, jokers):
    kernel, game = _pair_score(fronts, jokers)
    assert kernel == game
