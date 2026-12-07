"""What the model sees of scoring, jokers, the deck and the coming boss
(``rl.features``: card and joker extras, the draw pile, the upcoming boss, every legal
play scored by the kernel), on real game states."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from jackdaw.core import Game
from jackdaw.engine import actions as A
from jackdaw.env.action_space import ActionType

from rl import dataset
from rl.features import (
    BOSS_KEYS, COPIED, D_CARD_EXTRA, D_RUN_EXTRA, D_SIGHT, ENHANCEMENTS, EDITIONS, HAND_TYPES, LIVE_VALUES,
    RANKS, SEALS, SUITS, TAGS, shop_cards, view_of,
)
from rl.scoring import COUNTING, FORMULAS, Reading
from rl.legal import Subsets, card_sets
from rl.model import (
    BEST_PLAY_AT, D_BEST, D_RUN, LIVE_AT, Policy, Prepared, act, best_plays, widen_inputs,
)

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


def with_small_tag(tag: str) -> Game:
    """A new run whose Small Blind gives ``tag`` when skipped."""
    snap = Game.new("b_blue", 1, "INPUTS").to_dict()
    snap["round_resets"]["blind_tags"]["Small"] = tag
    return Game.from_dict(snap)


def tag_columns(game: Game) -> tuple[list[str], list[str], dict[str, int]]:
    """The tags the view shows on the Small and Big Blind, and the held ones' counts."""
    small, big, held = view_of(game).run_extra[:3 * len(TAGS)].reshape(3, -1)
    return ([TAGS[i] for i in np.flatnonzero(small)], [TAGS[i] for i in np.flatnonzero(big)],
            {TAGS[i]: int(held[i]) for i in np.flatnonzero(held)})


def test_skip_tags_show_while_on_offer_and_held_tags_until_used():
    game = with_small_tag("tag_juggle")
    big = game.to_dict()["round_resets"]["blind_tags"]["Big"]
    assert tag_columns(game) == (["tag_juggle"], [big], {})
    game.step(A.SkipBlind())
    assert tag_columns(game) == ([], [big], {"tag_juggle": 1})
    game.step(A.SelectBlind())
    assert tag_columns(game) == ([], [], {})  # Juggle Tag is used up as the blind starts


def test_a_mega_pack_shows_its_picks_left():
    game = with_small_tag("tag_charm")
    at = 3 * len(TAGS)
    assert view_of(game).run_extra[at] == 0
    game.step(A.SkipBlind())
    assert len(game.pack_cards) > 0 and view_of(game).run_extra[at] == 1.0  # two picks


def test_the_fool_names_the_card_it_copies():
    snap = playing().to_dict()
    snap["game"]["last_tarot_planet"] = "c_mars"
    game = Game.from_dict(snap)
    at = 3 * len(TAGS) + 1
    assert not view_of(game).run_extra[at:].any()  # no Fool held
    game.debug_add("c_fool")
    assert np.flatnonzero(view_of(game).run_extra[at:]).tolist() == [COPIED.index("c_mars")]


def test_an_orbital_tag_names_the_hand_it_levels_up():
    game = with_small_tag("tag_orbital")
    at = 3 * len(TAGS) + 1 + len(COPIED)
    small = view_of(game).run_extra[at:at + len(HAND_TYPES)]
    [named] = [HAND_TYPES[i] for i in np.flatnonzero(small)]
    before = game.hand_levels[named].level
    game.step(A.SkipBlind())
    assert game.hand_levels[named].level == before + 3
    assert not view_of(game).run_extra[at:at + len(HAND_TYPES)].any()


def test_temperance_shows_what_it_pays():
    game = playing()
    game.debug_add("j_blueprint")
    game.debug_add("j_joker")
    game.debug_add("c_temperance")
    paid = float(np.expm1(view_of(game).cons_live[0, LIVE_VALUES.index("dollars")] * 10))
    money = game.dollars
    game.step(A.UseConsumable(0))
    assert paid > 0 and game.dollars - money == pytest.approx(paid, rel=1e-4)


def test_drivers_license_counts_the_enhanced_cards():
    game = playing()
    game.debug_add("j_drivers_license")
    assert live(game)["counter"] == 0
    hand_of(game, [("H_5", "m_glass"), ("S_5", "m_wild"), ("C_9", None)])
    assert live(game)["counter"] == pytest.approx(2)


def live(game: Game, joker: int = 0) -> dict[str, float]:
    """A held joker's live values, unscaled."""
    row = view_of(game).joker_live[joker]
    scale = {"counter": 10, "xmult": 3}
    return {k: float(row[i]) * 10 if k == "counter" else float(np.expm1(row[i] * scale.get(k, 10)))
            for i, k in enumerate(LIVE_VALUES)}


def test_loyalty_card_counts_its_hands_down():
    game = playing()
    game.debug_add("j_loyalty_card")
    before = live(game)
    assert before["xmult"] == pytest.approx(4)
    game.step(A.PlayHand(card_indices=(0,)))
    assert game.phase.name == "SELECTING_HAND"
    after = live(game)
    assert after["counter"] == pytest.approx(game.jokers[0].ability["loyalty_remaining"])
    assert after["counter"] != pytest.approx(before["counter"])


def test_jokers_show_live_values_the_observation_freezes():
    game = playing()
    game.debug_add("j_swashbuckler")
    alone = live(game)["mult"]
    game.debug_add("j_blueprint")
    assert live(game)["mult"] == pytest.approx(alone + game.jokers[1].sell_cost)
    snap = playing().to_dict()
    snap["consumeable_usage"]["totals"]["tarot"] = 7
    game = Game.from_dict(snap)
    game.debug_add("j_fortune_teller")
    assert live(game)["mult"] == pytest.approx(7)


def test_every_jokers_values_are_the_same_with_and_without_the_scoring_snapshot():
    for key in sorted(FORMULAS):
        game = playing()
        game.debug_add(key)
        game.debug_add("j_blueprint")
        game.debug_set(money=23)
        game.step(A.PlayHand(card_indices=(0,)))
        short, whole = Reading(game), Reading(game)
        assert whole.full  # read first, so ``shown`` uses it
        assert short.shown("jokers") == whole.shown("jokers"), key
        assert ("full" in short.__dict__) == (key in COUNTING), key


def test_a_face_down_joker_shows_no_live_values():
    game = playing()
    game.debug_add("j_joker")
    assert view_of(game).joker_live.any()
    snap = game.to_dict()
    snap["areas"]["jokers"][0]["facing"] = "back"
    assert not view_of(Game.from_dict(snap)).joker_live.any()


def test_a_shop_playing_card_shows_its_face_and_seal():
    bot = {"shop": {"cards": [
        {"key": "j_joker", "set": "JOKER", "value": {}, "modifier": []},
        {"key": "S_T", "set": "ENHANCED", "value": {"rank": "T", "suit": "S"},
         "modifier": {"seal": "RED", "enhancement": "GLASS"}},
        {"key": "S_T", "set": "ENHANCED", "value": {"rank": None, "suit": None},
         "modifier": {"enhancement": "STONE"}},
    ]}}
    rows = shop_cards(bot, 5)
    assert not rows[[0, 2, 3, 4]].any()
    names = RANKS + SUITS + SEALS
    assert [names[i] for i in np.flatnonzero(rows[1])] == ["10", "Spades", "RED"]


def test_the_shop_reads_the_playing_cards_the_game_sells():
    """Magic Trick's shop: every playing card for sale shows the rank and suit the game gives it."""
    snap = playing("MAGIC").to_dict()
    snap["game"].update(playing_card_rate=1000)
    game = Game.from_dict(snap)
    game.debug_set(chips=1_000_000)
    game.step(A.PlayHand(card_indices=(0,)))
    game.step(A.CashOut())
    sold = [(i, c) for i, c in enumerate(game.shop_jokers) if c.suit]
    assert sold
    rows = view_of(game).shop_card
    for i, c in sold:
        assert rows[i, RANKS.index(c.rank)] == 1 and rows[i, len(RANKS) + SUITS.index(c.suit)] == 1


def test_the_run_token_and_hand_cards_carry_the_best_play():
    game = playing()
    hand_of(game, [("H_5", None), ("S_5", None), ("C_9", None), ("D_2", None), ("H_K", None)])
    v = view_of(game)
    shop = playing()
    shop.debug_set(chips=1_000_000)
    shop.step(A.PlayHand(card_indices=(0,)))
    shop.step(A.CashOut())
    prep = Prepared(dataset.examples_of([view_of(shop), v, view_of(shop), v]))
    assert not prep.best[0].any() and not prep.best[2].any()  # no play is legal in the shop
    best, need = v.plays[:, 3].max(), v.plays[0, 5]
    for row in (prep.best[1], prep.best[3]):
        assert row[0] == 1 and np.isclose(row[1], np.log1p(best) / 10)
        assert row[3] == (best >= need) and np.isclose(row[4], (v.plays[:, 3] >= need).mean())
        assert np.flatnonzero(row[5:]).tolist() == [HAND_TYPES.index("Pair")]
    hand = prep.tok_start[1] + np.arange(5)
    assert prep.feat[hand, BEST_PLAY_AT].tolist() == [1, 1, 0, 0, 0]
    glob = prep.tokens(np.array([1]))["glob"][0].numpy()
    assert glob.shape == (D_RUN,) and np.array_equal(glob[-D_BEST - D_SIGHT:-D_SIGHT], prep.best[1])


def test_best_plays_matches_a_plain_count():
    rng = np.random.default_rng(0)
    count = rng.integers(0, 6, 300)
    start = np.concatenate([[0], np.cumsum(count)])
    plays = np.zeros((start[-1], 6), np.float32)
    plays[:, 0], plays[:, 3] = rng.integers(1, 13, start[-1]), rng.integers(1, 5, start[-1]) * 100
    plays[:, 5] = np.repeat(rng.integers(1, 5, 300) * 100, count)
    bits = rng.integers(1, 256, start[-1])
    out, cards = best_plays(plays, bits, start)
    for e in range(300):
        p, b = plays[start[e]:start[e + 1]], bits[start[e]:start[e + 1]]
        if not len(p):
            assert not out[e].any() and cards[e] == 0
            continue
        top = min((i for i in range(len(p)) if p[i, 3] == p[:, 3].max()),
                  key=lambda i: int(b[i]).bit_count())
        assert cards[e] == b[top] and out[e, 4 + int(p[top, 0])] == 1
        assert out[e, 3] == (p[top, 3] >= p[0, 5]) and np.isclose(out[e, 4], (p[:, 3] >= p[0, 5]).mean())


def test_shards_without_the_later_inputs_read_them_as_zeros(shard):
    later = ("run_extra", "joker_live", "cons_live", "shop_live", "pack_live", "shop_card", "run_sight",
             "hand_sight", "cons_item", "pack_item", "shop_aim", "pack_aim")
    ex = dataset.Examples({k: v for k, v in shard.arrays.items()
                           if k not in later and k.removesuffix("_n") not in later})
    for name in later:
        assert ex[name].shape == shard[name].shape and not ex[name].any()
    assert shard["run_extra"].any() and shard["joker_live"].any() and shard["run_sight"].any()


def test_a_shard_without_special_cards_has_none(shard):
    ex = dataset.Examples({k: v for k, v in shard.arrays.items() if k not in ("special", "special_n")})
    assert len(shard["special"]) and len(ex["special"]) == 0
    assert Prepared(ex).tokens(np.arange(8))["special"].shape[:2] == (8, 0)


def test_a_network_saved_without_the_later_inputs_plays_as_it_did(shard):
    """Its missing columns load with zero weights, so filling them changes no move."""
    torch.manual_seed(0)
    model = Policy(width=32, layers=1).eval()
    saved = model.state_dict()
    saved["run_in.0.weight"] = saved["run_in.0.weight"][:, :D_RUN - D_SIGHT - D_BEST - D_RUN_EXTRA].clone()
    saved["token_in.weight"] = saved["token_in.weight"][:, :LIVE_AT].clone()
    model.load_state_dict(widen_inputs(saved))
    seen = Prepared(shard)
    blind = copy.copy(seen)
    blind.feat, blind.best = seen.feat.copy(), np.zeros_like(seen.best)
    blind.feat[:, LIVE_AT:] = 0.0
    blind.ex = dataset.Examples({**shard.arrays, "run_extra": np.zeros_like(shard["run_extra"]),
                                 "run_sight": np.zeros_like(shard["run_sight"])})
    idx = np.arange(min(seen.n, 400))
    moves, logp, _ = act(model, seen, idx)
    same, logp_blind, _ = act(model, blind, idx)
    assert moves == same and np.allclose(logp, logp_blind, atol=1e-6)
