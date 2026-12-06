"""Automatic play order: the cards a policy chose, played in their best order."""

from __future__ import annotations

from jackdaw.core.game import Game
from jackdaw.engine import actions as A
from jackdaw.env.action_space import ActionType
from jackdaw.env.game_spec import FactoredAction

import random
from itertools import combinations

from balatro_bot.context import RoundContext
from balatro_bot.domain.scoring.play_order import play_plan
from rl import dataset
from rl.convert import left_moves
from rl.ordering import (
    ORDER_CARDS,
    ORDER_EDITIONS,
    ORDER_JOKERS,
    bot_order,
    bot_state,
    order_can_change,
    put_in_order,
)
from rl.playback import apply_pre, make_env


def _what_the_bot_did(shard, i, hand_size) -> list[int]:
    """The order the bot played example ``i``'s cards in, by their places in the hand
    before its reorder."""
    pre = [int(c) for c in shard.rows("pre", i)]
    if not pre:
        return sorted(shard.action(i).card_target)
    perm = list(range(hand_size))
    for code in pre:
        at = code - dataset.PRE_HAND_LEFT
        perm[at - 1], perm[at] = perm[at], perm[at - 1]
    return [perm[j] for j in sorted(shard.exec_action(i).card_target)]


def _plays(shard, g):
    """Game ``g`` played back; yields ``(example, game)`` before each stored play."""
    env = make_env(str(shard["g_deck"][g]), int(shard["g_stake"][g]))
    _, _, info = env.reset(seed=str(shard["g_seed"][g]))
    for i in shard.game_examples(g):
        if int(shard["act_type"][i]) == ActionType.PlayHand:
            yield i, info["game"]
        apply_pre(info["game"], shard.rows("pre", i))
        _, _, _, _, info = env.step(shard.exec_action(i))


def test_the_bot_sees_its_usual_state(shard):
    env = make_env("b_blue", 1)
    _, _, info = env.reset(seed=str(shard["g_seed"][0]))
    state = bot_state(info["game"])
    assert state["state"] == "BLIND_SELECT"
    assert "counters" in state  # a field only the fork's view carries


def _score(game, order) -> float:
    """What the hand cards score played left to right in ``order``, on a copy."""
    trial = Game(game._g.clone())
    rearrange, played = play_plan(list(order), len(trial.hand))
    for at in left_moves(rearrange) if rearrange else []:
        trial.step(A.SwapHandLeft(at))
    return float(trial.preview_play(played).total)


def test_the_order_scores_at_least_what_the_bot_played(shard):
    """On the fixture bot's plays the order chosen now scores at least as much as the
    order the bot played, by the game's own scoring."""
    plays = better = 0
    for g in range(shard.n_games):
        for i, game in _plays(shard, g):
            if int(shard["flags"][i]) & dataset.BELL:
                continue  # the recorded bot did not choose the forced card
            did = _what_the_bot_did(shard, i, len(game.hand))
            order = bot_order(game, shard.action(i).card_target)
            new, old = _score(game, order), _score(game, did)
            assert new >= old, (g, i, did, order, new, old)
            plays += 1
            better += new > old
    assert plays > 100


def test_the_order_is_the_bot_round_search_order(shard):
    """rl plays in the order the bot's own round search gives for the same state."""
    reordered = 0
    for g in range(shard.n_games):
        for i, game in _plays(shard, g):
            cards = list(shard.action(i).card_target)
            if not order_can_change(game, cards):
                continue
            order = bot_order(game, cards)
            assert order == RoundContext.from_state(bot_state(game)).search.order(cards), (g, i)
            reordered += order != sorted(cards)
    assert reordered > 0


def _order_holds(game, cards) -> bool:
    """The quick check never says "hand order" where the full rule gives another."""
    return order_can_change(game, cards) or bot_order(game, cards) == sorted(cards)


def test_the_quick_check_agrees_with_the_full_rule(shard):
    rng = random.Random(0)
    checked = skipped = 0
    for g in range(shard.n_games):
        for i, game in _plays(shard, g):
            hand = range(len(game.hand))
            picks = [shard.action(i).card_target] + [
                rng.choice(list(combinations(hand, k))) for k in (2, 3, 4, 5) if k <= len(game.hand)]
            for cards in picks:
                assert _order_holds(game, cards), (g, i, cards)
                checked += 1
                skipped += not order_can_change(game, cards)
    assert checked > 400 and skipped > 0


def test_the_order_lists_are_the_ones_the_bot_reorders_for():
    """The quick check's lists come from the bot's play order. A change here changes which
    plays the bot's rule orders, so it is a change to what the model plays."""
    assert ORDER_JOKERS == {"j_hanging_chad", "j_photograph", "j_triboulet", "j_ancient",
                            "j_bloodstone", "j_idol"}
    assert ORDER_CARDS == {"m_glass"}
    assert ORDER_EDITIONS == {"polychrome"}


def test_the_quick_check_sees_glass_and_the_order_jokers(shard):
    env = make_env("b_blue", 1)
    _, _, info = env.reset(seed=str(shard["g_seed"][0]))
    game = info["game"]
    game.step(A.SelectBlind())
    plain = (0, 1)
    assert not order_can_change(game, plain)
    game.debug_add("H_A", enhancement="m_glass")
    glass = next(k for k, c in enumerate(game.hand) if c.key == "m_glass")
    other = next(k for k in range(len(game.hand)) if k != glass)
    assert order_can_change(game, (other, glass))
    assert bot_order(game, sorted([glass, other]))[-1] == glass
    plain = tuple(k for k in range(len(game.hand)) if k != glass)[:2]
    assert not order_can_change(game, plain)
    game.debug_add("S_K", edition="polychrome")
    poly = next(k for k, c in enumerate(game.hand) if c.edition == "polychrome")
    assert order_can_change(game, (plain[0], poly))
    game.debug_add("j_triboulet")
    assert order_can_change(game, (0, 1))
    assert not order_can_change(game, (0,))


def test_games_end_as_recorded_when_the_wrapper_orders_the_plays(shard):
    """Feed back only which cards the bot played; the wrapper puts them in order."""
    for g in (2, 3, 4):  # the three losses
        env = make_env(str(shard["g_deck"][g]), int(shard["g_stake"][g]))
        _, _, info = env.reset(seed=str(shard["g_seed"][g]))
        for i in shard.game_examples(g):
            action = shard.action(i)
            if action.action_type == ActionType.PlayHand:
                cards = put_in_order(info["game"], action.card_target)
                action = FactoredAction(int(ActionType.PlayHand), card_target=cards)
            else:
                apply_pre(info["game"], shard.rows("pre", i))
            _, terminated, truncated, _, info = env.step(action)
        state = info["state"]
        assert terminated and not truncated
        assert (state.ante, state.round, state.dollars) == tuple(int(v) for v in shard["g_final"][g])


def test_cards_already_in_order_are_left_where_they_are(shard):
    i, game = next(
        (i, game) for i, game in _plays(shard, 3) if not len(shard.rows("pre", i))
        and not int(shard["flags"][i]) & dataset.BELL)
    before = [c.sort_id for c in game.hand]
    cards = shard.action(i).card_target
    assert put_in_order(game, cards) == cards
    assert [c.sort_id for c in game.hand] == before


def test_a_reordered_play_swaps_the_cards_among_their_own_slots(shard):
    found = None
    for g in range(shard.n_games):
        for i, game in _plays(shard, g):
            if int(shard["flags"][i]) & dataset.BELL:
                continue
            order = bot_order(game, shard.action(i).card_target)
            if order != sorted(order):
                found = (game, order, shard.action(i).card_target)
                break
        if found:
            break
    game, order, chosen = found
    before = [c.sort_id for c in game.hand]
    cards = put_in_order(game, chosen)
    after = [c.sort_id for c in game.hand]
    assert cards == tuple(sorted(order))
    assert [after[k] for k in cards] == [before[k] for k in order]
    assert all(after[k] == before[k] for k in range(len(before)) if k not in cards)
