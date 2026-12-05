"""The legal-move rule (``rl.legal``): one view and a batch of stored examples agree."""

from __future__ import annotations

import numpy as np
from jackdaw.core import Game
from jackdaw.engine import actions as A
from jackdaw.env.action_space import ActionType
from jackdaw.env.game_spec import FactoredAction

from rl import dataset, legal
from rl.features import view_of
from rl.model import Prepared

PLAY, USE = int(ActionType.PlayHand), int(ActionType.UseConsumable)


def blind_game(boss: str | None = None, seed: str = "LEGAL") -> Game:
    """A new run with its small blind selected (made ``boss`` when given)."""
    snap = Game.new("b_blue", 1, seed).to_dict()
    if boss:
        snap["round_resets"]["blind_choices"]["Small"] = boss
    game = Game.from_dict(snap)
    game.step(A.SelectBlind())
    return game


def batched(view, action_type: int, entity: int | None) -> list[tuple[int, ...]]:
    """``legal.selections`` for one move at ``view``, as sorted index tuples."""
    prep = Prepared(dataset.examples_of([view]))
    groups = list(legal.selections(prep, np.zeros(1, np.int64), np.zeros(1, np.int64),
                                   np.array([action_type]), np.array([-1 if entity is None else entity])))
    if not groups:
        return []
    (_, subsets, ok), = groups
    return [tuple(int(c) for c in np.flatnonzero(subsets.member[r])) for r in np.flatnonzero(ok[0])]


def test_subsets_are_every_selection_of_up_to_five_cards():
    s = legal.Subsets.of(8)
    assert len(s.bits) == 218 == len(set(s.bits.tolist()))
    assert s.member.sum(1).tolist() == s.size.tolist()


def test_aura_takes_one_card_without_an_edition():
    game = blind_game()
    game.debug_add("c_aura")
    game.debug_add("H_A", edition="foil")
    view = view_of(game)
    foil = len(game.hand) - 1
    sets = legal.card_sets(view, USE, 0)
    assert sets == [(i,) for i in range(len(game.hand)) if i != foil]
    assert batched(view, USE, 0) == sets
    assert legal.check(view, FactoredAction(USE, card_target=(0,), entity_target=0)) is None
    assert "may not" in legal.check(view, FactoredAction(USE, card_target=(foil,), entity_target=0))
    assert "bounds" in legal.check(view, FactoredAction(USE, card_target=(0, 1), entity_target=0))


def test_every_selection_holds_cerulean_bells_card():
    game = blind_game("bl_final_bell")
    view = view_of(game)
    forced = view.mask.forced_card
    sets = legal.card_sets(view, PLAY, None)
    assert len(game.hand) == 8 and len(sets) == 1 + 7 + 21 + 35 + 35
    assert all(forced in s for s in sets)
    assert batched(view, PLAY, None) == sets
    other = next(i for i in range(len(game.hand)) if i != forced)
    assert "forced card" in legal.check(view, FactoredAction(PLAY, card_target=(other,)))


def test_the_psychic_masks_every_play_of_fewer_than_five_cards():
    game = blind_game("bl_psychic")
    view = view_of(game)
    assert view.zeroed
    sets = legal.card_sets(view, PLAY, None)
    assert sets and all(len(s) == 5 for s in sets)
    assert batched(view, PLAY, None) == sets
    assert legal.check(view, FactoredAction(PLAY, card_target=(0,))) == legal.BOSS_ZEROED
    assert legal.check(view, FactoredAction(PLAY, card_target=(0, 1, 2, 3, 4))) is None
    # A discard of fewer than five is still fine.
    assert legal.check(view, FactoredAction(int(ActionType.Discard), card_target=(0,))) is None


def test_the_psychic_masks_nothing_when_no_five_card_play_is_left():
    game = blind_game("bl_psychic")
    game.debug_set_hand([c.sort_id for c in game.hand[:4]])
    view = view_of(game)
    assert view.zeroed == ()
    assert legal.check(view, FactoredAction(PLAY, card_target=(0,))) is None


def test_check_names_what_is_wrong():
    view = view_of(blind_game())
    assert legal.check(view, FactoredAction(PLAY, card_target=(0, 1))) is None
    assert "without cards" in legal.check(view, FactoredAction(PLAY))
    assert "type mask" in legal.check(view, FactoredAction(int(ActionType.Reroll)))
    assert "bounds" in legal.check(view, FactoredAction(PLAY, card_target=(0, 1, 2, 3, 4, 5)))


def test_without_takes_refused_moves_out_of_the_mask():
    game = blind_game()
    game.debug_add("c_aura")
    view = view_of(game)
    cut = legal.without(view, {(USE, 0), (PLAY, None)})
    assert not cut.mask.type_mask[USE] and not cut.mask.type_mask[PLAY]
    assert view.mask.type_mask[USE] and view.mask.type_mask[PLAY]
    assert legal.without(view, set()) is view


def test_a_bot_play_the_boss_zeroes_converts_flagged(records):
    from rl.convert import _Converter

    c = _Converter(records[0], cross_check=False)
    c.game = blind_game("bl_eye")
    c.game.step(A.PlayHand(card_indices=(0,)))
    zeroed = view_of(c.game).zeroed
    assert zeroed
    cards = tuple(int(i) for i in np.flatnonzero([(zeroed[0] >> k) & 1 for k in range(16)]))
    c.emit(FactoredAction(PLAY, card_target=cards))
    c.emit(FactoredAction(int(ActionType.Discard), card_target=cards))
    assert c.examples[0].flags & dataset.BOSS_ZEROED
    assert not c.examples[1].flags & dataset.BOSS_ZEROED


def test_imitation_training_leaves_flagged_plays_out(shard, tmp_path, monkeypatch):
    from rl import train

    monkeypatch.setattr(train, "HELDOUT", tmp_path / "heldout.txt")
    every = set(np.concatenate(train.split(shard)[:2]).tolist())
    flags = shard.arrays["flags"].copy()
    flagged = sorted(every)[:3]
    flags[flagged] |= dataset.BOSS_ZEROED
    ex = dataset.Examples({**shard.arrays, "flags": flags})
    left = set(np.concatenate(train.split(ex)[:2]).tolist())
    assert left == every - set(flagged)
