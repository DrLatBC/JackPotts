"""A table: a run's points, how it ends (refused, stuck, step limit, won into endless mode),
its end-of-run row, and copies and restarts that play on exactly like the original."""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from jackdaw.env.action_space import ActionType
from jackdaw.env.game_spec import FactoredAction

from rl import dataset, table
from rl.jackdaw_access import ends_on_win
from rl.model import Policy, Prepared, choose
from rl.table import Reward, Table, final_ante


@pytest.fixture(scope="module")
def model() -> Policy:
    torch.manual_seed(0)
    return Policy(width=32, layers=1).eval()


def best(model, t: Table) -> FactoredAction:
    return choose(model, Prepared(dataset.examples_of([t.view])))[0]


def play_out(model, t: Table) -> dict:
    while True:
        step = t.step(best(model, t))
        if step.row is not None:
            return {**step.row, "hash": t.game.state_hash()}


# -- points ---------------------------------------------------------------------------


def _step(won_before, *, beaten=False, won_now=None, move=ActionType.PlayHand,
          chips=0.0, target=300, ante=1):
    return SimpleNamespace(prev=SimpleNamespace(won=won_before, blind_chips=target),
                           curr=SimpleNamespace(chips=chips), blind_beaten=beaten, blind_ante=ante,
                           run_won=bool(won_now) and not won_before,
                           action=SimpleNamespace(action_type=move))


def test_every_blind_before_the_win_earns_a_third():
    r = Reward(8.0, 4.0)
    assert r.points(_step(False, beaten=True)) == pytest.approx(1 / 3)
    assert r.points(_step(False, move=ActionType.SkipBlind)) == pytest.approx(1 / 3)
    assert r.points(_step(False)) == 0.0
    assert r.points(_step(False, beaten=True, won_now=True)) == pytest.approx(8 + 1 / 3)
    assert Reward(0.0, 1.0).points(_step(False, beaten=True, won_now=True)) == pytest.approx(1 / 3)


def test_overkill_pays_the_log_of_score_over_target_capped():
    r = Reward(0.0, 1.0, 0.01)
    assert r.points(_step(False, beaten=True, chips=300 * math.e ** 3)) == pytest.approx(1 / 3 + 0.03)
    assert r.points(_step(True, beaten=True, chips=300 * math.e ** 2)) == pytest.approx(1 / 3 + 0.02)
    assert r.points(_step(False, beaten=True, chips=math.inf)) == pytest.approx(1 / 3 + 0.24)
    assert r.points(_step(False, beaten=True, chips=200)) == pytest.approx(1 / 3)
    assert r.points(_step(False, move=ActionType.SkipBlind, chips=9000)) == pytest.approx(1 / 3)
    assert Reward(0.0, 1.0).points(_step(False, beaten=True, chips=9000)) == pytest.approx(1 / 3)


def test_overkill_by_ante_weights_the_log_by_ante_over_8():
    beaten = dict(beaten=True, chips=300 * math.e ** 2)
    r = Reward(0.0, 1.0, 0.2, True)
    assert r.points(_step(False, ante=2, **beaten)) == pytest.approx(1 / 3 + 0.2 * 2 * 2 / 8)
    assert r.points(_step(False, ante=8, **beaten)) == pytest.approx(1 / 3 + 0.2 * 2)
    assert r.points(_step(True, ante=12, **beaten)) == pytest.approx(1 / 3 + 0.2 * 2)
    assert Reward(0.0, 1.0, 0.2).points(_step(False, ante=2, **beaten)) == pytest.approx(1 / 3 + 0.2 * 2)


def test_endless_blinds_earn_a_third_of_the_endless_bonus_each():
    r = Reward(8.0, 4.0)
    assert r.points(_step(True, beaten=True)) == pytest.approx(4.0 / 3)
    assert r.points(_step(True, move=ActionType.SkipBlind)) == pytest.approx(4.0 / 3)
    assert r.points(_step(True)) == 0.0
    assert Reward(8.0, 0.0).points(_step(True, beaten=True)) == 0.0


def test_only_an_endless_bonus_plays_won_runs_on():
    assert Reward().end_on_win and not Reward(endless_bonus=4.0).end_on_win


def test_a_runs_saved_arguments_set_its_reward():
    assert Reward.from_args({"win_bonus": 16.0}) == Reward(16.0)
    saved = {"win_bonus": 8.0, "endless_bonus": 1.0, "overkill": 0.01, "overkill_by_ante": True}
    assert Reward.from_args(saved) == Reward(8.0, 1.0, 0.01, True)


def test_a_win_scores_ante_9_and_a_loss_its_ante_at_most_9():
    assert final_ante(True, 8) == final_ante(True, 14) == 9
    assert final_ante(False, 3) == 3 and final_ante(False, 12) == 9


# -- how a run ends -------------------------------------------------------------------


def test_a_refused_move_ends_the_run_cut_short():
    t = Table.start("RLE-000001")
    step = t.step(FactoredAction(int(ActionType.Discard), card_target=(0,)))  # at blind select
    assert step.row["cut"].startswith("refused: ") and not step.row["won"]
    assert step.row["steps"] == 1 and "points" not in step.row


def test_the_step_limit_ends_the_run(model):
    t = Table.start("RLE-000001", reward=Reward(), max_steps=4)
    rows = [t.step(best(model, t)).row for _ in range(4)]
    assert rows[:3] == [None] * 3
    assert rows[3] == {"seed": "RLE-000001", "won": False, "ante": 1, "steps": 4,
                       "cut": "step limit", "points": t.points}


def _stuck_after(steps, make_env):
    """``make_env`` whose game offers no legal action after ``steps`` steps."""
    def stuck_env(*a, **k):
        env = make_env(*a, **k)
        step, taken = env.step, [0]

        def stepped(action):
            out = list(step(action))
            taken[0] += 1
            if taken[0] == steps and not (out[1] or out[2]):
                info = dict(out[4])
                mask = info["action_mask"]
                info["action_mask"] = dataclasses.replace(
                    mask, type_mask=np.zeros_like(mask.type_mask))
                out[4] = info
            return tuple(out)
        env.step = stepped
        return env
    return stuck_env


def test_a_run_with_no_legal_action_ends_cut_short(model, monkeypatch):
    monkeypatch.setattr(table, "make_env", _stuck_after(3, table.make_env))
    row = play_out(model, Table.start("RLE-000001"))
    assert (row["steps"], row["cut"], row["won"]) == (3, "no legal action", False)


class _Ending:
    """An engine whose next step ends a won run at ``ante``, cut short by ``cut``; the run
    was already won before the step if ``won_before``."""

    def __init__(self, ante: int, cut: dict, won_before: bool = True) -> None:
        self.ante, self.cut, self.won_before = ante, cut, won_before

    def step(self, move):
        info = {"prev_state": SimpleNamespace(won=self.won_before, ante=self.ante, phase=None),
                "state": SimpleNamespace(won=True, ante=self.ante, phase=None),
                "game": None, **self.cut}
        return None, False, True, False, info


@pytest.mark.parametrize("endless", [False, True])
def test_a_won_run_cut_short_keeps_its_win(endless):
    t = Table("s", _Ending(11, {"not_ported": "Ankh"}), {}, reward=None, endless=endless,
              order_plays=True, steps=40)
    row = t.step(FactoredAction(int(ActionType.CashOut))).row
    assert row["won"] and row["ante"] == 9 and row["cut"] is None and row["steps"] == 41
    if endless:
        assert (row["endless ante"], row["endless cut"]) == (11, "not ported: Ankh")
    else:
        assert "endless ante" not in row


def test_only_the_step_that_wins_says_so():
    def won_here(won_before):
        t = Table("s", _Ending(9, {}, won_before), {}, reward=None, endless=True, order_plays=True)
        return t.step(FactoredAction(int(ActionType.CashOut))).won_here
    assert won_here(False) and not won_here(True)


# -- copies and restarts --------------------------------------------------------------


def test_a_copied_table_plays_out_exactly_like_the_original(model):
    t = Table.start("RLE-000002", reward=Reward())
    for _ in range(25):
        t.step(best(model, t))
    copy = t.copy()
    assert copy.game.state_hash() == t.game.state_hash()
    assert (copy.steps, copy.points) == (t.steps, t.points)
    assert play_out(model, copy) == play_out(model, t)


def test_a_table_from_a_game_plays_on_from_it(model):
    t = Table.start("RLE-000003")
    for _ in range(10):
        t.step(best(model, t))
    restart = Table.from_game("start-x", t.game.clone())
    assert restart.steps == 0 and restart.seed == "start-x"
    assert play_out(model, restart)["hash"] == play_out(model, t)["hash"]


def test_endless_tables_play_won_runs_on():
    assert ends_on_win(Table.start("RLE-000001")._env)
    t = Table.start("RLE-000001", endless=True)
    assert not ends_on_win(t._env) and not ends_on_win(t.copy()._env)
