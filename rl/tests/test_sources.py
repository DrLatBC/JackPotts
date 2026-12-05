"""Game sources: the run's options pick one, each collects an update's learning material
through the same calls, saves what the next update and a resume carry on from, and
starts again where a saved state left off. Play workers report a failure."""

from __future__ import annotations

import argparse
import functools
import json

import numpy as np
import pytest
import torch

from rl import sources
from rl.branch import BranchPlay
from rl.model import Policy
from rl.parallel import Workers
from rl.selfplay import train_seed
from rl.starts import StartPool
from rl.table import Reward
from balatro_bot import train_options
from balatro_bot.run_folder import RunFolder


class ByMoney(Reward):
    """An untrained policy loses every game at ante 1, so every branch would tie: score
    each step by the money it made instead."""

    def points(self, t) -> float:
        return float(t.curr.dollars - t.prev.dollars)


@pytest.fixture(scope="module")
def model() -> Policy:
    torch.manual_seed(0)
    return Policy(width=16, layers=1).eval()


@pytest.fixture(scope="module")
def copy() -> Policy:
    torch.manual_seed(1)
    return Policy(width=16, layers=1).eval()


def options(*flags: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    train_options.add_to(ap)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args(["--run", "src", "--hours", "1", *flags])


def fresh() -> dict:
    return {"updates": 0, "next_seed": 0}


def source(folder: RunFolder, *flags: str, state: dict | None = None) -> sources.Source:
    return sources.for_run(options(*flags), state or fresh(), folder, ByMoney(), "b_blue", 1)


@pytest.mark.parametrize("flags, kind, one_step", [
    ((), sources.SameSeed, False),
    (("--games-per-step", "8"), sources.SameSeed, True),
    (("--plays", "1"), sources.ValueHead, False),
    (("--branch-rate", "0.3"), sources.Branches, True),
])
def test_the_runs_options_pick_its_source(tmp_path, flags, kind, one_step):
    s = source(RunFolder(tmp_path), *flags)
    assert type(s) is kind and s.one_step is one_step


def test_same_seed_games_are_judged_against_their_seeds_other_plays(tmp_path, model, copy):
    s = source(RunFolder(tmp_path), "--plays", "2", "--seeds", "3")
    got = s.collect(model, copy, beta=0.0)
    assert len(got.finished) == 6 and got.ret is None and got.check is None
    assert len(got.adv) == len(got.old_logp) == len(got.drift) == got.prep.n
    seeds = [g["seed"] for g in got.finished]
    assert seeds[0::2] == seeds[1::2] == [train_seed("src", n) for n in range(3)]
    assert list(got.shown) == ["seed luck share"] and got.after == {}
    state = fresh()
    s.save(state)
    assert state == {"updates": 0, "next_seed": 3}


def test_the_drift_weight_takes_points_from_moves_the_copy_finds_unlikely(tmp_path, model, copy):
    folder = RunFolder(tmp_path)
    plain = source(folder, "--plays", "2", "--seeds", "2").collect(model, copy, beta=0.0)
    held = source(folder, "--plays", "2", "--seeds", "2").collect(model, copy, beta=1.0)
    assert np.array_equal(plain.drift, held.drift)
    assert not np.allclose(plain.adv, held.adv)


def test_value_head_rollouts_give_the_head_its_targets(tmp_path, model, copy):
    s = source(RunFolder(tmp_path), "--plays", "1", "--slots", "3", "--ticks", "20")
    got = s.collect(model, copy, beta=0.1)
    assert got.prep.n == 60 and got.ret is not None and len(got.ret) == 60
    assert list(got.shown) == ["value explained"]


def test_branches_are_measured_on_their_main_lines_and_save_their_files(tmp_path, model, copy,
                                                                       monkeypatch):
    monkeypatch.setattr(sources, "BranchPlay", functools.partial(BranchPlay, mains=4))
    folder = RunFolder(tmp_path)
    folder.path.mkdir(parents=True, exist_ok=True)
    s = source(folder, "--branch-rate", "0.3", "--decisions-per-step", "4",
               "--start-share", "0.5", "--start-pool", "4")
    got = s.collect(model, copy, beta=0.25)
    assert got.after["untied"] >= 4 and got.prep.n == 2 * got.after["untied"]
    states, state_logp = got.check
    start_logp, weight = got.pull
    assert weight == 0.25 and states.n == len(state_logp) == len(start_logp) == len(got.drift)
    assert np.allclose(got.drift, state_logp - start_logp)
    assert not any(g.get("start") for g in got.finished)
    assert {"restarts finished", "pool", "pool used"} <= set(got.after)
    state = {"updates": 1, "next_seed": 0}
    s.save(state)
    assert state["next_seed"] == s.games.next_seed > 0 and state["next_start"] == s.games.next_start
    line = json.loads(folder.decisions.read_text().splitlines()[-1])
    assert line["update"] == 1 and line["all"]["n"] == got.after["decisions"]
    assert folder.pool.exists()


def test_a_resumed_source_carries_on_from_its_saved_state(tmp_path):
    folder = RunFolder(tmp_path)
    folder.path.mkdir(parents=True, exist_ok=True)
    pool = StartPool(4)
    pool.used = 7
    pool.save(folder.pool)
    state = {"updates": 5, "next_seed": 40, "next_start": 3}
    s = source(folder, "--branch-rate", "0.3", "--start-share", "0.5", "--start-pool", "4", "--resume",
               state=state)
    assert (s.games.next_seed, s.games.next_start, s.pool.used) == (40, 3, 7)
    assert source(folder, "--plays", "1", state=state).games.next_seed == 40


def _raises(kw: dict):
    def job(model, n):
        raise ValueError(f"worker {kw['w']} got {n}")
    return job


def test_a_failed_worker_is_raised_and_the_workers_closed():
    net = Policy(width=16, layers=1).eval()
    workers = Workers(_raises, [{"w": 0}, {"w": 1}], threads=1)
    try:
        with pytest.raises(RuntimeError, match="worker 1 got 5"):
            workers.ask(net, [None, (5,)])
        assert workers.procs == [] and workers.conns == []
    finally:
        workers.close()
