"""Game sources: where a learning run's updates get what they learn from.

``rl.ppo.train`` asks its source for one update's worth (``collect``), learns from it, has
the source save what it carries to the next update (``save``) and at the end stop its
workers (``close``). The run's options pick one of three (``for_run``):

- ``Branches`` (``--branch-rate``): single decisions judged by playing the game on with
  another move (``rl.branch``). Each update is one optimiser step, measured on the main
  lines' states and held near the start there.
- ``SameSeed`` (``--plays`` above 1): each seed played ``--plays`` times, each game judged
  against the other plays of its seed (``rl.selfplay.same_seed_scores``).
- ``ValueHead`` (``--plays 1``): game slots play ``--ticks`` steps per update, moves judged
  by the value head (``rl.selfplay.advantages``), which learns alongside.

Branches and same-seed games play in ``--workers`` processes when it is above 1
(``rl.parallel``); value-head rollouts always play in this one.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace

import numpy as np
import torch

from rl.branch import BranchPlay, tally
from rl.model import Policy, Prepared, scored
from rl.parallel import ParallelPlay, ParallelSelfPlay
from rl.selfplay import SelfPlay, advantages, same_seed_scores
from rl.starts import StartPool
from rl.table import Reward

from balatro_bot.run_folder import RunFolder  # noqa: E402  (src is on the path once rl is imported)


@torch.no_grad()
def copy_logp(copy: Policy, prep: Prepared, batch: int = 2048) -> np.ndarray:
    """How likely the copy finds each stored action."""
    out = np.zeros(prep.n, np.float32)
    for at in range(0, prep.n, batch):
        idx = np.arange(at, min(at + batch, prep.n))
        out[idx] = scored(copy, prep, idx)[0].cpu().numpy()
    return out


def explained(target: np.ndarray, guess: np.ndarray) -> float:
    """1 when the guess is exact, 0 when it is no better than the average."""
    var = float(np.var(target))
    return float("nan") if var == 0 else 1.0 - float(np.var(target - guess)) / var


def seed_share(points: np.ndarray) -> float:
    """Of the spread in points between games, the share that comes with the seed
    (rows: seeds, columns: plays of it). 0 when the seed tells nothing, 1 when every
    play of a seed scores the same."""
    within = float(points.var(1, ddof=1).mean())
    between = float(points.mean(1).var(ddof=1)) - within / points.shape[1]
    total = between + within
    return float("nan") if total <= 0 else max(between, 0.0) / total


@dataclass
class Collected:
    """One update's learning material."""

    prep: Prepared
    """The examples the update learns from."""
    old_logp: np.ndarray
    """Per example, its move's log-probability when it was played or drawn."""
    adv: np.ndarray
    """Per example, in points, before normalising."""
    ret: np.ndarray | None
    """Per example, the value head's target; None when the value head does not learn."""
    drift: np.ndarray
    """Per step played, how much more likely the playing policy found its move than the copy."""
    finished: list[dict]
    """The games the update's numbers count."""
    play_seconds: float
    shown: dict
    """Log fields printed on the update's line, logged before the step's numbers."""
    after: dict
    """Log fields logged after the step's numbers."""
    check: tuple[Prepared, np.ndarray] | None = None
    """States a step is measured on instead of its own examples, with their moves'
    log-probabilities (``rl.ppo.one_step``); agreement with the copy is measured there too."""
    pull: tuple[np.ndarray, float] | None = None
    """The copy's log-probabilities of ``check``'s moves, and the weight holding the policy
    near them (``rl.ppo.one_step``)."""


class Source:
    """One way of collecting an update's games. ``one_step``: each update learns by one
    step sized by how far it moves the policy (``rl.ppo.one_step``), else by PPO passes."""

    one_step: bool
    games: BranchPlay | ParallelPlay | SelfPlay | ParallelSelfPlay

    def collect(self, model: Policy, copy: Policy, beta: float) -> Collected:
        """Play with ``model`` and judge its moves, ``beta`` weighting the drift from ``copy``."""
        raise NotImplementedError

    def save(self, state: dict) -> None:
        """Put what the next update and a resume carry on from into ``state`` (written by
        the caller) and the source's own files; ``state["updates"]`` counts this update."""
        state["next_seed"] = self.games.next_seed

    def close(self) -> None:
        if isinstance(self.games, (ParallelPlay, ParallelSelfPlay)):
            self.games.close()


class Branches(Source):
    one_step = True

    def __init__(self, args, state: dict, folder: RunFolder, reward: Reward, deck: str, stake: int) -> None:
        self.folder, self.decisions = folder, args.decisions_per_step
        self.pool = None
        if args.start_share:
            self.pool = StartPool(args.start_pool)
            if args.resume:
                self.pool.load(folder.pool)
        kw = dict(seed=args.seed + state["updates"], first=state["next_seed"], deck=deck, stake=stake,
                  reward=reward, rate=args.branch_rate, draws=args.draws, pool=self.pool,
                  start_share=args.start_share)
        self.games = (ParallelPlay(args.run, workers=args.workers, threads=args.worker_threads, **kw)
                      if args.workers > 1 else BranchPlay(args.run, **kw))
        self.games.next_start = state.get("next_start", 0)
        self.counts: dict = {}

    def collect(self, model: Policy, copy: Policy, beta: float) -> Collected:
        started = time.perf_counter()
        batch = self.games.play(model, self.decisions)
        played = time.perf_counter() - started
        check = Prepared(batch.states)
        start_logp = copy_logp(copy, check)
        restarts = [g for g in batch.finished if g.get("start")]
        self.counts = tally(batch.decisions)
        whole = self.counts["all"]
        after = {"decisions": whole["n"], "untied": whole["main better"] + whole["drawn better"],
                 "main better": whole["main better"], "drawn better": whole["drawn better"]}
        if self.pool is not None:
            after.update({"restarts finished": len(restarts),
                          "restarts won": int(sum(g["won"] for g in restarts)), **self.pool.stats()})
        return Collected(
            Prepared(batch.examples), batch.logp, batch.adv, None, batch.state_logp - start_logp,
            [g for g in batch.finished if not g.get("start")], played,
            {"tied share": whole["tied"] / max(whole["n"], 1),
             "rejoined share": whole["joined"] / max(whole["n"], 1)},
            after, check=(check, batch.state_logp), pull=(start_logp, beta))

    def save(self, state: dict) -> None:
        super().save(state)
        with self.folder.decisions.open("a") as f:
            f.write(json.dumps({"update": state["updates"], **self.counts}) + "\n")
        if self.pool is not None:
            state["next_start"] = self.games.next_start
            self.pool.save(self.folder.pool)


class SameSeed(Source):
    def __init__(self, args, state: dict, reward: Reward, deck: str, stake: int) -> None:
        self.one_step = bool(args.games_per_step)
        self.plays, self.seeds, self.total = args.plays, args.seeds, args.games_per_step or args.seeds * args.plays
        kw = dict(seed=args.seed + state["updates"], first=state["next_seed"], deck=deck, stake=stake,
                  reward=reward)
        self.games = (ParallelSelfPlay(args.run, workers=args.workers, threads=args.worker_threads, **kw)
                      if args.workers > 1 else SelfPlay(args.run, **kw))

    def collect(self, model: Policy, copy: Policy, beta: float) -> Collected:
        started = time.perf_counter()
        played = self.games.whole_games(model, self.total, parallel=self.seeds * self.plays,
                                        repeat=self.plays)
        seconds = time.perf_counter() - started
        prep = Prepared(played.examples)
        drift = played.logp - copy_logp(copy, prep)
        adv, _ = same_seed_scores(played, self.plays, beta * drift)
        points = np.array([g["points"] for g in played.results]).reshape(-1, self.plays)
        return Collected(prep, played.logp, adv, None, drift, played.results, seconds,
                         {"seed luck share": seed_share(points)}, {})


class ValueHead(Source):
    def __init__(self, args, state: dict, reward: Reward, deck: str, stake: int) -> None:
        self.one_step = bool(args.games_per_step)
        self.slots, self.ticks, self.lam = args.slots, args.ticks, args.lam
        self.games = SelfPlay(args.run, seed=args.seed + state["updates"], first=state["next_seed"],
                              deck=deck, stake=stake, reward=reward)

    def collect(self, model: Policy, copy: Policy, beta: float) -> Collected:
        started = time.perf_counter()
        r = self.games.collect(model, self.slots, self.ticks)
        seconds = time.perf_counter() - started
        prep = Prepared(r.examples)
        drift = r.logp - copy_logp(copy, prep)
        adv, ret = advantages(replace(r, reward=r.reward - beta * drift), self.lam)
        return Collected(prep, r.logp, adv, ret, drift, r.finished, seconds,
                         {"value explained": explained(ret, r.value)}, {})


def for_run(args, state: dict, folder: RunFolder, reward: Reward, deck: str, stake: int) -> Source:
    """The source a run's options name, carrying on from ``state`` (a new run's or the
    saved ``state.json``)."""
    if args.branch_rate:
        return Branches(args, state, folder, reward, deck, stake)
    if args.plays > 1:
        return SameSeed(args, state, reward, deck, stake)
    return ValueHead(args, state, reward, deck, stake)
