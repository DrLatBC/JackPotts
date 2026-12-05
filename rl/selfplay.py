"""Games a policy plays by itself, recorded step by step for learning.

Many games run side by side, each on its own table (``rl.table``). At each tick every
game takes one step: the policy samples an action for each (``rl.model.act`` with a
generator) and the table plays it and counts its points (``rl.table.Reward``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from rl import dataset
from rl.model import Policy, Prepared, act
from rl.table import DECK, MAX_STEPS, STAKE, Reward, Table


def train_seed(run: str, n: int) -> str:
    """The ``n``-th training seed of a run. The dash keeps it apart from the game's own
    8-character seeds; the prefix from the evaluation seeds."""
    return f"RLT-{run}-{n:07d}"


@dataclass
class Rollout:
    """The steps of one stretch of play, ``ticks`` x ``games``, in tick order: step
    ``k`` is game slot ``k % games`` at tick ``k // games``."""

    examples: dataset.Examples
    logp: np.ndarray
    value: np.ndarray
    reward: np.ndarray
    done: np.ndarray
    """The game ended on this step (the slot's next step starts a new game)."""
    last_value: np.ndarray
    """Per slot, the value of the state play stopped at (a fresh game's start where the
    last tick ended one; ``done`` makes it count for nothing then)."""
    games: int
    finished: list[dict] = field(default_factory=list)


@dataclass
class Games:
    """Whole games, every step in play order per game."""

    examples: dataset.Examples
    reward: np.ndarray
    game: np.ndarray
    """Per step, the game it belongs to (an index into ``results``)."""
    results: list[dict]
    logp: np.ndarray
    """Per step, the log-probability of the move the policy drew."""

    def points_to_go(self) -> np.ndarray:
        """Per step, the points the rest of its game brought."""
        out = np.zeros(len(self.reward), np.float32)
        for g in range(len(self.results)):
            steps = np.flatnonzero(self.game == g)
            out[steps] = np.cumsum(self.reward[steps][::-1])[::-1]
        return out


class SelfPlay:
    """Games on the training seeds ``train_seed(run, first), train_seed(run, first+1), ...``."""

    def __init__(self, run: str, *, seed: int = 0, first: int = 0,
                 max_steps: int = MAX_STEPS, deck: str = DECK, stake: int = STAKE,
                 reward: Reward = Reward()) -> None:
        self.run, self.reward, self.max_steps = run, reward, max_steps
        self.deck, self.stake = deck, stake
        self.next_seed = first
        self.generator = torch.Generator().manual_seed(seed)
        self.slots: list[Table] = []

    def _new_game(self, seed: str | None = None) -> Table:
        """A game on ``seed``, or on the next training seed."""
        if seed is None:
            seed = train_seed(self.run, self.next_seed)
            self.next_seed += 1
        return Table.start(seed, self.deck, self.stake, reward=self.reward,
                           endless=not self.reward.end_on_win, max_steps=self.max_steps)

    def _tick(self, model: Policy, writer: dataset.ShardWriter):
        """Every slot takes one sampled step. Per slot: the action's log-probability,
        the value, the points, and the game's result if it ended (else ``None``)."""
        views = [t.view for t in self.slots]
        actions, logp, value = act(model, Prepared(dataset.examples_of(views)),
                                   generator=self.generator)
        reward = np.zeros(len(self.slots), np.float32)
        ended: list[dict | None] = []
        for k, (t, view, action) in enumerate(zip(self.slots, views, actions)):
            writer.add(view, action)
            step = t.step(action)
            reward[k] = step.points
            ended.append(step.row)
        return logp, value, reward, ended

    def collect(self, model: Policy, games: int, ticks: int) -> Rollout:
        """``games`` slots each take ``ticks`` steps; a game that ends is replaced at
        once by one on the next seed. Slots carry over from one call to the next."""
        while len(self.slots) < games:
            self.slots.append(self._new_game())
        n = len(self.slots)
        writer = dataset.ShardWriter()
        writer.start_game("", "", self.deck, self.stake)
        logp = np.zeros((ticks, n), np.float32)
        value = np.zeros((ticks, n), np.float32)
        reward = np.zeros((ticks, n), np.float32)
        done = np.zeros((ticks, n), bool)
        finished: list[dict] = []
        model.eval()
        for tick in range(ticks):
            logp[tick], value[tick], reward[tick], ended = self._tick(model, writer)
            for k, result in enumerate(ended):
                if result is not None:
                    done[tick, k] = True
                    finished.append(result)
                    self.slots[k] = self._new_game()
        writer.end_game(False, {"ante": 0, "round": 0, "money": 0})
        views = [t.view for t in self.slots]
        _, _, last = act(model, Prepared(dataset.examples_of(views)))
        return Rollout(
            examples=dataset.Examples(writer.arrays()), logp=logp.reshape(-1),
            value=value.reshape(-1), reward=reward.reshape(-1), done=done.reshape(-1),
            last_value=last, games=n, finished=finished,
        )

    def whole_games(self, model: Policy, total: int, parallel: int = 64,
                    repeat: int = 1) -> Games:
        """Play ``total`` new games to their end, ``parallel`` at a time. With
        ``repeat`` above 1, each new seed is played that many times in a row (games
        ``k * repeat`` to ``k * repeat + repeat - 1`` share a seed); only the policy's
        draws differ between them."""
        groups = -(-total // repeat)
        numbers = list(range(self.next_seed, self.next_seed + groups))
        self.next_seed += groups
        return self.games_on(model, numbers, parallel, repeat, total)

    def games_on(self, model: Policy, numbers: list[int], parallel: int, repeat: int,
                 total: int | None = None) -> Games:
        """Each training seed ``train_seed(run, n)`` of ``numbers`` played ``repeat`` times
        in a row (``total`` games in all, the last seed's plays cut short when it is not a
        multiple), ``parallel`` at a time."""
        total = len(numbers) * repeat if total is None else total
        writer = dataset.ShardWriter()
        writer.start_game("", "", self.deck, self.stake)
        self.slots = []
        game_of_slot: list[int] = []
        rewards: list[np.ndarray] = []
        logps: list[np.ndarray] = []
        games: list[np.ndarray] = []
        results: list[dict | None] = []
        started = 0
        seed = None
        model.eval()
        while started < total or self.slots:
            while started < total and len(self.slots) < parallel:
                if started % repeat == 0:
                    seed = train_seed(self.run, numbers[started // repeat])
                self.slots.append(self._new_game(seed))
                game_of_slot.append(started)
                results.append(None)
                started += 1
            logp, _, reward, ended = self._tick(model, writer)
            rewards.append(reward)
            logps.append(logp)
            games.append(np.asarray(game_of_slot))
            keep = [k for k, result in enumerate(ended) if result is None]
            for k, result in enumerate(ended):
                if result is not None:
                    results[game_of_slot[k]] = result
            self.slots = [self.slots[k] for k in keep]
            game_of_slot = [game_of_slot[k] for k in keep]
        writer.end_game(False, {"ante": 0, "round": 0, "money": 0})
        return Games(dataset.Examples(writer.arrays()), np.concatenate(rewards),
                     np.concatenate(games), results, np.concatenate(logps))


def same_seed_scores(games: Games, repeat: int, penalty: np.ndarray | None = None):
    """Per step, how its game did against the other plays of the same seed: the game's
    points (less ``penalty`` summed over its steps) minus the average of the others.
    Also each game's points less penalty."""
    n = len(games.results)
    if repeat < 2 or n % repeat:
        raise ValueError(f"{n} games cannot be split into groups of {repeat} plays")
    cost = games.reward if penalty is None else games.reward - penalty
    total = np.bincount(games.game, weights=cost, minlength=n)
    groups = total.reshape(-1, repeat)
    others = (groups.sum(1, keepdims=True) - groups) / (repeat - 1)
    return (groups - others).reshape(-1)[games.game].astype(np.float32), total


def advantages(r: Rollout, lam: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Per step, how much better the game went than the value expected (smoothed over
    the following steps by ``lam``), and the points that followed as the value's target.
    No discount within a game; a game that ended is followed by nothing."""
    n = r.games
    ticks = len(r.reward) // n
    reward = r.reward.reshape(ticks, n)
    value = r.value.reshape(ticks, n)
    done = r.done.reshape(ticks, n)
    adv = np.zeros((ticks, n), np.float32)
    running = np.zeros(n, np.float32)
    following = r.last_value.astype(np.float32)
    for tick in range(ticks - 1, -1, -1):
        alive = ~done[tick]
        delta = reward[tick] + np.where(alive, following, 0.0) - value[tick]
        running = delta + lam * np.where(alive, running, 0.0)
        adv[tick] = running
        following = value[tick]
    return adv.reshape(-1), (adv + value).reshape(-1)
