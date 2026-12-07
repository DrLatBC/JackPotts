"""A table: one run the model plays in Jackdaw.

A table starts from a seed, a big-starts game or another table. Each ``step`` puts a play
in the bot's order (``rl.ordering``), steps the engine, counts the step's points and, once
the run is over, gives its end-of-run row. Self-play, evaluation and branch training all
play their games on tables and batch the model's calls across them themselves.

Points (``Reward``): a third of a point per blind beaten or skipped (a whole ante earns
one) and the win bonus more for the win, so a run that stops at its win is worth about
its final ante minus one, plus the bonus when won. With an endless bonus a won run plays
on into endless mode, each blind beaten or skipped there earning a third of the bonus.
With ``overkill`` above 0, a beaten blind also earns ``overkill`` times the natural log of
its score over target, the log capped at ``OVERKILL_CAP``: a small, ever-growing pull
toward bigger engines that never outweighs the blind itself. With ``overkill_by_ante``
that is weighted by the blind's ante over 8 (endless antes count as 8), so the margin
pays most where thin margins lose runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from jackdaw.engine.actions import GamePhase
from jackdaw.env.action_space import ActionType, FactoredAction
from jackdaw.env.rewards import Transition

from rl.features import View
from rl.hidden import after_move
from rl.ordering import put_in_order
from rl.playback import copy_env, env_from_game, env_view, make_env, no_legal_action
from rl.scoring import Reading

from balatro_bot.train_options import old  # noqa: E402  (src is on the path once rl.ordering is imported)

WIN_ANTE = 9
MAX_STEPS = 3000
DECK, STAKE = "b_blue", 1
"""What learning by playing plays on unless a run picks its own: Blue deck, White stake."""

WIN_BONUS = old("win_bonus")
ENDLESS_BONUS = old("endless_bonus")
"""Points per endless ante; 0 ends each run at its win."""
OVERKILL = old("overkill")
OVERKILL_CAP = 24.0
"""The most the log of a blind's score over target counts for (endless scores reach
infinity)."""

_CUT_KEYS = (("refused", "refused"), ("not_ported", "not ported"), ("vetoed", "vetoed"))


def final_ante(won: bool, ante: int) -> int:
    """The ante a run is scored at: 9 for a win, else the ante it ended on, at most 9."""
    return WIN_ANTE if won else min(int(ante), WIN_ANTE)


def overkill_log(chips: float, target: float) -> float:
    """The natural log of a beaten blind's score over its target, from 0 (a blind only
    just beaten, or saved by Mr. Bones) to ``OVERKILL_CAP``."""
    if not target > 0 or not chips > target:
        return 0.0
    return min(math.log(chips / target), OVERKILL_CAP)


@dataclass(frozen=True)
class Reward:
    """How many points each step of a run earns."""

    win_bonus: float = WIN_BONUS
    endless_bonus: float = ENDLESS_BONUS
    overkill: float = OVERKILL
    overkill_by_ante: bool = False

    @classmethod
    def from_args(cls, args: dict) -> Reward:
        """The reward a learning run's saved arguments set; older runs lack the later ones."""
        return cls(args.get("win_bonus", WIN_BONUS), args.get("endless_bonus", ENDLESS_BONUS),
                   args.get("overkill", OVERKILL), bool(args.get("overkill_by_ante", False)))

    @property
    def end_on_win(self) -> bool:
        """Runs stop at their win: there are no points for endless mode."""
        return not self.endless_bonus

    def points(self, t: Transition) -> float:
        """Before the win, a third per blind beaten or skipped and the win bonus on the step
        that wins; after it, a third of ``endless_bonus`` per blind beaten or skipped. A
        beaten blind adds ``overkill`` times the log of its score over target, times its ante
        over 8 (at most 1) with ``overkill_by_ante``."""
        passed = t.blind_beaten or t.action.action_type == ActionType.SkipBlind
        earned = (self.endless_bonus if t.prev.won else 1.0) / 3 if passed else 0.0
        if t.run_won:
            earned += self.win_bonus
        if self.overkill and t.blind_beaten:
            weight = (min(t.blind_ante, WIN_ANTE - 1) / (WIN_ANTE - 1)
                      if self.overkill_by_ante else 1.0)
            earned += self.overkill * weight * overkill_log(t.curr.chips, t.prev.blind_chips)
        return earned


@dataclass
class Step:
    """What one move on a table did."""

    transition: Transition
    points: float
    """The points the move earned (0 on a table without a reward)."""
    won_here: bool
    """This move won the run."""
    row: dict | None
    """The end-of-run row once the run is over, else ``None``."""


class Table:
    """One run being played. Make one with ``start``, ``from_game`` or ``copy``.

    The end-of-run row: ``seed``, ``won``, ``ante`` (``final_ante``), ``steps``, ``cut``
    (why a lost run was cut short: ``"refused: ..."``, ``"not ported: ..."``,
    ``"vetoed: ..."``, ``"no legal action"`` or ``"step limit"``; ``None`` for a run won or
    lost in play), ``points`` on a table with a reward, and on an endless table's won run
    ``endless ante`` (the ante it ended on) and ``endless cut`` (why endless mode was cut
    short, if it was). Steps and points count the whole run, endless mode included."""

    def __init__(self, seed: str, env, info: dict, *, reward: Reward | None, endless: bool,
                 order_plays: bool, steps: int = 0, points: float = 0.0,
                 unseen: frozenset[int] = frozenset()) -> None:
        self.seed = seed
        self._env, self._info = env, info
        self._reading: Reading | None = None
        self.reward, self.endless, self.order_plays = reward, endless, order_plays
        self.steps, self.points = steps, points
        self._unseen = unseen  # the cards discarded face down this round

    @classmethod
    def start(cls, seed: str, deck: str = DECK, stake: int = STAKE, *,
              reward: Reward | None = None, endless: bool = False, order_plays: bool = True,
              max_steps: int = MAX_STEPS) -> Table:
        """A new run on ``seed``. ``endless`` plays a won run on into endless mode."""
        env = make_env(deck, stake, on_refusal="truncate", max_steps=max_steps,
                       end_on_win=not endless)
        _, _, info = env.reset(seed=seed)
        return cls(seed, env, info, reward=reward, endless=endless, order_plays=order_plays)

    @classmethod
    def from_game(cls, seed: str, game, deck: str = DECK, stake: int = STAKE, *,
                  reward: Reward | None = None, endless: bool = False, order_plays: bool = True,
                  max_steps: int = MAX_STEPS) -> Table:
        """A run playing on from ``game`` (which the table takes over), named ``seed``."""
        env, info = env_from_game(game, deck, stake, on_refusal="truncate",
                                  max_steps=max_steps, end_on_win=not endless)
        return cls(seed, env, info, reward=reward, endless=endless, order_plays=order_plays)

    def copy(self) -> Table:
        """An independent table at the same point of the same run, with its steps and
        points so far: played the same way, both end alike."""
        env, info = copy_env(self._env)
        return Table(self.seed, env, info, reward=self.reward, endless=self.endless,
                     order_plays=self.order_plays, steps=self.steps, points=self.points,
                     unseen=self._unseen)

    @property
    def game(self):
        """The run as it stands (``jackdaw.core.Game``); read it, don't change it."""
        return self._info["game"]

    @property
    def mask(self):
        """The moves legal at this decision point (``jackdaw.env.action_space.ActionMask``)."""
        return self._info["action_mask"]

    @property
    def view(self) -> View:
        """What the model sees at this decision point."""
        return env_view(self._info, self._read())

    def _read(self) -> Reading:
        """The game's reads at this decision point, shared by the view and the play order."""
        if self._reading is None:
            self._reading = Reading(self.game, self._unseen)
        return self._reading

    def step(self, move: FactoredAction) -> Step:
        """Play ``move``; a play goes out in the bot's order unless the table was made
        with ``order_plays=False``."""
        if self.order_plays and move.action_type == ActionType.PlayHand:
            move = replace(move, card_target=put_in_order(self.game, move.card_target,
                                                          reading=self._read()))
        discarding = move.action_type == ActionType.Discard
        hand = self._read().hand if discarding else ()
        _, terminated, truncated, _, info = self._env.step(move)
        if discarding or self._unseen:
            self._unseen = after_move(self._unseen, move.card_target if discarding else (), hand,
                                      info["game"].phase is GamePhase.SELECTING_HAND)
        t = Transition.from_step(move, terminated, truncated, info)
        earned = self.reward.points(t) if self.reward is not None else 0.0
        self._info, self._reading = info, None
        self.steps += 1
        self.points += earned
        stuck = not (terminated or truncated) and no_legal_action(info)
        row = self._row(truncated, stuck) if terminated or truncated or stuck else None
        return Step(t, earned, t.run_won, row)

    def _row(self, truncated: bool, stuck: bool) -> dict:
        info = self._info
        state = info["state"]
        won = bool(state.won)
        why = None
        if stuck:
            why = "no legal action"
        elif truncated:
            why = next((f"{name}: {info[key]}" for key, name in _CUT_KEYS if key in info),
                       "step limit")
        row = {"seed": self.seed, "won": won, "ante": final_ante(won, state.ante),
               "steps": self.steps, "cut": None if won else why}
        if self.reward is not None:
            row["points"] = self.points
        if won and self.endless:
            row["endless ante"], row["endless cut"] = int(state.ante), why
        return row
