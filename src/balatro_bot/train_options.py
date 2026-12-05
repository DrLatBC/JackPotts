"""A learning run's options: one row per ``rl.ppo train`` option, read by everything that
names one.

ppo's parser, the run settings its status and the run list show, the panel's new-run and
Resume commands, and the Train tab's fields, defaults and checks are all built from
``OPTIONS``. Standard library only: the panel imports it without torch.

Each option has two defaults. ``old`` is ppo's: what a run plays with when it never set the
option, so a run saved before the option existed shows and resumes at it. ``new`` is the
panel's: a field's starting value for a new run, or what the panel always passes for an
option it doesn't show. An option with neither ``new`` nor a field is ppo's alone.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Callable

METHODS = ["SAME SEED", "BRANCHES"]
DEVICES = ["CPU", "GPU"]
# The balatrobot mod's start endpoint accepts exactly these, and Jackdaw reads the same names.
DECKS = [
    "RED", "BLUE", "YELLOW", "GREEN", "BLACK", "MAGIC", "NEBULA", "GHOST",
    "ABANDONED", "CHECKERED", "ZODIAC", "PAINTED", "ANAGLYPH", "PLASMA", "ERRATIC",
]
STAKES = ["WHITE", "RED", "GREEN", "BLACK", "BLUE", "PURPLE", "ORANGE", "GOLD"]
# A GPU spends a fixed cost per round of play, so a same-seed run plays 4x as many games at
# once there. --seeds only sets how many play side by side, not what each update holds.
GPU_SEEDS = 128


@dataclass(frozen=True)
class Option:
    key: str
    """ppo's argument name; the flag is ``--`` and the key with dashes."""
    type: Callable = str
    """bool for a switch."""
    old: Any = None
    help: str | None = None
    required: bool = False
    choices: tuple | None = None
    """The panel's names; ppo accepts them through ``type``."""
    flag: bool = True
    """False for the method, which ppo reads from --branch-rate."""
    fit_value: bool = False
    """``fit-value`` takes it too."""
    method: str | None = None
    """Only runs of this method pass it, show it and have its field enabled."""
    label: str | None = None
    """Its name in the run settings (status, run list)."""
    show: Callable | None = None
    field: str | None = None
    """The panel's settings key."""
    new: Any = None
    gpu_new: Any = None
    """The panel's value on a GPU, when it differs."""
    title: str | None = None
    tip: str | None = None
    spin: tuple | None = None
    """(lowest, highest, increment) of the field's spinbox."""
    width: int = 5
    check: Callable[[Any], bool] | None = None
    error: str = ""
    resume_fill: bool = False
    """A saved run without it resumes at the panel's value: it changes how the run is
    watched or how fast it plays, not what it learns."""

    @property
    def flag_name(self) -> str:
        return "--" + self.key.replace("_", "-")


def _positive(v) -> bool:
    return v > 0


def _not_negative(v) -> bool:
    return v >= 0


def _share(v) -> bool:
    return 0 <= v <= 1


OPTIONS = (
    Option("run", required=True, fit_value=True, field="train_run", new="", title="RUN", width=14),
    Option("slots", int, 64, "games side by side", fit_value=True),
    Option("ticks", int, 256, "steps per game per rollout", fit_value=True),
    Option("seed", int, 0, fit_value=True),
    Option("threads", int, 4, fit_value=True, new=4, resume_fill=True),
    Option("normal_priority", bool, False, fit_value=True),
    Option("hours", float, required=True, field="train_hours", new=1.0, title="HOURS",
           spin=(0.5, 200, 0.5), check=_positive, error="Hours must be above 0.",
           tip="The run's total hours; raise it on a run that has stopped or finished, then Resume"),
    Option("start", str, "", "the copy, when there is no fitted start.pt", field="train_copy", new="b187"),
    Option("method", flag=False, old="SAME SEED", choices=tuple(METHODS), label="method",
           field="train_method", new="BRANCHES", title="METHOD", width=11,
           tip="Same seed: each game is scored against the other plays of its seed.\n"
               "Branches: single decisions are replayed on a copy of the game and the "
               "better move is learned."),
    Option("plays", int, 4, "plays of each seed, scored against each other (1: judge moves by the value)",
           method="SAME SEED", new=4),
    Option("seeds", int, 32, "seeds per update when --plays > 1", method="SAME SEED", new=32,
           gpu_new=GPU_SEEDS),
    Option("games_per_step", int, 0,
           "with --plays > 1: games behind each single optimiser step, its size set by "
           "--target-change (0: PPO passes over --seeds x --plays games)",
           method="SAME SEED", label="games per step", field="train_games", new=1024, title="GAMES",
           spin=(256, 16384, 256), width=6, check=lambda v: v >= 4 and v % 4 == 0,
           error="Games must be a multiple of 4, the plays of each seed.",
           tip="Same seed only: games per learning step, 4 plays of each seed; more gives "
               "fewer, steadier steps"),
    Option("target_change", float, 0.005,
           "how far one step may move the policy on its batch (KL estimate)",
           label="change", field="train_change", new=0.005, title="CHANGE", spin=(0.001, 0.1, 0.001),
           width=6, check=_positive, error="Change must be above 0.",
           tip="How far one learning step may move the model; bigger moves it further per "
               "update, and noisier"),
    Option("change_sample", int, 4096, "stored moves the change is measured on"),
    Option("branch_rate", float, 0.0,
           "judge moves by branches (rl.branch): the share of main-line steps a drawn move is "
           "tried at (0: same-seed or value training)", method="BRANCHES", new=0.05),
    Option("decisions_per_step", int, 2000,
           "with --branch-rate: untied decisions behind each optimiser step",
           method="BRANCHES", label="decisions", field="train_decisions", new=2000, title="DECISIONS",
           spin=(500, 500000, 500), width=7, check=lambda v: v >= 1, error="Decisions must be at least 1.",
           tip="Branches only: decided branches per learning step; more gives fewer, steadier steps"),
    Option("workers", int, 1,
           "processes play is split over, for branch runs and same-seed runs (1: in this one)",
           label="workers", field="train_workers", new=4, title="WORKERS", spin=(1, 8, 1), width=4,
           check=lambda v: 1 <= v <= 8, error="Workers is 1 to 8 play processes.",
           tip="Processes the games are played in, each on the CPU; more plays faster and leaves "
               "less of the PC free"),
    Option("worker_threads", int, 2, "torch threads per play worker", method="SAME SEED", new=1,
           resume_fill=True),
    Option("device", str.lower, "cpu",
           "where the network plays and learns (gpu: run from .venv-gpu; branch runs' play "
           "workers stay on the CPU)", choices=tuple(DEVICES), label="device", show=str.upper,
           field="train_device", new="CPU", title="DEVICE",
           tip="Where the network learns, and plays when WORKERS is 1. GPU runs from .venv-gpu"),
    Option("draws", int, 4, "with --branch-rate: draws per tried step looking for another move"),
    Option("deck", str.upper, "BLUE", choices=tuple(DECKS), label="deck", field="train_deck", new="BLUE",
           title="DECK", width=11),
    Option("stake", str.upper, "WHITE", choices=tuple(STAKES), label="stake", field="train_stake",
           new="WHITE", title="STAKE", width=8),
    Option("win_bonus", float, 8.0, "points a win adds on top of one per boss beaten",
           label="win bonus", field="train_bonus", new=0.0, title="WIN BONUS", spin=(0, 100, 1),
           check=_not_negative, error="Bonuses can't be negative.",
           tip="Points a win adds on top of 1 per boss beaten"),
    Option("endless_bonus", float, 0.0,
           "points per endless ante, a third per blind (0: games end at the win)",
           label="endless bonus", field="train_endless", new=1.0, title="ENDLESS", spin=(0, 100, 1),
           check=_not_negative, error="Bonuses can't be negative.",
           tip="Points per endless ante, a third per blind; won games play on into endless mode. "
               "0 ends games at the win"),
    Option("overkill", float, 0.0, "points per natural log of a beaten blind's score over target",
           label="overkill", field="train_overkill", new=0.01, title="OVERKILL", spin=(0, 1, 0.005),
           width=6, check=_not_negative, error="Overkill can't be negative.",
           tip="Points per natural log of a beaten blind's score over its target"),
    Option("overkill_by_ante", bool, False, "weight the overkill points by the blind's ante over 8",
           label="overkill by ante", field="train_overkill_by_ante", new=False,
           tip="Weight the overkill points by the blind's ante over 8"),
    Option("start_share", float, 0.0,
           "with --branch-rate: share of new games started from the big-starts pool "
           "(rl.starts; 0: off)", method="BRANCHES", label="start share", field="train_starts", new=0.25,
           title="STARTS", spin=(0, 1, 0.05), check=_share, error="Starts is a share from 0 to 1.",
           tip="Branches: share of new games started just before one of the best hands played "
               "so far (0: off)"),
    Option("start_pool", int, 200, "with --start-share: the big-starts pool's size",
           method="BRANCHES", label="start pool", field="train_pool", new=200, title="POOL",
           spin=(128, 5000, 50), width=6, check=lambda v: v >= 128,
           error="Pool must hold at least 128: big starts begin once it does.",
           tip="Branches: how many of the best starting points are kept"),
    Option("beta", float, 0.1, "starting drift penalty", field="train_beta", new=0.1, title="BETA",
           spin=(0, 1, 0.01), check=_not_negative, error="Beta can't be negative.",
           tip="How hard the run is pulled toward its start"),
    Option("fade", float, 0.5, "share of the run over which beta falls to 0 (0: beta held)", new=0),
    Option("passes", int, 4),
    Option("batch", int, 512),
    Option("lr", float, 1e-4),
    Option("clip", float, 0.2),
    Option("lam", float, 0.95),
    Option("value_coef", float, 0.5),
    Option("entropy_coef", float, 0.0),
    Option("max_grad", float, 0.5),
    Option("eval_every", float, 2.0, "hours between evaluations (0: end only)", new=0.5, resume_fill=True),
    Option("eval_games", int, 1000, new=1000, resume_fill=True),
    Option("final_check", int, 0,
           "at the end, the finished policy and its start on this many evaluation seeds, seed "
           "by seed (0: none)", new=5000, resume_fill=True),
)
BY_KEY = {o.key: o for o in OPTIONS}
BY_FIELD = {o.field: o for o in OPTIONS if o.field}


def old(key: str):
    """What a run that never set ``key`` plays with."""
    return BY_KEY[key].old


def add_to(parser: argparse.ArgumentParser, *, fit_value: bool = False) -> None:
    """Add the options to ppo's ``train`` parser, or with ``fit_value`` the ones
    ``fit-value`` shares."""
    for o in OPTIONS:
        if not o.flag or (fit_value and not o.fit_value):
            continue
        if o.type is bool:
            parser.add_argument(o.flag_name, action="store_true", help=o.help)
            continue
        kw = {"required": True} if o.required else {"default": o.old}
        if o.choices:
            kw["choices"] = [o.type(c) for c in o.choices]
        parser.add_argument(o.flag_name, type=o.type, help=o.help, **kw)


def method_of(args: dict) -> str:
    return "BRANCHES" if args.get("branch_rate") else "SAME SEED"


def run_settings(args: dict) -> dict:
    """A run's settings by label, from its arguments (ppo's, or the ones its state.json
    saved). An option the run never set reads as its ``old`` value; one of the other
    method's reads as None."""
    method = method_of(args)
    settings = {}
    for o in OPTIONS:
        if o.label is None:
            continue
        if o.key == "method":
            value = method
        elif o.method not in (None, method):
            value = None
        else:
            value = args.get(o.key, o.old)
            value = o.show(value) if o.show else value
        settings[o.label] = value
    return settings


def _flags(o: Option, value) -> list[str]:
    if o.type is bool:
        return [o.flag_name] if value else []
    return [o.flag_name, str(o.type(value))]


def new_run_flags(settings: dict) -> list[str]:
    """ppo ``train``'s flags for a new run from the panel's settings: each field's value
    (its ``new`` when the settings lack it), then what the panel passes on its own, for
    every run and for the run's method."""
    method = settings.get("train_method", BY_KEY["method"].new)
    gpu = settings.get("train_device", BY_KEY["device"].new) == "GPU"
    flags = []
    for o in OPTIONS:
        if not o.flag or (o.field is None and o.new is None) or o.method not in (None, method):
            continue
        if o.field:
            value = settings.get(o.field, o.new)
        else:
            value = o.gpu_new if gpu and o.gpu_new is not None else o.new
        flags += _flags(o, value)
    return flags


def resume_flags(saved: dict, hours: float | None = None) -> list[str]:
    """ppo ``train``'s flags that carry a run on from the arguments its state.json saved;
    ``hours`` is a new total. ppo reads every option from its command line again on
    --resume, so each saved one is passed back. One the run lacks plays at its ``old``
    value, unless it fills in at the panel's (``resume_fill``)."""
    args = {**saved, **({"hours": hours} if hours is not None else {})}
    flags = []
    for o in OPTIONS:
        if not o.flag:
            continue
        if o.key in args:
            flags += _flags(o, args[o.key])
        elif o.resume_fill:
            flags += _flags(o, o.new)
    return flags


def panel_defaults() -> dict:
    """The Train tab's settings before its first run."""
    return {o.field: o.new for o in OPTIONS if o.field}


def problem(settings: dict) -> str | None:
    """The first of the panel's settings an option refuses, as the panel says it."""
    for o in OPTIONS:
        if o.field is None or o.field not in settings:
            continue
        value = settings[o.field]
        if o.choices and value not in o.choices:
            return f"Pick a {o.title.lower()}."
        if o.check and not o.check(value):
            return o.error
    return None
