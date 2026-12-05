"""Learning runs and the stream, as files and processes: what the control panel reads,
the commands it launches, and nothing that needs Tk or torch.

Learning runs are ``rl.ppo train`` (``rl/data/ppo/<run>/``). The stream is
``balatro_bot.stream``: the visible game played by a model. Both are jobs
(``balatro_bot.jobs``), which own their status, stop requests and launching.
"""

from __future__ import annotations

import time
from pathlib import Path

from balatro_bot import jobs, run_folder, train_options
from balatro_bot.eval_compare import compare
from balatro_bot.jobs import read_json
from balatro_bot.config import REPO, venv_python
from balatro_bot.run_folder import RunFolder

RL_PYTHONW = venv_python("rl", windowless=True)
# A GPU run needs the ROCm build of torch, which lives in its own environment.
GPU_PYTHONW = venv_python("gpu", windowless=True)
RL_DATA = REPO / "rl" / "data"
TRAIN_ACTIVE = jobs.LIVE
RUN_NAME_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
# A run with no status file whose log changed this recently may still be playing from
# a terminal on code older than the status file; the panel won't offer to resume it.
OUTSIDE_SECS = 600


def copies() -> list[str]:
    """The copies of the bot a run can start from."""
    return sorted(p.stem for p in (RL_DATA / "models").glob("*.pt"))


def valid_run_name(name: str) -> bool:
    return bool(name) and set(name) <= RUN_NAME_CHARS and name.strip(".") != ""


def run_taken(name: str) -> bool:
    """True when a run of this name has finished an update; train refuses to start it again."""
    return valid_run_name(name) and RunFolder.named(name).log.exists()


def run_state(name: str) -> dict | None:
    return RunFolder.named(name).state() if valid_run_name(name) else None


def resumable(name: str, hours: float | None = None) -> bool:
    """True when the run saved progress and has hours left to play: of its own total,
    or of ``hours`` when a resume gives it a new one."""
    state = run_state(name)
    if state is None or not RunFolder.named(name).latest.exists():
        return False
    total = state["args"]["hours"] if hours is None else hours
    return state["seconds"] < total * 3600


def hours_done(name: str) -> float:
    state = run_state(name)
    return state["seconds"] / 3600 if state else 0.0


# ── What a run starts from ──


def start_sources() -> list[str]:
    """What a new run can start from: each copy, then each run with an update save,
    newest first."""
    sources = model_sources()
    return ([s for s in sources if s.startswith("copy ")]
            + [s for s in sources if s.startswith("run ") and start_saves(s)])


def start_saves(source: str) -> list[str]:
    """A source's saves a run can start from. A run's ``latest`` is left out: it changes
    while that run plays, and the new run is pulled toward its start for as long as it
    plays."""
    return [c for c in checkpoints(source) if c != "latest"]


def start_arg(source: str, save: str) -> str:
    """``--start`` for a choice: a copy's name, or a save's path from the repository root."""
    if source.startswith("copy "):
        return source.split(" ", 1)[1]
    path, _ = model_choice(source, save)
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def start_choice(start: str) -> tuple[str, str]:
    """The (source, save) a ``--start`` stands for: the inverse of start_arg."""
    if not start.endswith(".pt"):
        return f"copy {start}", start
    return choice_of(start)


def train_command(settings: dict) -> list[str]:
    """A new run from the panel's settings (``train_options.new_run_flags``)."""
    return [python_for(settings.get("train_device", "CPU").lower()), "-m", "rl.ppo", "train",
            *train_options.new_run_flags(settings)]


def python_for(device: str) -> str:
    """The interpreter a run on ``device`` ("cpu" or "gpu") launches with."""
    return str(GPU_PYTHONW if device == "gpu" else RL_PYTHONW)


def resume_command(saved_args: dict, hours: float | None = None) -> list[str]:
    """The run's own train command from the args its state.json saved, plus --resume;
    ``hours`` is a new total for the run (``train_options.resume_flags``)."""
    return [python_for(saved_args.get("device", "cpu")), "-m", "rl.ppo", "train",
            *train_options.resume_flags(saved_args, hours), "--resume"]


def read_trainings() -> dict[str, dict]:
    """Every learning run's status by name (``Job.status``: a dead process reads as
    failed, a stop asked as stopping)."""
    return {job.name: status for job in jobs.learning_runs() if (status := job.status()) is not None}


def follow(statuses: dict[str, dict], current: str | None) -> str | None:
    """The run the panel shows: the current one while it plays, else the newest run that
    plays, else the current one, else the newest."""
    def newest(runs):
        return max(runs, key=lambda r: statuses[r].get("updated", 0))

    if current in statuses and statuses[current]["phase"] == "running":
        return current
    playing = [r for r, s in statuses.items() if s["phase"] == "running"]
    if playing:
        return newest(playing)
    if current in statuses or not statuses:
        return current
    return newest(statuses)


def training_summary(status: dict) -> str:
    text = (f"update {status.get('update', 0)}  ·  {status.get('hours', 0):.2f} of "
            f"{status.get('hours total', 0):g} h  ·  {status.get('games', 0):,} games")
    check, ev = status.get("check"), status.get("eval")
    if check:
        text += (f"  ·  {check['seeds']:,}-seed check {check['win rate']:.1%} wins "
                 f"({check['win gain'] * 100:+.1f} ± {check['win gain +/-'] * 100:.1f} on the start)")
    elif ev:
        text += f"  ·  eval {ev['win rate']:.1%} wins, ante {ev['mean final ante']:.2f}"
    return text


# ── The run list and its history ──


def last_eval(name: str) -> dict | None:
    return RunFolder.named(name).last_eval()


def eval_vs_start(name: str) -> dict | None:
    """The newest evaluation against update 0's (the policy the run started from) on the
    same seeds, seed by seed; None before a second evaluation."""
    folder = RunFolder.named(name)
    evals = folder.evals()
    if len(evals) < 2 or evals[0] != folder.eval_file(0):
        return None
    games, base = run_folder.games(evals[-1]), run_folder.games(evals[0])
    c = compare(games, base) if games and base else None
    return None if c is None else {"update": run_folder.update_of(evals[-1]), **c}


def last_check(name: str) -> dict | None:
    """The newest final check (``rl.ppo --final-check``): the run against its start."""
    s = RunFolder.named(name).last_check()
    return None if s is None or not s.get("vs start") else {"update": s["update"], **s["vs start"]}


def run_overview(name: str, status: dict | None, now: float | None = None) -> dict | None:
    """One row of the run list: the run's status when it has one, else what its files
    say. None for a folder that holds no run."""
    folder = RunFolder.named(name)
    if status is None and not folder.holds_run():
        return None
    state = run_state(name) or {}
    args = state.get("args", {})
    line = folder.last_line()
    activity = max((p.stat().st_mtime for p in (folder.log, folder.state_file) if p.exists()), default=0.0)
    row = {
        "run": name, "copy": args.get("start") or None, "beta": state.get("beta"),
        **(train_options.run_settings(args) if args else {}),
        "update": state.get("updates", line.get("update", 0)),
        "hours": state.get("seconds", 0.0) / 3600, "hours total": args.get("hours"),
        "games": state.get("games", line.get("games", 0)),
        **run_folder.numbers(line),
        "eval": last_eval(name), "check": last_check(name), "updated": activity,
    }
    if status is not None:
        row.update({k: v for k, v in status.items() if v is not None})
        row["updated"] = max(activity, status.get("updated", 0))
        row["phase"] = status["phase"]
        row["vs start"] = eval_vs_start(name)
        return row
    row["vs start"] = eval_vs_start(name)
    now = time.time() if now is None else now
    if args and state.get("seconds", 0) >= args.get("hours", 0) * 3600:
        row["phase"] = "finished"
    elif now - activity < OUTSIDE_SECS:
        row["phase"] = "outside"
    else:
        row["phase"] = "stopped"
    return row


def list_runs(statuses: dict[str, dict], now: float | None = None) -> list[dict]:
    """Every run, the ones playing first, then the most recently active."""
    names = set(run_folder.names()) | set(statuses)
    rows = [r for r in (run_overview(n, statuses.get(n), now) for n in names) if r is not None]
    return sorted(rows, key=lambda r: (r["phase"] not in TRAIN_ACTIVE, -r["updated"]))


class History:
    """A run's numbers by update and by evaluation, read again only when its files grow."""

    def __init__(self) -> None:
        self._key: dict[str, tuple] = {}
        self._data: dict[str, dict] = {}

    def of(self, name: str) -> dict:
        folder = RunFolder.named(name)
        evals = folder.evals()
        key = (folder.log.stat().st_size if folder.log.exists() else -1, tuple(p.name for p in evals))
        if self._key.get(name) != key:
            self._data[name] = self._read(folder, evals)
            self._key[name] = key
        return self._data[name]

    @staticmethod
    def _read(folder: RunFolder, evals: list[Path]) -> dict:
        data = {"update": [], "points per game": [], "agreement": [], "drift": [], "evals": []}
        for line in folder.lines():
            data["update"].append(line.get("update"))
            for k, v in run_folder.numbers(line).items():
                data[k].append(v)
        for path in evals:
            s = run_folder.summary(path)
            if s is not None:
                data["evals"].append(tuple(run_folder.eval_numbers(s).values()))
        return data


# ── The stream ──


def read_stream() -> tuple[dict | None, dict | None]:
    """The launcher's status (``Job.status``) and the player's game and totals."""
    job = jobs.stream()
    return job.status(), read_json(job.file("now.json"))


def model_sources() -> list[str]:
    """What the stream can play: ``run <name>`` for each run with a save, newest first,
    then ``copy <name>`` for each copy."""
    runs = sorted((f for f in map(RunFolder.named, run_folder.names()) if f.latest.exists()),
                  key=lambda f: -f.latest.stat().st_mtime)
    return [f"run {f.name}" for f in runs] + [f"copy {c}" for c in copies()]


def checkpoints(source: str) -> list[str]:
    """A run's saves: ``latest`` first (followed: read again before each game), then its
    update saves newest first. A copy has one."""
    kind, name = source.split(" ", 1)
    if kind == "copy":
        return [name]
    return ["latest"] + [p.stem for p in reversed(RunFolder.named(name).saves())]


def model_choice(source: str, checkpoint: str) -> tuple[Path, bool]:
    """The model file for a choice, and whether the stream follows it."""
    kind, name = source.split(" ", 1)
    if kind == "copy":
        return RL_DATA / "models" / f"{name}.pt", False
    return RunFolder.named(name).path / f"{checkpoint}.pt", checkpoint == "latest"


def choice_of(model: str) -> tuple[str, str]:
    """The (model, save) choice a model file stands for: the inverse of model_choice."""
    path = Path(model)
    if path.parent.name == "models":
        return f"copy {path.stem}", path.stem
    return f"run {path.parent.name}", path.stem


def stream_command(settings: dict) -> list[str]:
    path, follow = model_choice(settings["stream_source"], settings["stream_checkpoint"])
    cmd = [venv_python("bot"), "-m", "balatro_bot.stream", "--model", str(path), "--deck", settings["stream_deck"],
           "--stake", settings["stream_stake"], "--delay", str(settings["stream_delay"])]
    return cmd + (["--follow"] if follow else [])
