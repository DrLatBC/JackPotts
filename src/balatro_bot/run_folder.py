"""A learning run's folder (``rl/data/ppo/<run>/``): where each of its files lives and how
they are read. ``rl.ppo`` writes them; the panel, the dashboard uploader and the rl tools
read them through here. Standard library only: the panel imports it without torch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from balatro_bot.config import REPO
from balatro_bot.jobs import read_json, read_lines

ROOT = REPO / "rl" / "data" / "ppo"

EVAL_NUMBERS = ("update", "win rate", "win rate +/-", "mean final ante")


def numbers(line: dict) -> dict:
    """An update's log line by the short names its status, the run list and the charts use."""
    return {"points per game": line.get("points per finished game"),
            "agreement": line.get("agreement with copy"), "drift": line.get("drift")}


def eval_numbers(summary: dict) -> dict:
    """The numbers of an evaluation's summary that the status and the run list carry."""
    return {k: summary[k] for k in EVAL_NUMBERS}


def names() -> list[str]:
    """Every run folder's name."""
    return sorted(p.name for p in ROOT.glob("*") if p.is_dir())


def update_of(path: Path) -> int:
    """The update an ``eval_u#####``, ``check_u#####`` or ``u#####`` file belongs to."""
    return int(path.stem.rsplit("u", 1)[1])


@dataclass(frozen=True)
class RunFolder:
    path: Path

    @classmethod
    def named(cls, name: str) -> RunFolder:
        return cls(ROOT / name)

    @property
    def name(self) -> str:
        return self.path.name

    # -- paths ----------------------------------------------------------------

    @property
    def log(self) -> Path:
        """One line per update."""
        return self.path / "log.jsonl"

    @property
    def state_file(self) -> Path:
        """Progress, the run's arguments, and what a resume carries on from."""
        return self.path / "state.json"

    @property
    def decisions(self) -> Path:
        """Branch training's decision counts, one line per update."""
        return self.path / "decisions.jsonl"

    @property
    def latest(self) -> Path:
        return self.path / "latest.pt"

    @property
    def optimizer(self) -> Path:
        return self.path / "optim.pt"

    @property
    def start(self) -> Path:
        """The value-fitted start (``rl.ppo fit-value``)."""
        return self.path / "start.pt"

    @property
    def value_fit(self) -> Path:
        return self.path / "value_fit.json"

    @property
    def pool(self) -> Path:
        """The big-starts pool."""
        return self.path / "starts.json.gz"

    def save(self, update: int) -> Path:
        return self.path / f"u{update:05d}.pt"

    def eval_file(self, update: int) -> Path:
        return self.path / f"eval_u{update:05d}.json"

    def check_file(self, update: int) -> Path:
        return self.path / f"check_u{update:05d}.json"

    def packs_file(self, update: int) -> Path:
        """An evaluation's pack picks and hands played, one line per game."""
        return self.path / f"packs_u{update:05d}.jsonl.gz"

    def check_start_file(self, seeds: int) -> Path:
        """The start's games on the final check's first ``seeds`` seeds."""
        return self.path / f"check_start_{seeds}.json"

    def saves(self) -> list[Path]:
        """The update saves, oldest first."""
        return sorted(self.path.glob("u*.pt"))

    def evals(self) -> list[Path]:
        """The evaluation files, oldest first."""
        return sorted(self.path.glob("eval_u*.json"))

    def checks(self) -> list[Path]:
        """The final-check files, oldest first."""
        return sorted(self.path.glob("check_u*.json"))

    # -- reading ----------------------------------------------------------------

    def holds_run(self) -> bool:
        return self.log.exists() or self.state_file.exists()

    def state(self) -> dict | None:
        return read_json(self.state_file)

    def lines(self) -> list[dict]:
        """Every whole line of the log."""
        return read_lines(self.log)

    def last_line(self) -> dict:
        """The log's newest whole line, read from its end; {} before the first."""
        try:
            with self.log.open("rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 16384))
                lines = f.read().decode("utf-8", "replace").splitlines()
        except OSError:
            return {}
        for text in reversed(lines):
            try:
                return json.loads(text)
            except ValueError:
                continue
        return {}

    def last_eval(self) -> dict | None:
        """The newest evaluation's numbers (``eval_numbers``)."""
        evals = self.evals()
        s = summary(evals[-1]) if evals else None
        return None if s is None else eval_numbers(s)

    def last_check(self) -> dict | None:
        """The newest final check's summary."""
        checks = self.checks()
        return summary(checks[-1]) if checks else None


_SUMMARIES: dict[tuple[str, int], dict] = {}
_GAMES: dict[tuple[str, int], list] = {}


def _read_once(path: Path, part: str, cache: dict):
    """One part of an evaluation or final-check file, read again only once it changes:
    the files hold every game."""
    try:
        key = (str(path), path.stat().st_mtime_ns)
    except OSError:
        return None
    if key not in cache:
        try:
            cache[key] = json.loads(path.read_text(encoding="utf-8"))[part]
        except (OSError, ValueError, KeyError):
            return None
    return cache[key]


def summary(path: Path) -> dict | None:
    """An evaluation or final-check file's summary."""
    return _read_once(path, "summary", _SUMMARIES)


def games(path: Path) -> list | None:
    """An evaluation or final-check file's games."""
    return _read_once(path, "games", _GAMES)
