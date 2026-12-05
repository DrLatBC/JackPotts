"""What the control panel's Train tab shows: which learning run it follows, its form,
buttons, note, cards and tips, and the tray message when a run stops playing.

``show`` decides all of it from the run list (``learning.list_runs``), what the tab
carried from its last draw, and the form's values; the tab only draws the result. What
the rules read from disk comes through a ``Disk``. No Tk, no torch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from balatro_bot import jobs, learning, train_options
from balatro_bot.eval_compare import describe
from balatro_bot.train_options import BY_FIELD, OPTIONS

FORM_ONLY = ("train_source", "train_save")
"""The form's fields that aren't train options: what a new run starts from."""
RESUMES = ("stopped", "failed", "finished")


class Disk(Protocol):
    def taken(self, name: str) -> bool:
        """A run of this name has finished an update (``learning.run_taken``)."""

    def resumable(self, name: str, hours: float) -> bool:
        """The run saved progress and has hours left of ``hours``."""

    def start_sources(self) -> list[str]: ...

    def start_saves(self, source: str) -> list[str]: ...

    def gpu_ready(self) -> bool:
        """``.venv-gpu`` is installed."""


class LearningDisk:
    """The real run folders and environments, through ``learning``."""

    def taken(self, name: str) -> bool:
        return learning.run_taken(name)

    def resumable(self, name: str, hours: float) -> bool:
        return learning.resumable(name, hours)

    def start_sources(self) -> list[str]:
        return learning.start_sources()

    def start_saves(self, source: str) -> list[str]:
        return learning.start_saves(source)

    def gpu_ready(self) -> bool:
        return Path(learning.GPU_PYTHONW).exists()


@dataclass(frozen=True)
class TrainState:
    """What the tab carries from one draw to the next."""

    selected: str | None = None
    """The run shown; None for the new-run form."""
    pinned: bool = False
    """Picked by hand (or just launched): shown until it leaves the run list."""
    shown_run: str | None = None
    """The run whose values are in the form."""
    playing: frozenset[str] = frozenset()


@dataclass(frozen=True)
class TrainView:
    state: TrainState
    row: dict | None
    phase: str
    """The shown run's phase; "idle" on the new-run form."""
    title: str
    fields: dict
    """Values to put in the form, by settings key: the shown run's own."""
    enabled: frozenset[str]
    """The form's fields that take input, by settings key."""
    can_start: bool
    can_resume: bool
    can_stop: bool
    note: str
    cards: dict[str, str]
    """The stat cards that have a value."""
    card_notes: dict[str, tuple[str, str | None]]
    """The line under a card: text and tone ("up", "down", "flat"; None leaves the
    colour as it was)."""
    vs_start_tip: str
    endless_tip: str
    ended: list[tuple[str, str]] = field(default_factory=list)
    """Tray messages (title, body), one per run that stopped playing since the last draw."""

    @property
    def new(self) -> bool:
        return self.state.selected is None


def show(rows: list[dict], state: TrainState, form: dict, disk: Disk) -> TrainView:
    """The tab for ``rows`` (``learning.list_runs``). ``form`` holds the fields' values
    by settings key, None for a field that doesn't hold a number."""
    by_name = {r["run"]: r for r in rows}
    playing = frozenset(r["run"] for r in rows if r["phase"] in jobs.LIVE)
    ended = [_ended(r) for r in rows if r["run"] in state.playing - playing]
    selected = follow(rows, state.selected, state.pinned)
    row = by_name.get(selected) if selected is not None else None
    phase = row["phase"] if row else "idle"
    new = selected is None
    active = phase in jobs.LIVE or phase == "outside"

    fields, shown_run = {}, None
    # A run this window just launched has no settings to show until its first status.
    if not new and row is not None and (row.get("copy") or phase != "starting"):
        source, save = learning.start_choice(row.get("copy") or "")
        fields = {"train_run": row["run"], "train_source": source, "train_save": save,
                  "train_beta": row.get("beta") or 0}
        fields.update((o.field, row[o.label]) for o in OPTIONS
                      if o.label and o.field and row.get(o.label) is not None)
        # Hours follow the run while it plays; on a run that has stopped they are the
        # new total Resume gives it, so a redraw leaves what was typed.
        if active or state.shown_run != row["run"]:
            fields["train_hours"] = row.get("hours total") or 0
        shown_run = row["run"]
    form = {**form, **fields}

    method = form.get("train_method")
    enabled = {f for f in FORM_ONLY if new}
    enabled |= {o.field for o in OPTIONS if o.field and (
        (new and o.method in (None, method)) or (o.key == "hours" and not active))}
    name = (form.get("train_run") or "").strip()
    can_start = new and name_problem(name, playing, disk) is None
    hours = form.get("train_hours")
    can_resume = (not new and phase in RESUMES and selected not in playing and hours is not None
                  and disk.resumable(selected, float(hours)))
    cards, card_notes = _cards(row, phase)
    return TrainView(
        state=TrainState(selected, state.pinned, shown_run, playing), row=row, phase=phase,
        title="New run" if new else f"{phase.capitalize()}  ·  {row['run']}",
        fields=fields, enabled=frozenset(enabled), can_start=can_start, can_resume=can_resume,
        can_stop=phase == "running", note=_note(row, phase, new, name, can_resume, disk),
        cards=cards, card_notes=card_notes, vs_start_tip=_vs_start_tip(row or {}),
        endless_tip=_endless_tip(row or {}), ended=ended)


def follow(rows: list[dict], selected: str | None, pinned: bool) -> str | None:
    """The run the tab shows. A pinned choice (the new-run form included) holds while it
    is in the list. Otherwise the shown run holds while it is live; once it isn't, the tab
    moves to the newest live run, else stays, else shows the newest run."""
    by_name = {r["run"]: r for r in rows}
    if pinned and (selected is None or selected in by_name):
        return selected
    current = by_name.get(selected)
    if current is not None and current["phase"] in jobs.LIVE:
        return selected
    live = [r for r in rows if r["phase"] in jobs.LIVE]
    if live:
        return max(live, key=lambda r: r.get("updated", 0))["run"]
    if current is not None:
        return selected
    return rows[0]["run"] if rows else None


def name_problem(name: str, playing, disk: Disk) -> str | None:
    """Why a new run can't take this name, as the panel says it."""
    if not learning.valid_run_name(name):
        return "Name the run with letters, digits, - _ and . only."
    if disk.taken(name) or name in playing:
        return f"{name} already exists. Pick it in the list to resume it, or use another name."
    return None


def new_run_settings(form: dict, playing, disk: Disk) -> dict:
    """A new run's settings from the form; ValueError with the message when one is refused."""
    settings = {}
    for key, o in BY_FIELD.items():
        if key == "train_copy":
            continue
        value = form.get(key)
        if value is None:
            raise ValueError(f"{o.title.capitalize()} must be a number.")
        settings[key] = value.strip() if isinstance(value, str) else type(o.new)(value)
    problem = name_problem(settings["train_run"], playing, disk)
    if problem:
        raise ValueError(problem)
    source, save = form.get("train_source"), form.get("train_save")
    if source not in disk.start_sources() or save not in disk.start_saves(source):
        raise ValueError("Pick what the run starts from.")
    settings["train_copy"] = learning.start_arg(source, save)
    problem = train_options.problem(settings)
    if problem:
        raise ValueError(problem)
    if settings["train_device"] == "GPU" and not disk.gpu_ready():
        raise ValueError("GPU runs need .venv-gpu (docs/installation.md).")
    return settings


def mini(rows: list[dict]) -> tuple[str, str]:
    """The compact view's line: (phase, text), for the first live run."""
    row = next((r for r in rows if r["phase"] in jobs.LIVE), None)
    if row is None:
        return "idle", "No learning run playing"
    text = f"{row['run']}   u{row.get('update', 0)}   {row.get('hours', 0):.2f} / {row.get('hours total') or 0:g} h"
    if row.get("eval"):
        text += f"   eval {row['eval']['win rate']:.1%}"
    return row["phase"], text


def pct(v: float) -> str:
    return f"{v:.1%}"


def num(digits: int):
    return lambda v: f"{round(v, digits) + 0.0:.{digits}f}"  # + 0.0 turns -0.0 into 0.0


def tone(gain: float, se: float) -> str:
    """Up or down once a gain is more than two standard errors from nothing."""
    if gain > 2 * se:
        return "up"
    if gain < -2 * se:
        return "down"
    return "flat"


def _ended(row: dict) -> tuple[str, str]:
    body = row.get("error") if row["phase"] == "failed" else learning.training_summary(row)
    return f"Learning run {row['run']} {row['phase']}", body or row["phase"]


def _note(row: dict | None, phase: str, new: bool, name: str, can_resume: bool, disk: Disk) -> str:
    row = row or {}
    if new:
        if name and disk.taken(name):
            return f"{name} already exists: pick it in the list to see or resume it."
        return "Name the run, pick where it starts, then Start."
    if phase == "starting" or row.get("doing") == "starting":
        return "Loading the model…"
    if phase == "running":
        doing = {"evaluating": "Evaluating", "checking": "Checking against the start, seed by seed"}.get(
            row.get("doing"), "Playing and learning")
        return f"{doing}  ·  from {row.get('copy') or '?'}"
    if phase == "stopping":
        return "Stopping after this update; it saves first."
    if phase == "failed":
        return (row.get("error") or "Failed.") + ("  Resume carries it on." if can_resume else "")
    if phase == "outside":
        return "Its log changed in the last 10 minutes: it may still be playing from a terminal."
    if phase == "stopped":
        return (f"Stopped at update {row.get('update', 0)}. Resume carries it on." if can_resume
                else "Stopped before its first update.")
    text = f"Played its {row.get('hours total') or 0:g} h over {row.get('update', 0)} updates."
    check = row.get("check")
    if check:
        text += f"  Check at update {check['update']}: {describe(check)}."
    text += ("  Resume carries it on to the new hours." if can_resume
             else "  Raise HOURS to carry it on with Resume.")
    return text


def _cards(row: dict | None, phase: str) -> tuple[dict, dict]:
    shown = {}
    if row is not None and phase != "starting":
        shown = {"update": f"{row.get('update', 0):,}", "games": f"{row.get('games', 0):,}"}
        shown["hours"] = f"{row.get('hours', 0):.2f}"
        for key, fmt in (("points per game", num(2)), ("agreement", pct), ("drift", num(4))):
            if row.get(key) is not None:
                shown[key] = fmt(row[key])
        ev = row.get("eval")
        if ev:
            shown["eval"], shown["ante"] = pct(ev["win rate"]), f"{ev['mean final ante']:.2f}"
    row = row or {}
    check = (row.get("check") or {}) if shown else {}
    if "endless ante" in check:
        furthest = check.get("endless max")
        shown["endless"] = f"{check['endless ante']:.2f}" + (f"/{furthest}" if furthest else "")
    total = row.get("hours total") if shown else None
    notes = {"hours": (f"of {total:g}" if total else "", "flat")}
    notes["endless"] = ((f"{check['endless gain']:+.2f} vs start",
                         tone(check["endless gain"], check["endless gain +/-"]))
                        if "endless" in shown else ("", None))
    vs = row.get("vs start") if "eval" in shown else None
    # A comparison from an older evaluation than the card shows would mislabel it.
    if vs and vs["update"] != (row.get("eval") or {}).get("update"):
        vs = None
    for key, gain, se, text in (
            ("eval", "win gain", "win gain +/-", lambda g: f"{g * 100:+.1f} vs u0"),
            ("ante", "ante gain", "ante gain +/-", lambda g: f"{g:+.2f} vs u0")):
        notes[key] = (text(vs[gain]), tone(vs[gain], vs[se])) if vs else ("", None)
    return shown, notes


def _vs_start_tip(row: dict) -> str:
    c = row.get("vs start")
    if not c:
        return "Against the start once the run has a second evaluation"
    return f"Update {c['update']} against update 0 (the start): {describe(c)}"


def _endless_tip(row: dict) -> str:
    c = row.get("check") or {}
    if "endless ante" not in c:
        return ("The final check plays won games on into endless mode: the mean ante they "
                "end on / the furthest any got")
    furthest = (f"; furthest ante {c['endless max']}, the start's {c['base endless max']}"
                if "endless max" in c else "")
    return (f"Check at update {c['update']}: won games ended on ante {c['endless ante']:.2f}, "
            f"the start's on {c['base endless ante']:.2f}; {c['endless gain']:+.2f} "
            f"± {c['endless gain +/-']:.2f} on the {c['both won']:,} seeds both won{furthest}")
