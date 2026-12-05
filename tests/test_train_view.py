"""What the control panel's Train tab shows (``train_view``), from plain run rows, form
values and a fake disk: no Tk, no files."""

from dataclasses import dataclass, field

import pytest

from balatro_bot import train_options, train_view
from balatro_bot.train_view import TrainState


@dataclass
class FakeDisk:
    taken_names: set = field(default_factory=set)
    hours_played: dict = field(default_factory=dict)
    """Runs with a save, by hours played."""
    sources: dict = field(default_factory=lambda: {"copy b187": ["b187"]})
    gpu: bool = True

    def taken(self, name):
        return name in self.taken_names

    def resumable(self, name, hours):
        return name in self.hours_played and self.hours_played[name] < hours

    def start_sources(self):
        return list(self.sources)

    def start_saves(self, source):
        return self.sources.get(source, [])

    def gpu_ready(self):
        return self.gpu


def _form(**changes):
    form = {k: v for k, v in train_options.panel_defaults().items() if k != "train_copy"}
    return {**form, "train_source": "copy b187", "train_save": "b187", **changes}


def _row(run, phase, updated=1, **extra):
    row = {"run": run, "phase": phase, "updated": updated, "copy": "b187", "beta": 0.03,
           "method": "SAME SEED", "games per step": 2048, "deck": "RED", "update": 12, "hours": 1.25,
           "hours total": 2.0, "games": 12288, "points per game": 3.2, "agreement": 0.9, "drift": 0.01,
           "eval": {"update": 10, "win rate": 0.08, "mean final ante": 5.3}, "check": None, "vs start": None}
    return {**row, **extra}


def _show(rows, state=TrainState(), form=None, disk=None):
    return train_view.show(rows, state, _form() if form is None else form, disk or FakeDisk())


# ── Which run the tab follows ──

@pytest.mark.parametrize("rows, selected, pinned, followed", [
    ([], None, False, None),
    ([_row("b", "stopped", 2), _row("a", "finished", 1)], None, False, "b"),
    # A live run wins over a newer one that isn't playing.
    ([_row("b", "stopped", 2), _row("a", "starting", 1)], None, False, "a"),
    # With two live, the newest; the order of the list doesn't matter.
    ([_row("a", "running", 1), _row("b", "running", 2)], None, False, "b"),
    # The shown run holds while it is live, even when a newer one starts...
    ([_row("b", "running", 2), _row("a", "stopping", 1)], "a", False, "a"),
    # ...moves to a live run once it stops...
    ([_row("b", "running", 2), _row("a", "finished", 3)], "a", False, "b"),
    # ...and otherwise stays.
    ([_row("b", "stopped", 2), _row("a", "finished", 1)], "a", False, "a"),
    ([_row("a", "finished", 1)], "gone", False, "a"),
    # A run picked by hand holds while another plays; the new-run form holds too.
    ([_row("b", "running", 2), _row("a", "stopped", 1)], "a", True, "a"),
    ([_row("b", "running", 2)], None, True, None),
    # A picked run that leaves the list is followed again.
    ([_row("b", "stopped", 2)], "gone", True, "b"),
])
def test_follow(rows, selected, pinned, followed):
    assert train_view.follow(rows, selected, pinned) == followed
    assert _show(rows, TrainState(selected, pinned)).state.selected == followed


# ── Buttons ──

@pytest.mark.parametrize("phase, resume, stop", [
    ("starting", False, False), ("running", False, True), ("stopping", False, False),
    ("failed", True, False), ("outside", False, False), ("stopped", True, False), ("finished", True, False),
])
def test_buttons_follow_the_phase(phase, resume, stop):
    view = _show([_row("a", phase)], TrainState("a", True), disk=FakeDisk(hours_played={"a": 1.25}))
    assert (view.can_start, view.can_resume, view.can_stop) == (False, resume, stop)


def test_resume_needs_a_save_and_hours_left():
    rows, state = [_row("a", "finished")], TrainState("a", True)
    disk = FakeDisk(hours_played={"a": 2.0})
    assert not _show(rows, state, disk=disk).can_resume
    # The form shows the run's own 2 h until it has been drawn once; then typed hours hold.
    drawn = _show(rows, state, disk=disk).state
    assert _show(rows, drawn, _form(train_hours=3.0), disk).can_resume
    assert not _show(rows, drawn, _form(train_hours=None), disk).can_resume
    assert not _show(rows, drawn, _form(train_hours=3.0), FakeDisk()).can_resume


@pytest.mark.parametrize("name, taken, playing, ok", [
    ("r9", set(), set(), True), ("  r9 ", set(), set(), True), ("", set(), set(), False),
    ("bad name!", set(), set(), False), ("..", set(), set(), False), ("r1", {"r1"}, set(), False),
    ("live", set(), {"live"}, False),
])
def test_start_needs_a_free_name(name, taken, playing, ok):
    rows = [_row(r, "running") for r in playing]
    view = _show(rows, TrainState(None, True), _form(train_run=name), FakeDisk(taken_names=taken))
    assert view.can_start == ok


# ── The form ──

def test_a_chosen_run_puts_its_own_settings_in_the_form():
    view = _show([_row("a", "stopped")], TrainState("a", True))
    assert view.fields == {"train_run": "a", "train_source": "copy b187", "train_save": "b187",
                           "train_beta": 0.03, "train_method": "SAME SEED", "train_games": 2048,
                           "train_deck": "RED", "train_hours": 2.0}
    assert view.state.shown_run == "a"


def test_a_launch_before_its_first_status_leaves_the_form_alone():
    view = _show([_row("a", "starting", copy=None)], TrainState("a", True))
    assert view.fields == {} and view.state.shown_run is None
    assert view.cards == {} and view.note == "Loading the model…"


def test_hours_follow_a_live_run_but_hold_as_typed_on_a_stopped_one():
    stopped = TrainState("a", True, shown_run="a")
    assert "train_hours" not in _show([_row("a", "stopped")], stopped).fields
    assert _show([_row("a", "running")], stopped).fields["train_hours"] == 2.0


@pytest.mark.parametrize("method", ["BRANCHES", "SAME SEED"])
def test_the_new_run_form_enables_its_methods_fields(method):
    enabled = _show([], TrainState(None, True), _form(train_method=method)).enabled
    by_method = {o.field for o in train_options.OPTIONS if o.field and o.method == method}
    other = {o.field for o in train_options.OPTIONS if o.field and o.method not in (None, method)}
    assert {"train_source", "train_save", "train_run", "train_hours"} | by_method <= enabled
    assert not other & enabled


def test_only_hours_take_input_on_a_run_that_stopped():
    assert _show([_row("a", "stopped")], TrainState("a", True)).enabled == {"train_hours"}
    assert _show([_row("a", "running")], TrainState("a", True)).enabled == set()


# ── Text ──

@pytest.mark.parametrize("phase, extra, resumable, note", [
    ("running", {}, False, "Playing and learning  ·  from b187"),
    ("running", {"doing": "evaluating"}, False, "Evaluating  ·  from b187"),
    ("stopping", {}, False, "Stopping after this update; it saves first."),
    ("failed", {"error": "boom"}, True, "boom  Resume carries it on."),
    ("failed", {}, False, "Failed."),
    ("stopped", {}, True, "Stopped at update 12. Resume carries it on."),
    ("stopped", {}, False, "Stopped before its first update."),
    ("finished", {}, False, "Played its 2 h over 12 updates.  Raise HOURS to carry it on with Resume."),
])
def test_the_note(phase, extra, resumable, note):
    disk = FakeDisk(hours_played={"a": 1.0} if resumable else {})
    view = _show([_row("a", phase, **extra)], TrainState("a", True), disk=disk)
    assert view.note == note
    assert view.title == f"{phase.capitalize()}  ·  a"


def test_the_new_run_form_says_when_its_name_is_taken():
    view = _show([], TrainState(None, True), _form(train_run="r1"), FakeDisk(taken_names={"r1"}))
    assert view.title == "New run"
    assert view.note == "r1 already exists: pick it in the list to see or resume it."


def test_cards_and_their_notes():
    compare = {"seeds": 1000, "win rate": 0.1, "base win rate": 0.08, "mean final ante": 5.5,
               "base mean final ante": 5.2, "win gain": 0.02, "win gain +/-": 0.005,
               "ante gain": 0.05, "ante gain +/-": 0.05}
    endless = {"endless ante": 9.4, "base endless ante": 9.1, "endless gain": -0.3,
               "endless gain +/-": 0.1, "both won": 120, "endless max": 13, "base endless max": 12}
    row = _row("a", "finished", check={"update": 12, **compare, **endless},
               **{"vs start": {"update": 10, **compare}})
    view = _show([row], TrainState("a", True))
    assert view.cards == {"update": "12", "games": "12,288", "hours": "1.25", "points per game": "3.20",
                          "agreement": "90.0%", "drift": "0.0100", "eval": "8.0%", "ante": "5.30",
                          "endless": "9.40/13"}
    assert view.card_notes == {"hours": ("of 2", "flat"), "endless": ("-0.30 vs start", "down"),
                               "eval": ("+2.0 vs u0", "up"), "ante": ("+0.05 vs u0", "flat")}
    assert view.vs_start_tip.startswith("Update 10 against update 0 (the start): 10.00% wins")
    assert view.endless_tip.startswith("Check at update 12: won games ended on ante 9.40")
    # A comparison from an older evaluation than the card shows is left off.
    stale = _show([{**row, "vs start": {"update": 8, **compare}}], TrainState("a", True))
    assert stale.card_notes["eval"] == ("", None)


# ── Tray messages ──

def test_a_run_that_stops_playing_sends_one_message():
    state = _show([_row("a", "running", 2), _row("b", "running", 1)]).state
    rows = [_row("a", "finished", 2), _row("b", "failed", 1, error="it broke")]
    view = _show(rows, state)
    assert view.ended == [("Learning run a finished", "update 12  ·  1.25 of 2 h  ·  12,288 games  ·  "
                                                      "eval 8.0% wins, ante 5.30"),
                          ("Learning run b failed", "it broke")]
    assert _show(rows, view.state).ended == []


def test_the_compact_line_shows_the_first_live_run():
    assert train_view.mini([_row("a", "stopped")]) == ("idle", "No learning run playing")
    assert train_view.mini([_row("a", "running")]) == ("running", "a   u12   1.25 / 2 h   eval 8.0%")


# ── A new run's settings ──

def test_a_new_runs_settings_come_from_the_form():
    settings = train_view.new_run_settings(_form(train_run=" r9 "), set(), FakeDisk())
    assert (settings["train_run"], settings["train_copy"], settings["train_games"]) == ("r9", "b187", 1024)
    assert set(settings) == set(train_options.BY_FIELD)


@pytest.mark.parametrize("changes, disk, playing, message", [
    ({"train_games": None}, FakeDisk(), set(), "Games must be a number."),
    ({"train_run": "bad name!"}, FakeDisk(), set(), "Name the run with letters"),
    ({}, FakeDisk(taken_names={"r9"}), set(), "r9 already exists"),
    ({}, FakeDisk(), {"r9"}, "r9 already exists"),
    ({"train_save": "u00003"}, FakeDisk(), set(), "Pick what the run starts from."),
    ({"train_games": 6}, FakeDisk(), set(), "multiple of 4"),
    ({"train_device": "GPU"}, FakeDisk(gpu=False), set(), "GPU runs need .venv-gpu"),
])
def test_a_new_run_is_refused_with_the_reason(changes, disk, playing, message):
    with pytest.raises(ValueError, match=message.replace(".", r"\.")):
        train_view.new_run_settings(_form(**{"train_run": "r9", **changes}), playing, disk)
