"""Control panel: settings, the tray, the Train and Stream tabs, and starting one job beside another."""

import pytest

from balatro_bot import jobs, run_folder
from balatro_bot.gui import app, settings, stream_tab, tray, widgets
from balatro_bot.gui.train_tab import TrainTab


def test_tray_clicks_and_second_launch_open_the_panel():
    import tkinter as tk

    root = tk.Tk()
    root.withdraw()
    events = []
    icon = tray.TrayIcon(on_open=lambda: events.append("open"), on_quit=lambda: events.append("quit"))
    # Messages go to this tray's own window: show_running_panel() would find a real open panel first.
    try:
        tray._user32.PostMessageW(icon.hwnd, tray.WM_TRAY, 0, 0x202)  # left click
        tray._user32.PostMessageW(icon.hwnd, tray.WM_SHOW_PANEL, 0, 0)
        for _ in range(20):
            root.update()
        assert events == ["open", "open"]
    finally:
        icon.close()
        root.destroy()


# ── Settings shared by the tabs ──

@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "LOG_DIR", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "gui_settings.json")


def test_saving_one_tabs_settings_keeps_the_others(settings_file):
    settings.save_settings({"train_run": "r7", "train_beta": 0.03})
    settings.save_settings({"stream_deck": "RED"})
    saved = settings.load_settings()
    assert (saved["stream_deck"], saved["train_run"], saved["train_beta"]) == ("RED", "r7", 0.03)


def test_unknown_saved_settings_are_dropped(settings_file):
    settings.SETTINGS_FILE.write_text('{"instances": 3, "stream_deck": "RED"}', encoding="utf-8")
    saved = settings.load_settings()
    assert "instances" not in saved and saved["stream_deck"] == "RED"


@pytest.fixture
def train_tab(settings_file, tmp_path, monkeypatch):
    """A Train tab in a hidden window, over a throwaway rl/data holding the copy b187."""
    import tkinter as tk
    from types import SimpleNamespace

    from balatro_bot import learning

    monkeypatch.setattr(learning, "RL_DATA", tmp_path / "rl")
    monkeypatch.setattr(run_folder, "ROOT", tmp_path / "rl" / "ppo")
    monkeypatch.setattr(jobs, "ROOT", tmp_path / "log")
    (tmp_path / "rl" / "models").mkdir(parents=True)
    (tmp_path / "rl" / "models" / "b187.pt").write_text("")
    root = tk.Tk()
    root.withdraw()
    tab = TrainTab(root, SimpleNamespace(_tip=lambda w, t: None, root=root, tooltip=widgets.Tooltip(root)))
    yield tab
    root.destroy()


def test_the_train_tab_has_a_field_per_panel_option_enabled_by_method(train_tab):
    from balatro_bot.train_options import BY_FIELD

    assert set(train_tab.vars) == set(BY_FIELD) - {"train_copy"} | {"train_source", "train_save"}
    assert {key for _, key in train_tab.inputs} == set(train_tab.vars)
    enabled = {}
    for method in ("BRANCHES", "SAME SEED"):
        train_tab.vars["train_method"].set(method)
        enabled[method] = {BY_FIELD[key].key for w, key in train_tab.inputs
                           if key in BY_FIELD and "disabled" not in w.state()}
    assert {"decisions_per_step", "start_share", "start_pool"} <= enabled["BRANCHES"] - enabled["SAME SEED"]
    assert enabled["SAME SEED"] - enabled["BRANCHES"] == {"games_per_step"}


def test_the_train_tab_reads_its_fields_into_a_new_runs_settings(train_tab):
    from balatro_bot import learning

    train_tab.vars["train_run"].set(" r9 ")
    train_tab.vars["train_games"].set(2048)
    settings = train_tab._settings()
    assert (settings["train_run"], settings["train_copy"], settings["train_games"]) == ("r9", "b187", 2048)
    assert settings["train_overkill"] == 0.01 and settings["train_overkill_by_ante"] is False
    cmd = learning.train_command(settings)
    assert cmd[cmd.index("--run") + 1] == "r9" and cmd[cmd.index("--start") + 1] == "b187"
    train_tab.vars["train_games"].set(6)
    with pytest.raises(ValueError, match="multiple of 4"):
        train_tab._settings()
    train_tab.vars["train_games"].set("lots")
    with pytest.raises(ValueError, match="Games must be a number"):
        train_tab._settings()


def test_the_stream_tab_notifies_only_when_a_stream_fails():
    told = []
    tab = stream_tab.StreamTab.__new__(stream_tab.StreamTab)
    tab.panel = type("P", (), {"tray": type("T", (), {"notify": lambda self, t, b: told.append(t)})()})()
    tab.status, tab.was_active = {"error": "the player exited with code 1"}, False
    for phase in ("starting", "running", "running", "stopping", "stopped", "running", "failed", "failed"):
        tab.phase = phase
        tab._notify()
    assert told == ["Stream failed"]


@pytest.mark.parametrize("starting, run, stream, asked", [
    ("learning run", "r1", "starting", ["Learning run r1", "The stream"]),
    ("stream", "r1", "running", ["Learning run r1"]),
    ("learning run", None, "idle", []),
])
def test_starting_any_job_asks_about_each_other_one_playing(starting, run, stream, asked):
    from types import SimpleNamespace

    seen = []
    panel = SimpleNamespace(train=SimpleNamespace(playing={run} if run else set()),
                            stream=SimpleNamespace(phase=stream),
                            _overlap_ok=lambda other: seen.append(other) or True)
    assert app.ControlPanel._others_ok(panel, starting)
    assert seen == asked


def test_a_no_to_any_other_job_stops_the_start():
    from types import SimpleNamespace

    seen = []
    panel = SimpleNamespace(train=SimpleNamespace(playing={"r1"}), stream=SimpleNamespace(phase="running"),
                            _overlap_ok=lambda other: seen.append(other) or False)
    assert not app.ControlPanel._others_ok(panel, "learning run")
    assert seen == ["Learning run r1"]
