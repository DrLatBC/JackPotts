"""Control panel: supervisor command, status reading, supervisor status snapshot."""

import json
import os

import pytest

from balatro_bot import gui, jobs, run_folder, supervisor
from balatro_bot.game_server import Jackdaw
from balatro_bot.instance_report import Reporter, batch_files


@pytest.fixture
def status_file(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "ROOT", tmp_path)
    path = jobs.batch().file("status.json")
    path.parent.mkdir(parents=True)
    return path


def test_command_without_exploration():
    cmd = gui.supervisor_command({**gui.DEFAULTS, "explore_instances": 0, "deck": "RED"})
    assert cmd[1:] == ["-m", "balatro_bot.supervisor", "-n", "6", "--games", "2000",
                       "--deck", "RED", "--stake", "WHITE"]


def test_command_with_exploration():
    cmd = gui.supervisor_command(gui.DEFAULTS)
    assert cmd[-4:] == ["--explore-instances", "2", "--explore-rate", "0.15"]


def test_simulator_toggle_adds_sim_flag():
    assert "--sim" not in gui.supervisor_command(gui.DEFAULTS)
    assert gui.supervisor_command({**gui.DEFAULTS, "sim": True})[-1] == "--sim"


def test_status_of_a_live_supervisor_is_read(status_file):
    status_file.write_text(json.dumps({"phase": "running", "pid": os.getpid()}))
    assert gui.read_status()["phase"] == "running"


@pytest.mark.parametrize("payload", [
    {"phase": "stopped", "pid": os.getpid()},
    {"phase": "running", "pid": 999999999},
])
def test_finished_or_dead_supervisor_reads_as_none(status_file, payload):
    status_file.write_text(json.dumps(payload))
    assert gui.read_status() is None


def test_dead_supervisor_reads_as_a_failed_batch(status_file):
    status_file.write_text(json.dumps({"phase": "running", "pid": 999999999, "session": 9}))
    assert gui.read_status_file()["phase"] == "failed"


def test_missing_or_garbled_status_reads_as_none(status_file):
    assert gui.read_status() is None
    status_file.write_text("{not json")
    assert gui.read_status() is None


def test_supervisor_status_snapshot_marks_exploring_slots(status_file, tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor, "LOG_DIR", tmp_path)
    sup = supervisor.Supervisor(n=3, games=10, decks=["BLUE"], stake="WHITE", seed=None,
                                explore_instances=1, explore_rate=0.15)
    sup._write_status(sup._status("running"))
    written = json.loads(status_file.read_text())
    assert written["phase"] == "running"
    assert written["pid"] == os.getpid()
    assert [s["explore_rate"] for s in written["slots"]] == [0.15, 0.0, 0.0]
    assert written["total_expected"] == 30


NETSTAT = """
Active Connections

  Proto  Local Address          Foreign Address        State           PID
  TCP    127.0.0.1:12346        0.0.0.0:0              LISTENING       4120
  TCP    127.0.0.1:12346        127.0.0.1:50211        ESTABLISHED     4120
  TCP    0.0.0.0:135            0.0.0.0:0              LISTENING       1032
  TCP    127.0.0.1:50300        127.0.0.1:12347        TIME_WAIT       0
  TCP    [::]:445               [::]:0                 LISTENING       4
"""


def test_listening_ports_reads_only_listeners():
    assert gui.listening_ports(NETSTAT) == {12346, 135, 445}


def test_ports_in_use_never_connects(monkeypatch):
    import socket
    monkeypatch.setattr(socket, "create_connection",
                        lambda *a, **k: pytest.fail("ports_in_use must not connect to game ports"))
    monkeypatch.setattr(gui.subprocess, "run",
                        lambda *a, **k: type("R", (), {"stdout": NETSTAT})())
    assert gui.ports_in_use() is True


@pytest.fixture
def sup(status_file, tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor, "LOG_DIR", tmp_path)
    (tmp_path / str(supervisor.BASE_PORT)).mkdir()
    return supervisor.Supervisor(n=1, games=10, decks=["BLUE"], stake="WHITE", seed=None,
                                 explore_instances=1, explore_rate=0.15)


def test_instance_speed_is_games_per_minute_over_the_last_minute(sup):
    slot = sup.slots[0]
    assert slot.games_per_minute(1000.0, 0) is None
    assert slot.games_per_minute(1005.0, 5) is None
    assert slot.games_per_minute(1010.0, 10) == 60.0
    # A slow stretch moves the rate as the fast readings age out of the window.
    assert slot.games_per_minute(1040.0, 20) == 30.0
    assert slot.games_per_minute(1100.0, 21) == 1.0


def test_only_a_running_instance_reports_a_speed(sup):
    slot = sup.slots[0]
    slot.state = "running"
    slot.rate_samples.append((0.0, 0))
    assert sup._status("running")["slots"][0]["games_per_min"] is not None
    slot.state = "done"
    assert sup._status("running")["slots"][0]["games_per_min"] is None
    assert not slot.rate_samples


def test_rate_format_keeps_slow_batches_readable():
    assert (gui._fmt_rate(62.4), gui._fmt_rate(10.0), gui._fmt_rate(0.5)) == ("62", "10", "0.5")


def test_bot_switches_rate_from_the_file_before_a_game(tmp_path, monkeypatch):
    from balatro_bot import cli
    from balatro_bot.domain.policy import exploration
    monkeypatch.setattr(exploration, "_explorer", exploration.Explorer(0.15))
    path = tmp_path / "explore_rate.txt"
    cli.apply_explore_file(path)
    assert exploration.explorer().rate == 0.15
    for bad in ("garbage", "1.5"):
        path.write_text(bad)
        cli.apply_explore_file(path)
        assert exploration.explorer().rate == 0.15
    path.write_text("0.0")
    cli.apply_explore_file(path)
    assert exploration.explorer().rate == 0.0


def test_panel_notifies_once_when_its_batch_ends(monkeypatch):
    sent = []
    final = {"phase": "stopped", "session": 178, "completed": 120, "total_expected": 120, "wins": 6}
    tray = type("T", (), {"notify": lambda self, title, msg: sent.append((title, msg))})()
    panel = type("P", (), {"watched_session": None, "tray": tray})()
    watch = gui.ControlPanel._watch_for_finish

    watch(panel, None, final)
    assert not sent
    watch(panel, {"session": 178}, None)
    watch(panel, None, final)
    watch(panel, None, final)
    assert sent == [("Batch #178 ended", "120 / 120 games  ·  6 wins  5.0%")]

    watch(panel, {"session": 178}, None)
    watch(panel, None, {**final, "phase": "paused", "resume": {}})
    assert sent[-1][0] == "Batch #178 paused"

    watch(panel, {"session": 178}, None)
    watch(panel, None, {**final, "phase": "failed"})
    assert sent[-1][0] == "Batch #178 failed"


def test_tray_clicks_and_second_launch_open_the_panel():
    import tkinter as tk

    root = tk.Tk()
    root.withdraw()
    events = []
    tray = gui.TrayIcon(on_open=lambda: events.append("open"), on_quit=lambda: events.append("quit"))
    # Messages go to this tray's own window: show_running_panel() would find a real open panel first.
    try:
        gui._user32.PostMessageW(tray.hwnd, gui.WM_TRAY, 0, 0x202)  # left click
        gui._user32.PostMessageW(tray.hwnd, gui.WM_SHOW_PANEL, 0, 0)
        for _ in range(20):
            root.update()
        assert events == ["open", "open"]
    finally:
        tray.close()
        root.destroy()


def test_batch_children_run_below_normal_priority_but_stream_does_not(sup):
    import subprocess

    assert sup._child_flags() & subprocess.BELOW_NORMAL_PRIORITY_CLASS
    assert sup._child_flags() & subprocess.CREATE_NO_WINDOW
    sup.stream = True
    assert not sup._child_flags() & subprocess.BELOW_NORMAL_PRIORITY_CLASS


@pytest.fixture
def no_launch(tmp_path, monkeypatch):
    """Point the panel's files at tmp_path and record supervisor launches instead of running them."""
    launches = []
    monkeypatch.setattr(jobs, "ROOT", tmp_path)
    monkeypatch.setattr(gui, "SETTINGS_FILE", tmp_path / "gui_settings.json")
    monkeypatch.setattr(jobs.subprocess, "Popen", lambda cmd, **kw: launches.append((cmd, kw)))
    return launches


def test_launched_batch_has_no_window(no_launch):
    gui.launch_batch({**gui.DEFAULTS, "sim": True})
    cmd, kw = no_launch[0]
    assert kw["creationflags"] & gui.subprocess.CREATE_NO_WINDOW
    assert cmd[-1] == "--sim"


def test_start_saved_batch_uses_saved_settings(no_launch, monkeypatch):
    monkeypatch.setattr(gui, "read_status", lambda: None)
    monkeypatch.setattr(gui, "ports_in_use", lambda: False)
    gui.SETTINGS_FILE.write_text(json.dumps({**gui.DEFAULTS, "instances": 3}))
    assert gui.start_saved_batch()
    assert no_launch[0][0][no_launch[0][0].index("-n") + 1] == "3"


@pytest.mark.parametrize("status, busy", [({"phase": "running"}, False), (None, True)])
def test_start_saved_batch_leaves_a_running_batch_alone(no_launch, monkeypatch, status, busy):
    monkeypatch.setattr(gui, "read_status", lambda: status)
    monkeypatch.setattr(gui, "ports_in_use", lambda: busy)
    assert not gui.start_saved_batch()
    assert no_launch == []


def test_start_saved_batch_leaves_a_paused_batch_alone(no_launch, monkeypatch):
    monkeypatch.setattr(gui, "read_status", lambda: None)
    monkeypatch.setattr(gui, "ports_in_use", lambda: False)
    jobs.batch().report({"phase": "paused", "resume": {}})
    assert not gui.start_saved_batch()
    assert no_launch == []


@pytest.fixture
def sup_files(sup, tmp_path, monkeypatch):
    """A supervisor whose pause, stop and command files live in tmp_path and whose games never launch."""
    monkeypatch.setattr(supervisor, "WINS_DIR", tmp_path / "wins")
    monkeypatch.setattr(supervisor.jobs, "kill_port_processes", lambda ports: 0)
    monkeypatch.setattr(supervisor.Supervisor, "start_slot", lambda self, slot: setattr(slot, "state", "running"))
    return sup


def _finish_games(sup, slot, n):
    report = Reporter(batch_files(slot.port, sup.session_num, supervisor.LOG_DIR).report)
    for _ in range(n):
        report.game_finished(False, "S", 2)
    report.close()


def test_panel_adds_and_removes_instances_mid_batch(sup_files, tmp_path):
    sup = sup_files
    first = sup.slots[0]
    gui.send_command({"op": "add", "deck": "RED", "stake": "GOLD"})
    sup.apply_commands()
    added = sup.slots[1]
    assert (added.port, added.deck, added.stake, added.state) == (first.port + 1, "RED", "GOLD", "running")
    assert added.name != first.name

    _finish_games(sup, added, 3)
    gui.send_command({"op": "remove", "port": added.port})
    sup.apply_commands()
    status = sup._status("running")
    assert status["slots"][1]["state"] == "removed"
    # The removed slot's share of the batch ends at the 3 games it played.
    assert status["total_expected"] == 10 + 3
    assert jobs.batch().take() == []


def test_paused_batch_resumes_with_its_counts(sup_files, tmp_path):
    sup = sup_files
    sup.session_num, sup.dashboard_batch_id = 42, 7
    sup.session_start = 1000.0
    sup.slots[0].state = "running"
    sup.add_slot("RED", "GOLD")
    sup.remove_slot(sup.slots[1].port)
    sup.paused = True
    sup.shutdown()
    saved = jobs.batch().status()
    assert saved["phase"] == "paused" and gui.paused_status(saved)

    resumed = supervisor.Supervisor.from_pause_state(saved["resume"], server=None)
    assert (resumed.session_num, resumed.dashboard_batch_id) == (42, 7)
    assert [(s.port, s.deck, s.stake, s.state) for s in resumed.slots] == [
        (sup.slots[0].port, "BLUE", "WHITE", "stopped"), (sup.slots[1].port, "RED", "GOLD", "removed")]
    assert resumed.slots[0].explore_rate == 0.15
    assert [s.port for s in resumed.live_slots()] == [sup.slots[0].port]

    # Each slot's instance report carries its count across the pause.
    _finish_games(sup, sup.slots[0], 4)
    resumed.setup()
    assert resumed._remaining_games(resumed.slots[0]) == 6


def test_a_paused_simulator_batch_resumes_on_the_simulator():
    sim = supervisor.Supervisor(1, 1, ["BLUE"], "WHITE", None, server=Jackdaw(python="jackdaw-python"))
    saved = sim.pause_state()
    assert saved["sim"] is True
    resumed = supervisor.Supervisor.from_pause_state(saved, server=sim.server)
    assert isinstance(resumed.server, Jackdaw) and resumed.bot_python == sim.server.bot_python()
    assert supervisor.Supervisor(1, 1, ["BLUE"], "WHITE", None).pause_state()["sim"] is False


# ── Settings shared by the tabs ──

@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "LOG_DIR", tmp_path)
    monkeypatch.setattr(gui, "SETTINGS_FILE", tmp_path / "gui_settings.json")


def test_saving_batch_settings_keeps_the_training_fields(settings_file):
    gui.save_settings({"train_run": "r7", "train_beta": 0.03})
    batch_only = {k: v for k, v in gui.DEFAULTS.items() if not k.startswith("train_")}
    gui.save_settings({**batch_only, "instances": 3})
    saved = gui.load_settings()
    assert (saved["instances"], saved["train_run"], saved["train_beta"]) == (3, "r7", 0.03)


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
    tab = gui.TrainTab(root, SimpleNamespace(_tip=lambda w, t: None, root=root, tooltip=gui.Tooltip(root)))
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


def test_batch_active_sees_a_terminal_batch(monkeypatch):
    monkeypatch.setattr(gui, "read_status", lambda: None)
    monkeypatch.setattr(gui, "ports_in_use", lambda: True)
    assert gui.batch_active()
    monkeypatch.setattr(gui, "ports_in_use", lambda: False)
    assert not gui.batch_active()


def test_the_stream_tab_notifies_only_when_a_stream_fails():
    told = []
    tab = gui.StreamTab.__new__(gui.StreamTab)
    tab.panel = type("P", (), {"tray": type("T", (), {"notify": lambda self, t, b: told.append(t)})()})()
    tab.status, tab.was_active = {"error": "the player exited with code 1"}, False
    for phase in ("starting", "running", "running", "stopping", "stopped", "running", "failed", "failed"):
        tab.phase = phase
        tab._notify()
    assert told == ["Stream failed"]


@pytest.mark.parametrize("finished, phase", [(True, "finished"), (False, "stopped")])
def test_a_batch_that_played_every_game_ends_finished(sup_files, finished, phase):
    sup = sup_files
    jobs.batch().ask("stop")
    sup.finished = finished
    sup.shutdown()
    assert jobs.batch().status()["phase"] == phase
    assert not jobs.batch().asked("stop")


def test_the_panel_stops_and_pauses_through_the_batch_requests(sup_files):
    jobs.batch().report({"phase": "running"})
    jobs.batch().ask("pause")
    assert gui.read_status()["phase"] == "pausing"


class _Widget:
    """Any panel widget the batch tab's refresh touches, recording nothing."""

    def __getattr__(self, name):
        return self

    def __call__(self, *args, **kwargs):
        return self


class _Proc:
    def __init__(self, code=None):
        self.returncode = code

    def poll(self):
        return self.returncode


@pytest.fixture
def batch_tab(status_file, monkeypatch):
    """The Batch tab's refresh on a panel without a window: what it shows lands in ``seen``."""
    from types import SimpleNamespace

    monkeypatch.setattr(gui, "ports_in_use", lambda *a, **k: False)
    cp = object.__new__(gui.ControlPanel)
    for name in ("start_btn", "pause_btn", "stop_btn", "add_btn", "table", "feed", "train", "stream"):
        setattr(cp, name, _Widget())
    cp.add_inputs, cp.launch, cp.watched_session = [], None, None
    cp._sync_inputs = lambda: None
    cp._fill_stats = lambda shown: None
    cp.seen = {}
    cp._fill_header = lambda phase, shown: cp.seen.update(phase=phase)
    cp.footer = SimpleNamespace(set=lambda text: cp.seen.update(footer=text))
    cp.tray = SimpleNamespace(notify=lambda title, body: None)
    return cp


def test_a_supervisor_that_exits_before_its_status_shows_failed(batch_tab):
    jobs.batch().file("console.log").write_text("supervisor: error: argument -n: invalid int value\n")
    batch_tab.launch = jobs.Launch(jobs.batch(), _Proc(2))
    batch_tab.refresh(reschedule=False)
    assert batch_tab.seen == {"phase": "failed",
                              "footer": "Batch failed: supervisor: error: argument -n: invalid int value"}


def test_a_resume_that_exits_before_its_status_leaves_the_batch_paused(batch_tab):
    batch_tab.launch = jobs.Launch(jobs.batch(), _Proc())
    jobs.batch().report({"phase": "paused", "resume": {}, "session": 4})
    batch_tab.launch.at += 1
    batch_tab.launch.proc.returncode = 1
    batch_tab.refresh(reschedule=False)
    assert batch_tab.seen["phase"] == "paused"


@pytest.mark.parametrize("pending", ["starting", "stopping"])
def test_a_claimed_supervisor_shows_its_phase_before_its_first_snapshot(batch_tab, pending):
    batch_tab.launch = jobs.Launch(jobs.batch(), _Proc(), pending)
    batch_tab.refresh(reschedule=False)
    assert batch_tab.seen["phase"] == pending
    jobs.batch().claim(phase=pending)
    batch_tab.refresh(reschedule=False)
    assert batch_tab.seen["phase"] == pending


@pytest.mark.parametrize("starting, batch, run, stream, asked", [
    ("batch", False, "r1", "running", ["Learning run r1", "The stream"]),
    ("learning run", True, "r1", "starting", ["A bot batch", "Learning run r1", "The stream"]),
    ("stream", True, None, "running", ["A bot batch"]),
    ("stream", False, "r1", "idle", ["Learning run r1"]),
    ("learning run", False, None, "idle", []),
])
def test_starting_any_job_asks_about_each_other_one_playing(monkeypatch, starting, batch, run, stream, asked):
    from types import SimpleNamespace

    monkeypatch.setattr(gui, "batch_active", lambda: batch)
    seen = []
    panel = SimpleNamespace(train=SimpleNamespace(playing={run} if run else set()),
                            stream=SimpleNamespace(phase=stream),
                            _overlap_ok=lambda other: seen.append(other) or True)
    assert gui.ControlPanel._others_ok(panel, starting)
    assert seen == asked


def test_a_no_to_any_other_job_stops_the_start(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(gui, "batch_active", lambda: True)
    seen = []
    panel = SimpleNamespace(train=SimpleNamespace(playing={"r1"}), stream=SimpleNamespace(phase="running"),
                            _overlap_ok=lambda other: seen.append(other) or other != "A bot batch")
    assert not gui.ControlPanel._others_ok(panel, "stream")
    assert seen == ["A bot batch"]
