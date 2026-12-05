"""The stream launcher with a stand-in game and player: how each way a stream ends is reported."""

import json
import socket
import urllib.request
from argparse import Namespace

import pytest

from balatro_bot import jobs, stream


class FakeProc:
    """A process that runs ``each_poll`` whenever it is polled and exits after ``polls``
    polls (never, with None)."""

    def __init__(self, polls=None, code=0, each_poll=None):
        self.polls, self.returncode, self.pid = polls, None, 4242
        self.code, self.each_poll = code, each_poll

    def poll(self):
        if self.each_poll:
            self.each_poll()
        if self.polls is not None:
            self.polls -= 1
            if self.polls <= 0:
                self.returncode = self.code
        return self.returncode


class FakeGame:
    """The game server: ``proc`` printing ``output`` into the stream's game log, up once
    ``up(port)`` says so."""

    def __init__(self, proc, up=lambda port: True, output=""):
        self.proc, self.up, self.output = proc, up, output
        self.stopped = False

    def start(self, port, creationflags=0):
        jobs.stream().file("game.log").write_text(self.output)
        return self.proc

    def stop(self, proc):
        self.stopped = True

    def health(self, port):
        return self.up(port)


class FakePlayer:
    """The model player: ``proc`` printing ``output`` into the log it starts with."""

    def __init__(self, proc, output=""):
        self.proc, self.output = proc, output
        self.log = None
        self.stopped = False

    def start(self, log):
        self.log = log
        log.write_text(self.output)
        return self.proc

    def stop(self, proc):
        self.stopped = True


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """The stream's job folder in tmp_path; the process-wide Windows calls, the wait
    between checks and the chat bot switched off."""
    monkeypatch.setattr(jobs, "ROOT", tmp_path)
    monkeypatch.setattr(stream.jobs, "tie_children", lambda: True)
    monkeypatch.setattr(stream.jobs, "kill_port_processes", lambda ports: 0)
    monkeypatch.setattr(stream.time, "sleep", lambda s: None)
    monkeypatch.setattr(stream.twitch, "enabled", lambda: False)
    return jobs.stream().folder


def stream_args(**changes):
    return Namespace(**{"model": "rl/data/ppo/r1/latest.pt", "follow": True, "deck": "BLUE", "stake": "WHITE",
                        "delay": 1.5, "port": 12340, "overlay_port": 0, **changes})


def status(folder):
    return json.loads((folder / "status.json").read_text())


def stop(folder):
    return lambda: (folder / "stop").touch()


def test_player_command_runs_rl_stream_under_the_rl_venv():
    args = Namespace(model="m.pt", follow=True, deck="RED", stake="GOLD", delay=0.5, port=12340)
    cmd = stream.player_command(args)
    assert ".venv-rl" in cmd[0] and cmd[1:3] == ["-m", "rl.stream"]
    assert cmd[cmd.index("--port") + 1] == "12340" and cmd[-1] == "--follow"
    assert "--follow" not in stream.player_command(Namespace(**{**vars(args), "follow": False}))


def test_the_player_starts_through_jobs_start_and_is_killed_only_while_running(monkeypatch, tmp_path):
    started, killed = [], []
    monkeypatch.setattr(stream.jobs, "start", lambda cmd, log: started.append((cmd, log)) or "proc")
    monkeypatch.setattr(stream.subprocess, "run", lambda cmd, **kw: killed.append(cmd))
    player = stream.Player(["python", "-m", "rl.stream"])
    assert player.start(tmp_path / "stream.log") == "proc"
    assert started == [(["python", "-m", "rl.stream"], tmp_path / "stream.log")]
    player.stop(FakeProc(polls=1))
    running = FakeProc()
    player.stop(running)
    assert killed == [["taskkill", "/F", "/T", "/PID", "4242"]]


def test_a_stop_before_the_game_opens(folder):
    game = FakeGame(FakeProc(), up=lambda port: stop(folder)())
    player = FakePlayer(FakeProc())
    assert stream.run(stream_args(), game, player) == 1
    assert status(folder)["phase"] == "stopped"
    assert player.log is None and game.stopped


def test_a_game_that_never_opens_fails_with_its_last_line(folder):
    game = FakeGame(FakeProc(polls=1, code=1), up=lambda port: False, output="starting\nLovely: could not inject\n")
    assert stream.run(stream_args(), game, FakePlayer(FakeProc())) == 1
    assert status(folder)["phase"] == "failed"
    assert status(folder)["error"] == "Lovely: could not inject"


def test_a_game_that_is_not_up_in_time_fails(folder, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(stream.time, "time", lambda: clock[0])
    monkeypatch.setattr(stream.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    assert stream.run(stream_args(), FakeGame(FakeProc(), up=lambda port: False), FakePlayer(FakeProc())) == 1
    assert status(folder)["error"] == "the game did not open"
    assert clock[0] == stream.GAME_START_TIMEOUT + 1


def test_a_stopped_player_ends_the_stream_as_stopped(folder):
    game, player = FakeGame(FakeProc()), FakePlayer(FakeProc(polls=3, each_poll=stop(folder)))
    assert stream.run(stream_args(), game, player) == 0
    assert status(folder)["phase"] == "stopped"
    assert not (folder / "stop").exists()
    assert player.log == folder / "stream.log" and player.stopped and game.stopped


def test_a_player_that_dies_fails_the_stream_with_its_last_line(folder):
    player = FakePlayer(FakeProc(polls=2, code=1), output="Traceback\nSystemExit: 3 games in a row ended in an error\n")
    assert stream.run(stream_args(), FakeGame(FakeProc()), player) == 1
    s = status(folder)
    assert s["phase"] == "failed" and s["error"].startswith("SystemExit: 3 games")


def test_a_player_that_dies_silently_fails_with_its_exit_code(folder):
    assert stream.run(stream_args(), FakeGame(FakeProc()), FakePlayer(FakeProc(polls=2, code=2))) == 1
    assert status(folder)["error"] == "the player exited with code 2"


def test_closing_the_game_window_stops_the_stream(folder):
    assert stream.run(stream_args(), FakeGame(FakeProc(polls=4)), FakePlayer(FakeProc())) == 0
    s = status(folder)
    assert s["phase"] == "stopped" and s["note"] == "the game window was closed"


def test_a_player_that_ignores_the_stop_is_ended_after_the_timeout(folder, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(stream.time, "time", lambda: clock[0])
    monkeypatch.setattr(stream.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    player = FakePlayer(FakeProc(each_poll=stop(folder)))
    assert stream.run(stream_args(), FakeGame(FakeProc()), player) == 0
    s = status(folder)
    assert s["phase"] == "stopped" and s["note"] == "the player was ended after the stop timed out"
    assert player.stopped


def test_the_overlay_is_served_while_the_stream_runs(folder):
    seen = {}

    def check():
        url = status(folder).get("overlay")
        if url and "page" not in seen:
            with urllib.request.urlopen(url, timeout=5) as r:
                seen["page"] = r.status
            stop(folder)()

    assert stream.run(stream_args(), FakeGame(FakeProc()), FakePlayer(FakeProc(polls=5, each_poll=check))) == 0
    assert seen["page"] == 200
    with pytest.raises(OSError):
        urllib.request.urlopen(status(folder)["overlay"], timeout=2)


def test_a_taken_overlay_port_leaves_the_stream_running(folder):
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        held.listen()
        args = stream_args(overlay_port=held.getsockname()[1])
        player = FakePlayer(FakeProc(polls=3, each_poll=stop(folder)))
        assert stream.run(args, FakeGame(FakeProc()), player) == 0
    s = status(folder)
    assert s["phase"] == "stopped" and "overlay" not in s
    assert f"overlay port {args.overlay_port} unavailable" in s["overlay error"]
