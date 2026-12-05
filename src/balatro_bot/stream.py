"""Stream launcher: the visible game on its own port, with a model playing it.

    .venv\\Scripts\\pythonw.exe -m balatro_bot.stream --model rl\\data\\ppo\\r1\\latest.pt --follow

Starts the live game visible (``game_server.LiveGame``) on STREAM_PORT, in that port's
own profile with everything unlocked, then runs ``rl.stream`` (the model player, under
.venv-rl) against it. Both children sit in this process's kill-on-exit job, so if the launcher
dies the game closes with it. The control panel's Stream tab starts this.

Serves the overlay (``balatro_bot.overlay``) for OBS on OVERLAY_PORT while it runs, and
runs the Twitch bot (``balatro_bot.twitch``) when the panel's Twitch settings have it on.

The stream is a job (``balatro_bot.jobs``, folder ``bot_log/model_stream/``): this writes
its status (phase starting / running / stopping / stopped / failed, with pids and
settings) and the player writes ``now.json`` beside it. A stop asked ends the stream:
the player stops between moves, then the game is closed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from balatro_bot import game_server, jobs, overlay, twitch
from balatro_bot.config import venv_python
from balatro_bot.game_server import GameServer

STREAM_PORT = 12340
GAME_START_TIMEOUT = 120.0
STOP_TIMEOUT = 60.0


def player_command(args) -> list[str]:
    cmd = [venv_python("rl"), "-m", "rl.stream", "--port", str(args.port), "--model", args.model,
           "--deck", args.deck, "--stake", args.stake, "--delay", str(args.delay)]
    return cmd + (["--follow"] if args.follow else [])


@dataclass(frozen=True)
class Player:
    """The model player: ``command`` run windowless, printing into the log it starts with."""

    command: list[str]

    def start(self, log: Path) -> subprocess.Popen:
        return jobs.start(self.command, log)

    def stop(self, proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)


def run(args, game: GameServer | None = None, player: Player | None = None) -> int:
    """The stream from claim to cleanup; 0 once stopped, 1 when it failed. ``game`` and
    ``player`` default to the visible, unlocked live game and ``rl.stream`` from ``args``."""
    job = jobs.stream()
    status = job.claim(model=args.model, follow=args.follow, deck=args.deck, stake=args.stake,
                       delay=args.delay, port=args.port)
    write_status = job.report
    player_log, game_log = job.file("stream.log"), job.file("game.log")
    game = game or game_server.LiveGame(visible=True, profile="unlocked", log=game_log)
    player = player or Player(player_command(args))
    job.file("now.json").unlink(missing_ok=True)
    try:
        overlay_server = overlay.serve(job.folder, args.overlay_port)
        status["overlay"] = f"http://localhost:{overlay_server.server_address[1]}/"
    except OSError as e:
        overlay_server = None
        status["overlay error"] = f"overlay port {args.overlay_port} unavailable: {e}"
    write_status(status, doing="opening the game")
    jobs.tie_children()
    jobs.kill_port_processes([args.port])
    game_proc = game.start(args.port, subprocess.CREATE_NO_WINDOW)
    player_proc = None
    chat_bot = None
    try:
        if twitch.enabled():
            chat_bot = twitch.start(job.folder)
        deadline = time.time() + GAME_START_TIMEOUT
        while not game.health(args.port):
            if game_proc.poll() is not None or time.time() > deadline or job.asked("stop"):
                why = ("stopped before the game opened" if job.asked("stop")
                       else jobs.tail(game_log) or "the game did not open")
                write_status(status, phase="stopped" if job.asked("stop") else "failed", doing="", error=why)
                return 1
            time.sleep(1.0)
        player_proc = player.start(player_log)
        write_status(status, phase="running", doing="", game_pid=game_proc.pid, player_pid=player_proc.pid)
        stop_seen = 0.0
        while True:
            if player_proc.poll() is not None:
                if job.asked("stop"):
                    write_status(status, phase="stopped")
                    return 0
                write_status(status, phase="failed", error=jobs.tail(player_log) or
                             f"the player exited with code {player_proc.returncode}")
                return 1
            if game_proc.poll() is not None:
                write_status(status, phase="stopped", note="the game window was closed")
                return 0
            if job.asked("stop") and not stop_seen:
                stop_seen = time.time()
                write_status(status, phase="stopping")
            if stop_seen and time.time() - stop_seen > STOP_TIMEOUT:
                write_status(status, phase="stopped", note="the player was ended after the stop timed out")
                return 0
            time.sleep(1.0)
    finally:
        if player_proc is not None:
            player.stop(player_proc)
        game.stop(game_proc)
        if chat_bot is not None:
            thread, stop = chat_bot
            stop.set()
            thread.join(timeout=5)
        job.clear()
        if overlay_server is not None:
            overlay_server.shutdown()
            overlay_server.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--follow", action="store_true", help="read the model again before each game")
    ap.add_argument("--deck", default="BLUE")
    ap.add_argument("--stake", default="WHITE")
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--port", type=int, default=STREAM_PORT)
    ap.add_argument("--overlay-port", type=int, default=overlay.OVERLAY_PORT)
    args = ap.parse_args()
    try:
        return run(args)
    except Exception as e:  # the panel reads the reason from the status file
        jobs.stream().fail(f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    sys.exit(main())
