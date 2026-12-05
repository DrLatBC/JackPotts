# Stream launcher seam

Status: done (2026-12-05). The scripted comparison of eleven endings (119 recorded events) matched old and new exactly. `tests/test_stream_launcher.py` went from 18 patches (six into `game_server`, seven of the port check) to five in its fixture plus the clock in two timeout tests, none into `game_server`.

## Problem

`balatro_bot.stream.run` builds the live game (`game_server.LiveGame`) and starts the player (`rl.stream`) itself, so its tests reach past it: `tests/test_stream_launcher.py` patches 18 things, six of them game-server internals (the port's save folder, the graceful close, unlock-all, three install paths) and seven the port check.

Two pieces copy `jobs.py`:

- `stream.last_line` is `Job.console_tail`'s body for another file.
- The player is started with its own `Popen` into `stream.log`. `Job.spawn` is the panel's launch of a job, not a child's: it clears waiting stop requests (a Stop asked as the game opens would be lost), writes `console.log` (the launcher's own output) and starts a new process group. What they share is the core: a windowless child in the repo folder, its output in a file.

## Decisions

1. `stream.run(args, game=None, player=None)`. `game` is anything with the game server's `start(port, flags)`, `stop(proc)` and `health(port)`; by default the visible, unlocked `LiveGame` logging to the job's `game.log`. `player` is a `stream.Player` (`start(log)`, `stop(proc)`); by default `rl.stream` under `.venv-rl` from the run's options. Tests pass a fake game and a fake player.
2. `jobs.tail(path)`: the last non-blank line of a file, "" when it can't be read. `Job.console_tail` and the stream use it; `stream.last_line` goes.
3. `jobs.start(cmd, log, append=False, own_group=False)`: a windowless child in the repo folder printing into `log`. `Job.spawn` is the job folder, the cleared requests and `jobs.start` with its own process group; the player is `jobs.start` without one, as now.
4. The "overlay port taken" test holds a real socket on a port instead of patching `overlay.serve`.

## Not changing

The stream's three logs (`console.log`, `stream.log`, `game.log`), its status phases, errors and notes, exit codes, the stop timeout and the player's process flags. `tie_children` and `kill_port_processes` stay in `run` (killing the port before the claim would end another stream's game); tests still fake them, along with the job folder, the sleep and the Twitch switch.

## Proof

A script drives `stream.run` / `stream.main` through eleven endings (stop before the game opens, the game exits, the game never opens in time, a stopped player, a player that dies with and without output, the game window closed, a stop that times out, a taken overlay port, a player that fails to start, no `--follow`). It fakes only the OS edge (`subprocess.Popen` / `run`, the port check, the clock, the Windows process calls, the save folder), so the production `LiveGame` and `Player` run in both. Every process started (command, folder, flags, log file), every status written, every kill, the return code, the clock and the files left must match old and new.
