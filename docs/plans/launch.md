# Launch

Status: done (2026-12-05). The scripted comparison of all three tabs (46 steps) matched the old code except the agreed changes: a batch supervisor exiting before its status shows failed with its error, Stop while the stream is opening the game shows stopping, and starting a stream keeps the picked deck and model. Full bot suite: 1106 passed.

## Problem

Between starting a job and its first status, the control panel has to show "starting" or "exited before its first status". `src/balatro_bot/gui.py` writes that rule three ways, none tested:

- `TrainTab.refresh` and `StreamTab.refresh` keep the launched `Popen` and an `early` dict: while the process runs with no status newer than the launch the job shows `starting`; once it exits without one it shows `failed` with the job's last console line.
- `ControlPanel.refresh` (the Batch tab) drops the process (`launch_batch` returns nothing), so it gives the supervisor a 60 s window instead, plus a second marker: a claimed status with no `slots` counts as still launching, which is how ending a paused batch (`--finish-paused`, launched as `stopping`) shows `stopping` over the `starting` the claim writes. A supervisor that dies before its claim (bad flag, import error, `--resume` refusing) shows `starting` for a minute, then the old status, and its error is never shown.
- The Batch tab also keeps `stop_requested` / `pause_requested` flags. `Job.status()` already shows a waiting stop or pause, but only over `running`; the flags cover `starting`, which the supervisor and the stream also honour.

Around it: the Stream tab and Batch start spell `jobs.LIVE` as `("starting", "running", "stopping")` (the stream never pauses), `learning.TRAIN_ACTIVE` is another name for `jobs.LIVE`, three phase colour maps (`PHASE_COLOURS`, `TRAIN_COLOURS`, `STREAM_COLOURS`) agree on every shared phase, and the "another job is running" question differs per tab (Batch asks about runs and the stream, Train about the batch and other runs, Stream about the batch only).

## Decisions

1. `jobs.Launch(job, proc, pending="starting")`, one method `shown()`: the job's own status once one is newer than the launch; before that `{"phase": pending, "updated": now}` while the process runs, then `{"phase": "failed", "error": <last console line or exit code>, "updated": now}` once it has exited. Fresh means `updated >= launched`. All three tabs use it; the batch keeps its process (`launch_batch` / `resume_paused_batch` return it) and the 60 s window goes. The Train tab merges the run's old status under it, as it does now, so a resumed run shows its settings at once.
2. `supervisor --finish-paused` claims the batch as `stopping`, so the panel needs no "claimed without slots" rule. The Batch tab's table and stats show a status only once it has `slots`.
3. `Job.status()` shows a waiting stop or pause over `starting` as well as `running`; the Batch tab's two flags go.
4. `jobs.LIVE` replaces the four stream tuples and `learning.TRAIN_ACTIVE`. Button-state tuples stay. One `JOB_COLOURS` replaces the three phase maps (nothing changes on screen); `STATE_COLOURS` (an instance's state) and `OUTCOME_COLOURS` (a stream game's result) stay.
5. Starting any job asks about each of the other two that is live (Train now asks about the stream, Stream about learning runs), through one `ControlPanel._others_ok(but)`.

## Visible changes

- A batch whose supervisor exits before its first status shows `failed` with its last console line at once, instead of `starting` for a minute then the old status.
- A stop or pause asked while a job is `starting` shows `stopping` / `pausing` at once (Stream: Stop during "Opening the game").
- Starting a stream no longer copies the previous stream's model, deck and stake into the inputs until the new status arrives.
- Train ↔ stream starts ask "both will be slower".

## Proof

A scripted comparison drives each tab's launch rule old and new over the same scripted timeline (fake `Popen`, status files in a temp `ROOT`): launch, still running with no status, old status present, fresh status, process exits before status, exits after status, stop and pause asked in `starting` and `running`, finish-paused. The shown phase (and error) must match at every step except the visible changes above.
