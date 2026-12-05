"""rl.ppo's side of the control panel: per-run status, stop requests and the guard
against two processes playing one run."""

from __future__ import annotations

import json
import os
from argparse import Namespace

import pytest

from rl import ppo
from balatro_bot import jobs, run_folder
from balatro_bot.run_folder import RunFolder


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "ROOT", tmp_path)
    monkeypatch.setattr(run_folder, "ROOT", tmp_path / "ppo")
    return tmp_path


def written(run):
    return json.loads(jobs.learning_run(run).file("status.json").read_text())


def put_status(run, **fields):
    path = jobs.learning_run(run).file("status.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run": run, **fields}))


STATE = {"updates": 7, "seconds": 1800.0, "games": 7168, "beta": 0.1}
LINE = {"points per finished game": 3.04, "agreement with copy": 0.968, "drift": 0.0032, "won": 26}
SUMMARY = {"games": 1000, "wins": 49, "win rate": 0.049, "win rate +/-": 0.0068,
           "mean final ante": 4.02, "past ante 1": 0.929, "seconds": 49.7, "update": 6, "hours": 0.4}
DEAD_PID = 999999999


def test_status_carries_progress_latest_numbers_and_the_eval(files):
    status = {"run": "r1", "phase": "running"}
    ppo.report(status, **ppo.progress(STATE, Namespace(hours=1.0)), **run_folder.numbers(LINE),
               eval=run_folder.eval_numbers(SUMMARY))
    w = written("r1")
    assert w["pid"] == os.getpid() and w["updated"] > 0
    assert (w["update"], w["hours"], w["hours total"], w["games"]) == (7, 0.5, 1.0, 7168)
    assert (w["points per game"], w["agreement"], w["drift"]) == (3.04, 0.968, 0.0032)
    assert w["eval"] == {"update": 6, "win rate": 0.049, "win rate +/-": 0.0068, "mean final ante": 4.02}


def test_each_run_writes_its_own_file(files):
    ppo.report({"run": "a", "phase": "running"})
    ppo.report({"run": "b", "phase": "stopped"})
    assert (written("a")["phase"], written("b")["phase"]) == ("running", "stopped")


def test_report_merges_into_the_running_status(files):
    status = {"run": "r1", "phase": "running", "doing": "playing"}
    ppo.report(status, eval=run_folder.eval_numbers(SUMMARY))
    ppo.report(status, phase="stopped", doing="")
    assert written("r1")["phase"] == "stopped" and written("r1")["eval"]["update"] == 6


def test_a_resumed_run_starts_with_its_last_updates_numbers_and_newest_eval(tmp_path):
    folder = RunFolder(tmp_path)
    assert ppo.resumed_numbers(folder) == {}
    folder.log.write_text(json.dumps({**LINE, "drift": 0.001}) + "\n" + json.dumps(LINE) + "\n")
    for update in (0, 12, 3):
        folder.eval_file(update).write_text(json.dumps({"summary": {**SUMMARY, "update": update}}))
    assert ppo.resumed_numbers(folder) == {"points per game": 3.04, "agreement": 0.968, "drift": 0.0032,
                                           "eval": {**run_folder.eval_numbers(SUMMARY), "update": 12}}


def test_claim_refuses_a_run_another_live_process_plays(files):
    other = os.getppid()
    assert jobs.pid_alive(other)
    put_status("r1", phase="running", pid=other, update=12)
    with pytest.raises(SystemExit, match=f"process {other}"):
        ppo.claim("r1")
    assert written("r1") == {"run": "r1", "phase": "running", "pid": other, "update": 12}


def test_a_stop_reaches_only_its_run(files):
    jobs.learning_run("other").ask("stop")
    assert not jobs.learning_run("r1").asked("stop")


@pytest.mark.parametrize("previous", [
    {"phase": "running", "pid": DEAD_PID},
    {"phase": "stopped", "pid": os.getppid()},
    {"phase": "finished", "pid": DEAD_PID},
])
def test_claim_takes_a_run_nobody_plays(files, previous):
    put_status("r1", **previous)
    jobs.learning_run("r1").ask("stop")
    status = ppo.claim("r1")
    assert (status["phase"], status["pid"]) == ("starting", os.getpid())
    assert written("r1")["doing"] == "starting"
    assert not jobs.learning_run("r1").asked("stop")


def test_failure_keeps_this_processs_numbers(files):
    ppo.report({"run": "r1", "phase": "running", "update": 4})
    jobs.learning_run("r1").fail("RuntimeError: out of memory")
    w = written("r1")
    assert (w["phase"], w["update"], w["error"]) == ("failed", 4, "RuntimeError: out of memory")


def test_failure_leaves_a_status_this_process_never_claimed(files):
    put_status("r1", phase="finished", pid=DEAD_PID, update=99)
    jobs.learning_run("r1").fail("no start.pt")
    assert written("r1") == {"run": "r1", "phase": "finished", "pid": DEAD_PID, "update": 99}


def _main(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["ppo", "train", "--hours", "1", "--normal-priority", *argv])
    with pytest.raises(SystemExit) as e:
        ppo.main()
    return str(e.value.code)


def test_ppo_reads_every_train_option_from_the_options_table(monkeypatch):
    from balatro_bot import train_options

    seen = []
    monkeypatch.setattr(ppo, "train", lambda args: seen.append(vars(args)) or 0)
    flags = train_options.new_run_flags({**train_options.panel_defaults(), "train_run": "r", "train_copy": "b187"})
    monkeypatch.setattr("sys.argv", ["ppo", "train", "--normal-priority", *flags])
    ppo.main()
    keys = {o.key for o in train_options.OPTIONS if o.flag}
    assert set(seen[0]) == keys | {"cmd", "resume"}
    assert seen[0]["decisions_per_step"] == 2000 and seen[0]["branch_rate"] == 0.05


def test_the_options_names_and_sizes_are_jackdaws_and_the_pools():
    from balatro_bot import train_options
    from rl.evaluate import DECK_NAMES, STAKE_NAMES
    from rl.starts import SIZE

    assert train_options.DECKS == DECK_NAMES and train_options.STAKES == STAKE_NAMES
    assert train_options.old("start_pool") == SIZE


def test_main_refusing_a_taken_name_leaves_its_status(files, monkeypatch):
    RunFolder.named("taken").path.mkdir(parents=True)
    RunFolder.named("taken").log.write_text("{}\n")
    put_status("taken", phase="finished", pid=DEAD_PID, update=30)
    assert "log.jsonl exists" in _main(monkeypatch, "--run", "taken")
    assert written("taken")["phase"] == "finished"


def test_main_refusing_a_run_played_elsewhere_leaves_its_status(files, monkeypatch):
    put_status("busy", phase="running", pid=os.getppid(), update=5)
    assert "already running" in _main(monkeypatch, "--run", "busy", "--resume")
    assert written("busy") == {"run": "busy", "phase": "running", "pid": os.getppid(), "update": 5}


def test_main_marks_a_claimed_run_failed(files, monkeypatch):
    def no_start(args, out):
        raise SystemExit("no start.pt: pass --start <copy> or run fit-value first")
    monkeypatch.setattr(ppo, "starting_point", no_start)
    assert "no start.pt" in _main(monkeypatch, "--run", "fresh")
    w = written("fresh")
    assert (w["phase"], w["pid"]) == ("failed", os.getpid()) and "no start.pt" in w["error"]


@pytest.mark.skipif(os.name != "nt", reason="Windows priority classes")
def test_a_run_really_drops_to_below_normal_priority():
    import subprocess
    import sys
    from pathlib import Path

    probe = ("import ctypes; from rl.ppo import below_normal_priority; below_normal_priority(); "
             "k = ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype = ctypes.c_void_p; "
             "k.GetPriorityClass.argtypes = (ctypes.c_void_p,); print(hex(k.GetPriorityClass(k.GetCurrentProcess())))")
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True,
                         cwd=Path(ppo.__file__).resolve().parents[1])
    assert out.stdout.strip() == hex(ppo.BELOW_NORMAL) and not out.stderr
