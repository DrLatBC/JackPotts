"""A learning run's folder: its file names and how its log and evaluations are read."""

import json
import os

import pytest

from balatro_bot import run_folder
from balatro_bot.run_folder import RunFolder

LINE = {"update": 3, "points per finished game": 3.1, "agreement with copy": 0.95, "drift": 0.01}
SUMMARY = {"update": 4, "win rate": 0.05, "win rate +/-": 0.01, "mean final ante": 4.2, "games": 100}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(run_folder, "ROOT", tmp_path)
    f = RunFolder.named("r1")
    f.path.mkdir()
    return f


def test_a_named_folder_sits_under_the_root(folder, tmp_path):
    assert folder.path == tmp_path / "r1" and folder.name == "r1"
    (tmp_path / "r2").mkdir()
    (tmp_path / "stray.txt").write_text("")
    assert run_folder.names() == ["r1", "r2"]


def test_numbered_files_give_back_their_update(folder):
    for path in (folder.eval_file(12), folder.check_file(12), folder.save(12)):
        assert run_folder.update_of(path) == 12


def test_the_log_skips_a_line_still_being_written(folder):
    assert folder.lines() == [] and folder.last_line() == {}
    folder.log.write_text(json.dumps(LINE) + "\n" + '{"update": 4, "poi')
    assert folder.lines() == [LINE]
    assert folder.last_line() == LINE


def test_numbers_are_the_logs_values_by_their_short_names():
    assert run_folder.numbers(LINE) == {"points per game": 3.1, "agreement": 0.95, "drift": 0.01}
    assert run_folder.numbers({}) == {"points per game": None, "agreement": None, "drift": None}


def test_the_newest_evaluation_and_check(folder):
    assert folder.last_eval() is None and folder.last_check() is None
    for update in (0, 4, 2):
        folder.eval_file(update).write_text(json.dumps({"summary": {**SUMMARY, "update": update}}))
    folder.check_file(4).write_text(json.dumps({"summary": {**SUMMARY, "vs start": {"seeds": 6}}}))
    assert folder.last_eval() == {"update": 4, "win rate": 0.05, "win rate +/-": 0.01, "mean final ante": 4.2}
    assert folder.last_check()["vs start"] == {"seeds": 6}
    assert [run_folder.update_of(p) for p in folder.evals()] == [0, 2, 4]


def test_an_evaluation_file_is_read_again_once_it_changes(folder):
    path = folder.eval_file(1)
    path.write_text(json.dumps({"summary": SUMMARY, "games": [1]}))
    assert run_folder.summary(path) == SUMMARY and run_folder.games(path) == [1]
    path.write_text(json.dumps({"summary": {**SUMMARY, "games": 7}, "games": [1, 2]}))
    later = path.stat().st_mtime_ns + 1_000_000_000
    os.utime(path, ns=(later, later))
    assert run_folder.summary(path)["games"] == 7 and run_folder.games(path) == [1, 2]
    path.write_text("{")
    os.utime(path, ns=(later + 1_000_000_000, later + 1_000_000_000))
    assert run_folder.summary(path) is None
