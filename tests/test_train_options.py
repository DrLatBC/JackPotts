"""A learning run's options: ppo's parser, the run settings, the panel's new-run and Resume
flags and its checks, all from one table."""

import argparse

import pytest

from balatro_bot import train_options
from balatro_bot.train_options import BY_FIELD, BY_KEY, OPTIONS

PANEL = {**train_options.panel_defaults(), "train_run": "r1", "train_copy": "b187"}


def parse(flags: list[str]) -> dict:
    """What ppo's ``train`` reads from these flags."""
    ap = argparse.ArgumentParser()
    train_options.add_to(ap)
    return vars(ap.parse_args(flags))


def test_every_option_is_ppos_old_default_when_unset():
    args = parse(["--run", "r", "--hours", "1"])
    assert args == {o.key: o.old for o in OPTIONS if o.flag} | {"run": "r", "hours": 1.0}
    assert (args["games_per_step"], args["overkill"], args["win_bonus"], args["device"]) == (0, 0.0, 8.0, "cpu")


@pytest.mark.parametrize("method", train_options.METHODS)
@pytest.mark.parametrize("device", train_options.DEVICES)
def test_a_new_run_reads_back_as_the_panels_fields_and_fixed_values(method, device):
    settings = {**PANEL, "train_method": method, "train_device": device, "train_overkill_by_ante": True}
    args = parse(train_options.new_run_flags(settings))
    for o in OPTIONS:
        if not o.flag:
            continue
        if o.method not in (None, method):
            assert args[o.key] == o.old, o.key
        elif o.field:
            want = settings[o.field]
            assert args[o.key] == (o.type(want) if o.type is not bool else want), o.key
        elif o.new is not None:
            gpu = device == "GPU" and o.gpu_new is not None
            assert args[o.key] == (o.gpu_new if gpu else o.new), o.key
        else:
            assert args[o.key] == o.old, o.key
    assert (args["branch_rate"] > 0) == (method == "BRANCHES")
    if method == "SAME SEED":
        assert args["seeds"] == (train_options.GPU_SEEDS if device == "GPU" else 32)


def test_a_new_run_without_a_field_takes_the_panels_value():
    args = parse(train_options.new_run_flags({"train_run": "r", "train_copy": "b187", "train_hours": 2.0}))
    assert (args["endless_bonus"], args["overkill"], args["start_share"]) == (1.0, 0.01, 0.25)


def test_resume_passes_back_every_saved_option():
    for method in train_options.METHODS:
        saved = {**parse(train_options.new_run_flags({**PANEL, "train_method": method})),
                 "lr": 1e-05, "normal_priority": True, "cmd": "train", "resume": False}
        back = parse(train_options.resume_flags(saved))
        assert back == {k: v for k, v in saved.items() if k not in ("cmd", "resume")}
        assert parse(train_options.resume_flags(saved, 9.0))["hours"] == 9.0


def test_an_option_a_saved_run_lacks_resumes_at_its_old_value_or_the_panels_watching_value():
    back = parse(train_options.resume_flags({"run": "s2", "hours": 1.0, "eval_games": 200}))
    assert back["games_per_step"] == 0  # the passes the run played before the option existed
    assert back["win_bonus"] == 8.0 and back["overkill"] == 0.0
    assert back["final_check"] == 5000 and back["eval_every"] == 0.5 and back["worker_threads"] == 1
    assert back["eval_games"] == 200  # its own value wins over the panel's


def test_run_settings_read_old_defaults_and_hide_the_other_methods_options():
    got = train_options.run_settings({"branch_rate": 0.05, "deck": "RED", "stake": "GOLD", "win_bonus": 16.0,
                                      "decisions_per_step": 6000})
    assert got == {"method": "BRANCHES", "games per step": None, "change": 0.005, "decisions": 6000,
                   "workers": 1, "device": "CPU", "deck": "RED", "stake": "GOLD", "win bonus": 16.0,
                   "endless bonus": 0.0, "overkill": 0.0, "overkill by ante": False, "start share": 0.0,
                   "start pool": 200}
    got = train_options.run_settings({"plays": 4, "branch_rate": 0.0})
    assert (got["method"], got["games per step"], got["decisions"], got["start share"]) == (
        "SAME SEED", 0, None, None)
    assert train_options.run_settings({"device": "gpu"})["device"] == "GPU"
    assert train_options.run_settings({"overkill_by_ante": True})["overkill by ante"] is True


def test_the_panels_defaults_are_each_fields_new_value():
    defaults = train_options.panel_defaults()
    assert defaults["train_games"] == 1024 and defaults["train_overkill"] == 0.01
    assert defaults["train_method"] == "BRANCHES" and defaults["train_device"] == "CPU"
    assert set(defaults) == set(BY_FIELD)


@pytest.mark.parametrize("field, value, error", [
    ("train_hours", 0.0, "Hours must be above 0."),
    ("train_change", 0.0, "Change must be above 0."),
    ("train_beta", -0.1, "Beta can't be negative."),
    ("train_endless", -1.0, "Bonuses can't be negative."),
    ("train_decisions", 0, "Decisions must be at least 1."),
    ("train_games", 6, "Games must be a multiple of 4, the plays of each seed."),
    ("train_starts", 1.5, "Starts is a share from 0 to 1."),
    ("train_workers", 9, "Workers is 1 to 8 play processes."),
    ("train_pool", 100, "Pool must hold at least 128: big starts begin once it does."),
    ("train_deck", "PURPLE", "Pick a deck."),
    ("train_device", "TPU", "Pick a device."),
])
def test_the_panel_refuses_a_bad_field(field, value, error):
    assert train_options.problem(PANEL) is None
    assert train_options.problem({**PANEL, field: value}) == error


def test_fit_value_takes_only_the_shared_options():
    ap = argparse.ArgumentParser()
    train_options.add_to(ap, fit_value=True)
    args = vars(ap.parse_args(["--run", "v"]))
    assert set(args) == {"run", "slots", "ticks", "seed", "threads", "normal_priority"}


def test_every_panel_field_can_be_drawn_and_named():
    labels = [o.label for o in OPTIONS if o.label]
    assert len(labels) == len(set(labels))
    for field, o in BY_FIELD.items():
        if field == "train_copy":
            continue
        assert o.title or o.type is bool, field
        assert o.key == "run" or o.type is bool or o.choices or o.spin, field
    assert BY_KEY["method"].choices == tuple(train_options.METHODS)
