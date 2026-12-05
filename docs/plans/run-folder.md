# Run folder

Status: done (2026-12-05). Proof on all 37 run folders and a missing one: 584 values compared, all identical (the chart history's renamed key aside), and ppo's new `resumed_numbers` equals the old `last_numbers` and `last_eval` merged on every run.

## Problem

A learning run's files (`rl/data/ppo/<run>/`) are found and read in four modules. The folder's location is written five times: `rl/ppo.py` (`PPO`), `rl/noise_scale.py` (`PPO`), and `src/balatro_bot/learning.py` (`run_dir` plus two more `RL_DATA / "ppo"`). `log.jsonl` has four readers (`ppo.last_numbers`, `learning._last_line`, `learning.History._read`, `learning_sync._lines`), each handling a half-written line its own way, and `ppo.last_numbers` not at all. The log's long names are shortened in three places with two spellings ("points per game" in `ppo.latest_numbers` and `run_overview`, "points" in `History`). The newest evaluation's numbers are built twice (`ppo.last_eval`, `learning.last_eval`). The dashboard uploader calls `learning._eval_summary`. The `eval_u#####` and `check_u#####` names are written in ppo and taken apart in the readers (`stem[6:]`).

## Decisions

1. `src/balatro_bot/run_folder.py`, standard library only (the panel imports it without torch), holds `RunFolder(name)` and the folder root (`ROOT`, the one thing tests patch).
2. `RunFolder` owns every path in a run's folder (log, state, decisions, latest, optimizer, start, update saves, evaluations, final checks, value fit, start pool) and the readers: the log's lines (a half-written line is skipped), its last line, the state, the evaluation and final-check summaries and games (each file read once while it is unchanged), and the newest evaluation's numbers.
3. The log's keys stay as saved (old runs and the dashboard's database hold them). `numbers(line)` gives the short names, "points per game", "agreement" and "drift", and every reader uses them, the panel's charts included.
4. ppo keeps writing its files and `noise_scale` keeps reading state; both take their paths from `RunFolder`. `learning` keeps commands, resume, sources and the run list, reading through `RunFolder`. The uploader reads through it and no longer calls into `learning`'s private functions.
5. The dashboard repository's own shortening of the stored lines is out of scope.

## Proof

Before and after, for every saved run and a missing one: taken, state, resumable, hours done, the newest evaluation and final check, the comparison with the start, the run list row with and without a status, the chart history, ppo's resumed first numbers and evaluation, the uploader's summaries and every payload it sends; plus the run list, model sources, saves and the model file each stands for. All must match, apart from the chart history's "points" key becoming "points per game".
