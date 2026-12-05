# Game sources

Status: done (2026-12-05). Nine seeded configs (14 runs, five of them resumes) gave identical files old and new: 55 files, 0 differences; two runs of the old code also matched each other. The start pool stayed empty in these short runs, so merging pool entries across workers was not exercised; that code did not change and `rl/tests/test_parallel.py` covers it. Timing fields, the run's `start` path and the checkpoint's `copy` path (both point into each run's own scratch folder) were left out of the comparison.

## Problem

`rl.ppo.train` collects an update's games three ways: branch play (`--branch-rate`), same-seed games (`--plays` above 1) and value-head rollouts (`--plays 1`). The three-way branch is in the middle of the update loop, and the mode checks run through the rest of `train`: building the play objects and the big-starts pool, switching the value head off for same-seed runs, two `isinstance` checks that close the workers, picking one step or PPO passes, saving `next_start` only with a pool, branch-only and pool-only log fields, the pool part of the printed line, saving the pool file and writing `decisions.jsonl`.

Each mode already has one interface over one process or many (`BranchPlay` / `ParallelPlay`, `SelfPlay` / `ParallelSelfPlay`). What is missing is the seam between modes: each hands back different raw output, and `train` turns it inline into what learning needs. The two worker protocols in `rl/parallel.py` also repeat the same process plumbing (start, send weights, gather replies, raise a worker's error, close).

## Decisions

1. A game source has three calls. `collect(model, copy, beta) -> Collected` returns one update's learning material. `save(state)` writes the source's state keys (`next_seed`; `next_start` with a pool) and its own files (the pool, the update's line in `decisions.jsonl`). `close()` stops its workers. `one_step` says whether its updates learn by one sized step (`ppo.one_step`) or PPO passes (`ppo.update`): branches always, the others with `--games-per-step`.
2. `Collected`: the examples learned from, their stored log-probabilities, advantages in points, value targets (`None`: the value head does not learn), drift, the finished games the update counts, log fields shown before the step's numbers and log fields after them, play seconds, and for branches the check states with their log-probabilities and the pull toward the start.
3. `rl/sources.py` holds `Branches`, `SameSeed`, `ValueHead` and `for_run(args, state, folder, reward, deck, stake)`, which picks one from the run's options and starts it where `state.json` left off. `copy_logp`, `seed_share` and `explained` move there from `ppo`.
4. `rl/parallel.py`: `ParallelPlay` and `ParallelSelfPlay` stay the worker versions. Their shared process code becomes one `Workers` class and one worker loop (`_serve`) that loads the weights each message carries; each mode keeps its own worker setup and message.
5. The value-head mode stays as it is, including that it plays in one process whatever `--workers` says.
6. "Game source" goes in `GLOSSARY.md`.

## What stays in `train`

Loading the model, the copy, the optimiser and `state.json`; the claim and status; the drift weight's fade; stop requests; normalising advantages; the learning step; the log line's shared fields and the printed line; checkpoints, optimiser and `state.json` saves; evaluations and the final check.

## Not changing

Everything a run saves or reads: `log.jsonl` (same fields, values and key order), `state.json` keys and order, `latest.pt`, `optimizer.pt`, `pool.json.gz`, `decisions.jsonl`, resume. The printed progress line. The worker messages and seeds. `play s` still measures play alone: computing the copy's log-probabilities and the advantages counts in `learn s`, as now.

## Proof

A script runs seeded short `train` runs through `ppo.main` with the old tree and the new: branches with 1 and 2 workers (with and without the start pool), same seed with 1 and 2 workers (PPO passes and single steps), value head; each stopped by a stop request after a fixed number of updates, several then resumed. Every log line without its timing fields, `state.json` without `seconds`, the checkpoint and optimiser tensors, the pool file, `decisions.jsonl` and the printed lines without timings must match.
