# Train options

Status: done (2026-12-05). Proof on all 30 saved runs and 20 new-run commands (5 panel variants × 2 methods × 2 devices): every run setting, Resume command (with and without new hours), parsed argument and reported setting matched, and so did the panel's train defaults and a bare `train` and `fit-value` parse. The only differences were the 16 agreed ones: the four `s2` runs' games per step, 1024 to 0, in their settings, both Resume commands and status. ppo's status now also carries the change limit.

## Problem

A learning run's options are spelled out in three files. `rl/ppo.py` declares every `train` flag and its default, and builds the run settings its status shows. `src/balatro_bot/learning.py` builds the new-run command from the panel's settings, keeps the panel's fixed flags (`TRAIN_FIXED`, `METHOD_FIXED`), fills flags an older run lacks on Resume (`_fixed_args`), and builds the run settings again from saved args with its own copies of ppo's defaults. `src/balatro_bot/gui.py` (`DEFAULTS`, `TrainTab`) declares each field's settings key, variable, widget, tip, parse, check, error, reset, the run-settings-to-field map and which fields each method enables. Adding games per step (b01d7fb) took 17 edits across the three, and each option goes by up to four names.

The copies have drifted. `learning.py` fills a missing games per step with the panel's 1024, so four runs saved before the flag existed (`s2-beta003`, `s2-beta01`, `s2-beta03`, `s2-hour`) show as 1024 and Resume would switch them from the learning passes they played (`ppo`'s 0) to single steps.

## Decisions

1. `src/balatro_bot/train_options.py`, standard library only (the panel imports it without torch), holds one row per `rl.ppo train` option: every flag, not only the panel's.
2. A row holds two defaults. `old` is ppo's default: what a run plays with when it never set the option, so a run saved without it shows and resumes at that value. `new` is the panel's: the field's starting value for a new run, or the value the panel always passes for an option it does not show.
3. A row also holds its flag (from its key), type, help, the run-settings label, the method it belongs to, the panel's settings key, title, tip, input range or choices, and its check with the error shown.
4. Built from the rows: ppo's `train` parser (and fit-value's shared flags), the run settings ppo reports and the run list reads, the new-run and Resume commands, the panel's defaults, and the Train tab's variables, inputs, tips, parsing, checks, reset, the run-settings-to-field map and which fields each method enables. The Train tab keeps only its layout (which field sits where) and the fields that are not options (run name, start).
5. On Resume, a saved run lacking an option plays at its `old` value, except the options that only change how a run is watched or how fast it plays (evaluation spacing and size, the final check, threads, worker threads), which fill in at the panel's value as before.
6. `Reward`'s defaults are the reward rows' `old` values.
7. Deck and stake names move to the module; a test checks them against Jackdaw's.
8. Only the four `s2` runs' games per step changes (1024 to 0). Everything else the panel and ppo produce stays the same; the branch-only fields (starts, pool) are now disabled for a same-seed run, as decisions and games already were for the other method.

9. A new option is one row plus its rl behaviour, and a spot in the Train tab's `layout` if the panel shows it.

## Proof

Before and after, for every saved run: its run settings, its Resume command (and with new hours) parsed by ppo's own parser, and the run settings ppo reports for it; for the panel's defaults and four variants, each method on each device: the new-run command parsed by ppo, and the reported run settings; the panel's train defaults; a bare `train` and `fit-value` parse. All must match except the `s2` runs' games per step and the status gaining `change` (and None for the other method's fields).
