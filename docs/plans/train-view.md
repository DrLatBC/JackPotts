# Train view

Status: done (2026-12-05). The scripted comparison (46 scenarios, 156 steps) matched the old tab except the two visible changes below. Full bot suite: 1150 passed.

## Problem

The control panel's Train tab (`TrainTab` in `src/balatro_bot/gui.py`) decides everything it shows inside the Tk class, untested:

- Which run to show. `TrainTab.refresh` holds the rule: a run you clicked stays chosen (pinned) until it leaves the list; otherwise the tab stays on a run while it is live (starting, running, stopping), moves to a live run when its run stops, and falls back to the newest run. With two runs live it picks `next(iter(set))`, so which one it shows depends on Python's string hashing. `learning.follow` writes a different rule (only `running` counts, nothing pins) and nothing calls it.
- The buttons. `can_start` repeats the name checks of `_settings`; `can_resume` is written again in `resume()`.
- The form: which inputs are enabled, and which values a chosen run puts in them (its hours stay as typed on a stopped run).
- The status line, the note, the stat cards and their notes, the two card tips, the compact line and the tray message when a run stops playing. The order of two tray messages in one refresh also follows string hashing.
- The new-run checks in `_settings`: name, name taken or playing, start source and save, GPU environment. The per-option checks already live in `train_options.problem`.

## Decisions

1. One module, `src/balatro_bot/train_view.py` (standard library plus `learning`, no Tk), with one call: `show(rows, state, form, disk) -> TrainView`. `rows` is `learning.list_runs`; `state` is what the tab carries between draws (`TrainState`: the selected run, whether it is pinned, the run whose values are in the form, the runs playing); `form` is the fields' values by settings key (None for a field that doesn't hold a number). `TrainView` holds the next state, the selected row and phase, the title, the values to put in the form, the enabled fields, the three button states, the note, the cards and their notes, both card tips and the tray messages for runs that stopped playing. `TrainTab` reads its fields, calls `show`, and draws.
2. What the rules read from disk goes through a small `Disk` (`taken`, `resumable`, `start_sources`, `start_saves`, `gpu_ready`). `learning_disk()` is the real one; tests pass a plain fake.
3. `learning.follow` and `test_follow` go. The panel's rule moves into `train_view` with tests; with two runs live it shows the newest (most recently updated). That is the one intended change on screen.
4. New-run checks keep today's behaviour: Start is enabled by the name rule, and the full check runs on Start with the same error box. Both use one name check in `train_view`; `new_run_settings(form, playing, disk)` builds the settings or raises `ValueError` with the message.
5. The cards, card notes, card tips, compact line (`mini(rows)`) and tray messages move too. `pct` and `num` (number formats) move to `train_view`; the charts and the Stream tab import them.
6. Stream and Batches tabs: later, a candidate of their own after the stream launcher change lands.

## Visible changes

- With two learning runs live and none picked, the tab shows the newer one, every time.
- When two runs stop playing in one refresh, their tray messages come in run list order.

## Proof

A script (scratchpad, not in the repo) drives the real `TrainTab` in a hidden Tk window over a temporary `rl/data`, with the run list and the disk rules faked, through 46 scenarios: the new-run form (free, taken, bad and playing names, each method, bad numbers, other starts, GPU), auto-follow, every phase pinned with and without a resumable save (starting with and without settings, running, evaluating, checking, stopping, failed with and without an error, outside, stopped, finished), finished with a check and endless numbers, stale vs-start, a pinned run leaving the list, a pinned run while another plays, follow moving and staying, tray messages, hours typed on a stopped run, a launch, a launch that dies, a resume launch. After each step it records every widget's text, colour, state and values, the form, the run list, the tips, the compact line, the tray messages, and what Start, Resume and Stop do. Old and new must match except the two visible changes above.
