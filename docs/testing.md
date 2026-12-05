# Testing

Two suites, neither needing a running game: the unit tests in `tests/` and the learning-code tests in `rl/tests`. The rule bot's live-game integration scripts are in `archive/rule_bot/tests/integration`.

## Unit tests

```bash
pytest                                   # all
pytest tests/test_scoring_accuracy.py    # one file
pytest -k madness                        # by keyword
```

These cover scoring and the kernel, joker effects, state adaptation, strategy, round context and search, play order, jobs, the control panel and the stream. CI runs this suite.

## Learning-code tests

`rl/tests` needs `.venv-rl` (torch and Jackdaw), so CI doesn't run it. Run it from the repo root:

```powershell
.venv-rl\Scripts\python.exe -m pytest rl\tests -q
```

`test_stream.py` skips unless the `b187` model is in `rl/data`, and `test_device.py` skips where no GPU runs.
