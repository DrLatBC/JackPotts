# Testing

Two suites, neither needing a running game: the unit tests in `tests/` and the learning-code tests in `rl/tests`. The rule bot's live-game integration scripts are in `archive/rule_bot/tests/integration`.

## Unit tests

```bash
pytest                                   # all
pytest tests/test_scoring_accuracy.py    # one file
pytest -k madness                        # by keyword
```

These cover scoring and the kernel, joker effects, state adaptation, the round search and its boss rules, play order, jobs, the control panel and the stream. CI runs this suite.

## Learning-code tests

`rl/tests` runs on `.venv-rl` ([Installation](installation.md#learning-environment)) and takes about 8 minutes. One command runs it from anywhere in the repo; extra arguments go to pytest:

```powershell
scripts\test_rl.ps1
scripts\test_rl.ps1 -k legal -x
```

CI runs it too, in its own job: it builds `.venv-rl` from `rl/requirements-cpu.txt`, installs the kernel and runs the same script. `test_stream.py` skips unless the `b187` model is in `rl/data`, `test_device.py` skips where no GPU runs, and the tests that need a winning model in `rl/data` skip without it, so CI skips all three.
