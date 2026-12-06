# The rule bot (retired)

The rule-based player that picked every move with a priority-ordered rule engine, and the batch tooling that ran it: the supervisor, the panel's Batches tab, log-based batch stats and the live-game integration scripts. The learned model in `rl/` replaced it. Its games stay as the benchmark the model is measured against and the replays the model first copied.

Files keep the paths they had in the repo, under this folder: `src/balatro_bot/engine.py` here was `src/balatro_bot/engine.py` there, so `git log --follow` reaches their history.

Nothing here is imported, tested or run any more, and it doesn't run as it sits: it imports modules that stayed in `src/` and have since changed or been removed (its round context, strategy, discard chases, draw sampling and the Mouth commit went on 2026-12-05). To run the bot, check out commit `13c2c7a`, the last one before the archive, where every piece was in place and its tests passed.

| Here | What it is |
|---|---|
| `src/balatro_bot/` | The bot (`bot`, `cli`, `engine`, `rules/`, `dispatcher`, `actions`, `game_recorder`, `bot_logging`), its play, discard, sequencing, shop, pack and consumable policies, joker valuation, the supervisor and the joker value map |
| `tests/` | Their unit tests; full versions of five test files whose other tests stayed in `tests/`; `integration/`, scripts against a live game |
| `stats/` | Log-based batch stats the supervisor ran after each batch |
| `scripts/` | `start_batch.vbs` (start a batch windowless) and `trace/` (record and compare action traces of two bot versions) |
| `sim/` | `jackdaw_adapter/serve.py`, Jackdaw behind balatrobot's API for simulator batches, and `run_bot_game.sh` |
| `docs/` | Architecture, usage and dashboard docs for the bot; `plans/`, the refactor plans for its parts |
| `STATS.md` | A generated batch report |

Simulator batches served Jackdaw from `.venv-jackdaw`, made with:

```powershell
py -3.13 -m venv .venv-jackdaw
.venv-jackdaw\Scripts\python.exe -m pip install sim\wheels\jackdaw-0.2.6-cp312-abi3-win_amd64.whl
```
