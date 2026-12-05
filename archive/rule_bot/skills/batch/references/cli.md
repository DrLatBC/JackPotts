# Supervisor CLI

Run from the repo root in the venv (PowerShell 5.1, no `&&`).

```
python -m balatro_bot.supervisor -n 6 --games 1000 --deck RED
python -m balatro_bot.supervisor -n 4 --games 500 --deck RED,BLUE         # decks rotate across slots
python -m balatro_bot.supervisor -n 6 --games 1000 --deck RED --explore-instances 2 --explore-rate 0.15
python -m balatro_bot.supervisor --stream                                 # 1 headed instance, 2 s action delay
python -m balatro_bot.supervisor --kill                                   # kill processes on the instance ports, exit
```

| Flag | Default | Meaning |
|---|---|---|
| `-n, --instances` | 6 | parallel instances |
| `--games` | 1000 | games per instance |
| `--deck` | RED | deck, or comma list rotated across slots |
| `--stake` | WHITE | stake |
| `--seed` | none | force seed |
| `-v, --verbose` | off | DEBUG logging in bots |
| `--stream` | off | 1 instance, visible windows and consoles, no fast-forward, `--stream-delay 2.0`, soft-lock check off |
| `--kill` | off | kill whatever holds ports `12346 .. 12346+n-1`, exit |
| `--explore-instances` | 0 | first N slots explore (single deck only) |
| `--explore-rate` | 0.15 | fraction of shop/pack decisions explored |

Panel deck/stake choices: DECKS and STAKES in `src/balatro_bot/gui.py` (what the mod's start endpoint accepts).

## Startup

1. Kill processes on all instance ports.
2. Batch number: from the dashboard (`post_batch_start` → server assigns), else local max of `bot_log/*/game_NNN.log` + 1 (`instance_report.next_local_number`). Each bot gets it as `--batch-number` and names its files with `instance_report.batch_files`.
3. Value-map snapshot pushed to the dashboard in a background thread.
4. Each slot reads its instance report for this batch (games done, wins); balatrobot server logs pruned to the newest 10.
5. Slots launch staggered (3 s between servers, 2 s between bots). Slot i: port `12346 + i`, deck `decks[i % len(decks)]`, a random princess name, its own `profiles/<port>/` APPDATA (Mods junctioned to the real one).

Each start is a new batch; a paused batch carries on with `--resume`.

## Terminal status (every tick)

```
  [+] Rapunzel     RED*       616/1000  W:3    running
  [Z] Belle        RED        412/1000  W:1    cooldown (bot exited rc=1) (restarts: 3)
  Active: 2  Done: 1  Wins: 11 (1.1%)  Session: 177  Rate: 847 g/hr  ETA: ~0h42m
```
Icons: `~` starting, `+` running, `!` restarting, `Z` cooldown, `*` done, `X` dead, `.` stopped. `*` after the deck = exploring slot.

## After a batch

Automatic: post finish to the dashboard, `python -m stats <batch>` → `bot_log/stats_output/batch_NNN.md` + `batch_NNN_wins.md`, rotate logs (newest 10 batches stay, older move to `bot_log/archive/batch_NNN/`, zipped once 50+ accumulate).

Manual stats: `python -m stats` (latest), `python -m stats 119`, `python -m stats 118 119` (compare), `--dir DIR`.

Batch data in the DB: `/tune`.
