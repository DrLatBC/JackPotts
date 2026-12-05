# Troubleshooting

## Slot keeps restarting

```
grep "restart\|cooldown\|reason" bot_log/supervisor.log | tail -20
```

| Reason | Meaning | Look at |
|---|---|---|
| `bot exited rc=1` | bot crashed | traceback at the end of `bot_log/<port>/game_NNN.log` |
| `server crashed` | balatrobot serve / Balatro died | `logs/<session>/<port>.log` (server log), Lovely log |
| `soft-lock detected` | bot looping or stalled | below |

Rapid-restart guard (`config.py`): 3 restarts within 60 s → slot enters cooldown for 30 s, then retries. A slot that keeps cycling has a real bug; fix the cause.

## Soft-lock detection

Per slot, from its instance report (`bot_log/<port>/report_NNN.jsonl`, `instance_report.py`); the supervisor reads no game-log line:
- **Cycle**: judged in the bot over its last 40 moves as data (state, method, params): period 1–4 with at least 5 full repetitions (`CYCLE_*` constants), sustained 60 s, then the bot writes a `stuck` event and the supervisor restarts the instance.
- **Stall**: no heartbeat with a new move number for 600 s on the live game, 60 s on Jackdaw (`game_server` adapters' `stall_timeout`). Heartbeats go out at most every 5 s, only for a new number, so a bot whose moves are all refused, or one hung with no moves, reads as stalled.

Off in `--stream`. Typical causes: buy/sell the same item, two-state bounce, RPC retry forever.

## Instance won't start / Start greyed out

Something listens on an instance port (12346+), usually a terminal batch still running.
```
netstat -ano | findstr "12346"
taskkill /F /PID <pid>
python -m balatro_bot.supervisor --kill
```
Lovely crashing on every launch from a Claude session: launch outside the sandbox (SKILL.md).

## Dashboard not receiving data

- `.env.local` must have `JACKPOTTS_URL` and `JACKPOTTS_API_KEY`; missing → client silently no-ops.
- `grep -i "dashboard\|flush\|bulk" bot_log/supervisor.log`
- Games buffer in memory and flush every 120 s plus at exit; a hard crash loses the unflushed buffer.
- Pipeline detail: `.claude/skills/balatrobot/references/dashboard-pipeline.md`.

## After a supervisor crash

The panel ignores a status file whose phase is `stopped` or whose pid is dead, so Start re-enables once the ports are free. Orphan game/bot processes: `python -m balatro_bot.supervisor --kill`.
