# Logs

```
bot_log/
├── supervisor.log                  supervisor log
├── batch/                          the batch job: status.json, stop/pause while asked,
│                                   commands/, console.log (supervisor stdout, panel launches)
├── training/<run>/                 a learning run's job: status.json, stop, console.log
├── model_stream/                   the stream job: status.json, stop, console.log, now.json,
│                                   games.jsonl, game.log, stream.log, divergences/
├── gui_settings.json               panel settings
├── <port>/                         12346, 12347, ...
│   ├── game_NNN.log                game transcript
│   ├── scoring_NNN.log             per-hand scoring, est/actual, MISMATCH tags (/mismatch)
│   ├── replay_NNN.jsonl.gz         simulator games as replays (ADR 0011)
│   └── report_NNN.jsonl            instance report: game_started / game_finished / heartbeat / stuck
├── wins/wins_<port>_NNN.log        VICTORY entries
├── stats_output/batch_NNN.md       stats report (+ batch_NNN_wins.md replays)
├── archive/batch_NNN/              rotated batches (zip when 50+)
└── stream/                         --stream logs
logs/<session>/<port>.log           balatrobot server output (newest 10 sessions kept)
profiles/<port>/Balatro/            per-instance save folder
```

## Recipes (Git Bash)

```
grep -c game_finished bot_log/12346/report_177.jsonl
grep stuck bot_log/12346/report_177.jsonl
grep -c "^VICTORY" bot_log/wins/wins_12346_177.log
tail -f bot_log/12346/game_177.log
tail -f bot_log/12346/scoring_177.log
tail -50 bot_log/supervisor.log
```

Stats tooling: `stats/` (`finder.py` batch discovery, `parser.py` game-log regexes, `scoring.py` scoring-log parser, `report.py`, `replay.py`).
