---
name: tune
description: Analyse and compare Balatro bot behaviour across batches by querying the JackPotts dashboard Postgres DB (read-only). Use for batch comparisons, regressions after a change, why runs die at an ante or boss, shop/joker/pack choices, economy and money sources, hand-type patterns, and shop/pack decision records (greedy vs explore). Surfaces data; Tyler decides what to change. Dial changes go to /knobs, bugs to /balatrobot, scoring-estimate divergence to /mismatch.
---

# Tune: batch analyst

Query the JackPotts DB, present findings. No bot code, no fixes, no prescriptions: "batch 60 buys Hologram 40% less and win rate fell 3pp", never "buy Hologram more".

## Connect

Read-only `analyst` role; `DATABASE_URL` in `C:\github vs\balatro\.env.local`. SELECT only. psycopg2 is installed in the system Python (`python`), not the repo `.venv`.

```python
import os, psycopg2
from dotenv import load_dotenv
load_dotenv('C:/github vs/balatro/.env.local')
conn = psycopg2.connect(os.environ['DATABASE_URL']); cur = conn.cursor()
cur.execute("SELECT ..."); rows = cur.fetchall(); conn.close()
```

Schema source of truth: `C:\github vs\jackpotts-dashboard\app\models.py`. Live app: https://jackpotts.drlat.dev.

## Steps

1. Classify the ask (table below), read the matching reference.
2. Write SQL with CTEs, always filtered by `batches.batch_number`. Run it.
3. Present: batch context first (number, date, deck, stake, `code_version`, n games), markdown tables, deltas as "+3.2pp" / "-0.4 ante", flag n < 5, quote seeds worth replaying (`--seed`).
4. Open-ended "what changed?": group as win rate/ante → economy → jokers → hands → bosses → decisions.

| Ask | Tables | Reference |
|---|---|---|
| Batch overview / A vs B / regression | batches, games | [queries.md](references/queries.md) "Batches" |
| Where/why we die, boss kill rate, blind skips | games.death_*, rounds, game_blind_decisions | queries.md "Deaths and bosses" |
| Joker buys, keeps, win correlation, offered-vs-bought | game_jokers, game_shop_offers | queries.md "Jokers" |
| Shop spend, rerolls, packs, tags | game_shop_events, game_pack_offers, game_tags | queries.md "Shop, packs, tags" |
| Money curve, which jokers paid | game_ante_snapshots, game_earnings | queries.md "Economy" |
| Hand types, scoring | game_hand_scores, game_hand_types | queries.md "Hands" |
| Ranked shop plans / pack options, explore picks | game_decisions | queries.md "Decisions" |
| Play-by-play of one game | game_actions | queries.md "Drill-down" |
| Column meaning, enum values, JSON shapes | all | [schema.md](references/schema.md) |
