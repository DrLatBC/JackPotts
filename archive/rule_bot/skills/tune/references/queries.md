# Starter queries

Replace `$BATCH`, `$BATCH_A`, `$BATCH_B`, `$GAME_ID`. All filter through `batches.batch_number`.

## Batches

### Overview (recent 20)
```sql
SELECT b.batch_number, b.started_at::date, b.decks, b.stake, b.code_version, b.status,
       COUNT(g.id) AS games, SUM(g.win::int) AS wins,
       ROUND(100.0 * SUM(g.win::int) / NULLIF(COUNT(g.id), 0), 1) AS win_pct,
       ROUND(AVG(g.final_ante), 2) AS avg_ante
FROM batches b
LEFT JOIN games g ON g.batch_id = b.id
GROUP BY b.id
ORDER BY b.batch_number DESC
LIMIT 20;
```

### Head-to-head
```sql
SELECT b.batch_number, COUNT(*) AS games, SUM(g.win::int) AS wins,
       ROUND(100.0 * SUM(g.win::int) / COUNT(*), 1) AS win_pct,
       ROUND(AVG(g.final_ante), 2) AS avg_ante,
       ROUND(AVG(g.final_money), 0) AS avg_final_money,
       ROUND(AVG(g.total_hands), 1) AS avg_hands,
       ROUND(AVG(g.total_discards), 1) AS avg_discards,
       ROUND(AVG(g.rerolls), 1) AS avg_rerolls,
       ROUND(AVG(g.actions), 0) AS avg_actions
FROM batches b JOIN games g ON g.batch_id = b.id
WHERE b.batch_number IN ($BATCH_A, $BATCH_B)
GROUP BY b.batch_number ORDER BY b.batch_number;
```

### Per-instance split (explore vs greedy slots)
```sql
SELECT i.port, i.deck, i.explore_rate, COUNT(g.id) AS games,
       ROUND(100.0 * SUM(g.win::int) / NULLIF(COUNT(g.id), 0), 1) AS win_pct,
       ROUND(AVG(g.final_ante), 2) AS avg_ante
FROM instances i
JOIN batches b ON b.id = i.batch_id
LEFT JOIN games g ON g.batch_id = b.id AND g.instance_port = i.port
WHERE b.batch_number = $BATCH
GROUP BY i.port, i.deck, i.explore_rate ORDER BY i.port;
```

## Deaths and bosses

### Death ante distribution
```sql
SELECT g.final_ante, COUNT(*) AS deaths,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct
FROM games g JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH AND NOT g.win
GROUP BY g.final_ante ORDER BY g.final_ante;
```

### Death blind
```sql
SELECT g.death_blind, COUNT(*) AS deaths, ROUND(AVG(g.death_deficit), 0) AS avg_deficit
FROM games g JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH AND NOT g.win
GROUP BY g.death_blind ORDER BY deaths DESC LIMIT 20;
```

### Boss kill rate
```sql
SELECT r.blind_name, COUNT(*) AS faced,
       SUM((NOT r.won)::int) AS killed_us,
       ROUND(100.0 * SUM((NOT r.won)::int) / COUNT(*), 1) AS kill_pct,
       ROUND(AVG(r.hands_used), 1) AS avg_hands_used
FROM rounds r
JOIN games g ON g.id = r.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH AND r.is_boss
GROUP BY r.blind_name ORDER BY kill_pct DESC;
```

### Discards and hands used, won vs lost rounds
```sql
SELECT r.ante, r.is_boss,
       ROUND(AVG(r.discards_used) FILTER (WHERE r.won), 1) AS disc_won,
       ROUND(AVG(r.discards_used) FILTER (WHERE NOT r.won), 1) AS disc_lost,
       ROUND(AVG(r.hands_used) FILTER (WHERE r.won), 1) AS hands_won,
       ROUND(AVG(r.hands_used) FILTER (WHERE NOT r.won), 1) AS hands_lost
FROM rounds r
JOIN games g ON g.id = r.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH
GROUP BY r.ante, r.is_boss ORDER BY r.ante, r.is_boss;
```

### Blind skip vs select
```sql
SELECT gbd.is_boss, gbd.action, g.win, COUNT(*) AS decisions,
       ROUND(AVG(gbd.money_at_decision), 1) AS avg_money,
       ROUND(AVG(gbd.joker_count), 2) AS avg_jokers
FROM game_blind_decisions gbd
JOIN games g ON g.id = gbd.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH
GROUP BY gbd.is_boss, gbd.action, g.win ORDER BY 1, 2, 3;
```

## Jokers

### Presence and win correlation
```sql
WITH jg AS (
    SELECT gj.joker_name, COUNT(DISTINCT gj.game_id) AS games_with,
           COUNT(DISTINCT gj.game_id) FILTER (WHERE g.win) AS wins_with
    FROM game_jokers gj
    JOIN games g ON g.id = gj.game_id JOIN batches b ON b.id = g.batch_id
    WHERE b.batch_number = $BATCH
    GROUP BY gj.joker_name
), t AS (
    SELECT COUNT(*) AS n, SUM(g.win::int) AS w
    FROM games g JOIN batches b ON b.id = g.batch_id WHERE b.batch_number = $BATCH
)
SELECT jg.joker_name, jg.games_with,
       ROUND(100.0 * jg.games_with / t.n, 1) AS appear_pct,
       ROUND(100.0 * jg.wins_with / NULLIF(jg.games_with, 0), 1) AS win_rate_with,
       ROUND(100.0 * t.w / t.n, 1) AS baseline_win_rate
FROM jg, t ORDER BY jg.games_with DESC LIMIT 30;
```

### Offered vs bought (shop jokers)
```sql
WITH offered AS (
    SELECT e->>'label' AS label, COUNT(*) AS times_offered
    FROM game_shop_offers gso
    JOIN games g ON g.id = gso.game_id JOIN batches b ON b.id = g.batch_id
    CROSS JOIN LATERAL jsonb_array_elements(gso.items) e
    WHERE b.batch_number = $BATCH AND e->>'set' = 'JOKER'
    GROUP BY 1
), bought AS (
    SELECT gj.joker_name AS label, COUNT(*) AS times_bought
    FROM game_jokers gj
    JOIN games g ON g.id = gj.game_id JOIN batches b ON b.id = g.batch_id
    WHERE b.batch_number = $BATCH AND gj.buy_ante IS NOT NULL
      AND (gj.source IS NULL OR gj.source = 'shop')
    GROUP BY 1
)
SELECT o.label, o.times_offered, COALESCE(bo.times_bought, 0) AS times_bought,
       ROUND(100.0 * COALESCE(bo.times_bought, 0) / o.times_offered, 1) AS buy_rate_pct
FROM offered o LEFT JOIN bought bo USING (label)
WHERE o.times_offered >= 10
ORDER BY o.times_offered DESC LIMIT 30;
```
`times_offered` counts every roster snapshot (rerolls re-count a joker still on the shelf).

### Buy rate, batch A vs B
```sql
WITH totals AS (
    SELECT b.batch_number, COUNT(*) AS n
    FROM games g JOIN batches b ON b.id = g.batch_id
    WHERE b.batch_number IN ($BATCH_A, $BATCH_B) GROUP BY 1
), jr AS (
    SELECT b.batch_number, gj.joker_name, COUNT(DISTINCT gj.game_id) AS games_with
    FROM game_jokers gj
    JOIN games g ON g.id = gj.game_id JOIN batches b ON b.id = g.batch_id
    WHERE b.batch_number IN ($BATCH_A, $BATCH_B) GROUP BY 1, 2
)
SELECT jr.joker_name,
       ROUND(100.0 * SUM(jr.games_with) FILTER (WHERE jr.batch_number = $BATCH_A) / MAX(t.n) FILTER (WHERE t.batch_number = $BATCH_A), 1) AS pct_a,
       ROUND(100.0 * SUM(jr.games_with) FILTER (WHERE jr.batch_number = $BATCH_B) / MAX(t.n) FILTER (WHERE t.batch_number = $BATCH_B), 1) AS pct_b
FROM jr JOIN totals t ON t.batch_number = jr.batch_number
GROUP BY jr.joker_name
ORDER BY MAX(jr.games_with) DESC LIMIT 30;
```

### Keep duration
```sql
SELECT gj.joker_name, COUNT(*) AS bought,
       SUM((gj.sell_ante IS NOT NULL)::int) AS sold,
       ROUND(AVG(COALESCE(gj.sell_ante, g.final_ante) - gj.buy_ante), 2) AS avg_antes_held
FROM game_jokers gj
JOIN games g ON g.id = gj.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH AND gj.buy_ante IS NOT NULL
GROUP BY gj.joker_name HAVING COUNT(*) >= 5
ORDER BY bought DESC LIMIT 30;
```

### Held at death
```sql
SELECT gj.joker_name, COUNT(*) AS times_held_at_death
FROM game_jokers gj
JOIN games g ON g.id = gj.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH AND NOT g.win AND gj.in_final_roster
GROUP BY gj.joker_name ORDER BY 2 DESC LIMIT 20;
```

### Scaling final values, wins vs losses
```sql
SELECT gj.joker_name, g.win, COUNT(*) AS n,
       ROUND(AVG(gj.final_chips)::numeric, 1) AS chips,
       ROUND(AVG(gj.final_mult)::numeric, 1) AS mult,
       ROUND(AVG(gj.final_xmult)::numeric, 2) AS xmult
FROM game_jokers gj
JOIN games g ON g.id = gj.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH AND gj.in_final_roster
  AND (gj.final_chips IS NOT NULL OR gj.final_mult IS NOT NULL OR gj.final_xmult IS NOT NULL)
GROUP BY gj.joker_name, g.win ORDER BY gj.joker_name, g.win;
```

## Shop, packs, tags

### Buys by ante and item type
```sql
SELECT se.ante, se.item_type, COUNT(*) AS buys, ROUND(AVG(se.cost), 1) AS avg_cost
FROM game_shop_events se
JOIN games g ON g.id = se.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH AND se.event_type = 'buy'
GROUP BY se.ante, se.item_type ORDER BY se.ante, buys DESC;
```

### Reroll buckets vs win rate
```sql
SELECT CASE WHEN g.rerolls = 0 THEN '0' WHEN g.rerolls <= 5 THEN '1-5' ELSE '6+' END AS bucket,
       COUNT(*) AS games, ROUND(100.0 * SUM(g.win::int) / COUNT(*), 1) AS win_pct,
       ROUND(AVG(g.final_ante), 2) AS avg_ante
FROM games g JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH
GROUP BY 1 ORDER BY 1;
```

### Packs opened by kind, picks vs skips
```sql
SELECT gpo.items->0->>'set' AS kind, COUNT(*) AS opened, ROUND(AVG(jsonb_array_length(gpo.items)), 1) AS avg_size
FROM game_pack_offers gpo
JOIN games g ON g.id = gpo.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH
GROUP BY 1 ORDER BY 2 DESC;

SELECT se.event_type, COUNT(*) FROM game_shop_events se
JOIN games g ON g.id = se.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH AND se.event_type IN ('pick', 'skip') GROUP BY 1;
```
Kind from the first card's set: PLANET, TAROT, SPECTRAL, JOKER (Buffoon), DEFAULT/ENHANCED (Standard). For which option was picked from which pack, use game_decisions (kind = 'pack').

### Tags
```sql
SELECT gt.tag_key, COUNT(*) AS times,
       ROUND(100.0 * SUM(g.win::int) / COUNT(*), 1) AS win_pct_when_held
FROM game_tags gt
JOIN games g ON g.id = gt.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH
GROUP BY gt.tag_key ORDER BY times DESC;
```

## Economy

### Money curve
```sql
SELECT s.ante, ROUND(AVG(s.money), 0) AS avg_money, MIN(s.money), MAX(s.money),
       ROUND(AVG(s.deck_size), 0) AS avg_deck
FROM game_ante_snapshots s
JOIN games g ON g.id = s.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH
GROUP BY s.ante ORDER BY s.ante;
```

### Money by source
```sql
SELECT ge.source, SUM(ge.dollars) AS dollars,
       ROUND(100.0 * SUM(ge.dollars) / SUM(SUM(ge.dollars)) OVER (), 1) AS pct
FROM game_earnings ge
JOIN games g ON g.id = ge.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH
GROUP BY ge.source ORDER BY dollars DESC;
```

### Money per joker
```sql
SELECT ge.joker_key, COUNT(DISTINCT ge.game_id) AS games_with, SUM(ge.dollars) AS total,
       ROUND(SUM(ge.dollars)::numeric / COUNT(DISTINCT ge.game_id), 1) AS per_game,
       ROUND(AVG(ge.dollars)::numeric, 2) AS per_payout
FROM game_earnings ge
JOIN games g ON g.id = ge.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH AND ge.joker_key IS NOT NULL
GROUP BY ge.joker_key ORDER BY total DESC;
```

### Strategy by ante
```sql
SELECT s.ante, s.strategy, COUNT(*) AS games
FROM game_ante_snapshots s
JOIN games g ON g.id = s.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH
GROUP BY s.ante, s.strategy ORDER BY s.ante, games DESC;
```

## Hands

### Hand type by ante
```sql
SELECT hs.ante, hs.hand_type, COUNT(*) AS plays, ROUND(AVG(hs.total_score), 0) AS avg_score
FROM game_hand_scores hs
JOIN games g ON g.id = hs.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH
GROUP BY hs.ante, hs.hand_type ORDER BY hs.ante, plays DESC;
```

## Decisions

### Greedy vs explore counts
```sql
SELECT gd.kind, gd.policy, gd.continuation, COUNT(*) AS n,
       SUM((gd.error IS NOT NULL)::int) AS errors
FROM game_decisions gd
JOIN games g ON g.id = gd.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH
GROUP BY 1, 2, 3 ORDER BY 1, 2, 3;
```

### Chosen shop plan vs runner-up margin
```sql
SELECT gd.policy,
       gd.detail->'candidates'->0->>'desc' AS chosen,
       (gd.detail->'candidates'->0->>'value')::float AS chosen_value,
       (gd.detail->'candidates'->1->>'value')::float AS runner_up_value,
       gd.detail->'budget'->>'phase' AS phase
FROM game_decisions gd
JOIN games g ON g.id = gd.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH AND gd.kind = 'shop' AND NOT gd.continuation
LIMIT 50;
```

### Pack picks: rule and reason
```sql
SELECT gd.detail->>'rule' AS rule, gd.policy, (gd.chosen_idx IS NULL) AS skipped, COUNT(*)
FROM game_decisions gd
JOIN games g ON g.id = gd.game_id JOIN batches b ON b.id = g.batch_id
WHERE b.batch_number = $BATCH AND gd.kind = 'pack'
GROUP BY 1, 2, 3 ORDER BY 4 DESC;
```

## Drill-down

### One game, action by action
```sql
SELECT seq, game_state, action_type, ante, blind_name,
       chips_before, chips_after, money_before, money_after, detail
FROM game_actions WHERE game_id = $GAME_ID ORDER BY seq;
```

### One game's decisions
```sql
SELECT seq, kind, policy, chosen_idx, action, money_before, money_after, error, detail
FROM game_decisions WHERE game_id = $GAME_ID ORDER BY seq;
```
