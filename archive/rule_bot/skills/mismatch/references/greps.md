# Grep recipes (Git Bash)

Replace `<N>` with the batch number. Only `MISMATCH(diff=` matches real mismatches.

```bash
# per-instance totals
for p in bot_log/*/scoring_<N>.log; do
  echo "$p total=$(grep -c 'est=' $p) real=$(grep -c 'MISMATCH(diff=' $p) noise=$(grep -c MISMATCH_NOISE $p)"
done

# summary lines
grep -h "MISMATCH(diff=" bot_log/*/scoring_<N>.log | head -50

# with the forensic dump (next ~25 lines)
grep -h -A25 "MISMATCH(diff=" bot_log/*/scoring_<N>.log

# only those involving a joker (name as shown in the jokers: [...] field)
grep -h "MISMATCH(diff=" bot_log/*/scoring_<N>.log | grep "The Idol"

# over-estimates (actual < est)
grep -h "MISMATCH(diff=-" bot_log/*/scoring_<N>.log | head -30

# biggest over-estimates
grep -ho "MISMATCH(diff=-[0-9]*" bot_log/*/scoring_<N>.log | sort -t- -k2 -n -r | head -10

# one hand type
grep -h "MISMATCH(diff=" bot_log/*/scoring_<N>.log | grep "^[0-9:]* Flush \["

# jokers on real mismatch lines
grep -h "MISMATCH(diff=" bot_log/*/scoring_<N>.log | grep -o "jokers: \[[^]]*\]" | sort | uniq -c | sort -rn | head -20
```

## Across batches

```bash
for b in 173 174 175 176 177; do
  echo "=== $b"; grep -A10 "## Scoring Accuracy" bot_log/stats_output/batch_$b.md | grep -E "Mismatches|Avg diff|bias"
done
```
Rotated batches live in `bot_log/archive/batch_NNN/` (logs renamed `scoring_<port>_NNN.log`, report alongside).
