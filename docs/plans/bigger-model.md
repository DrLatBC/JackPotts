# A bigger model, taught by u98

Status: steps 1 and 2 done, step 3 measured and passed (2026-12-06; results under step 3). Tyler approved the plan with its recommendations: 160 x 3, 10,000 games with a quarter sampled, and a 128 x 2 control. Step 4's first run, `big160`, was stopped by Tyler at update 13 to train with more inputs (step 5).

## Problem

The model is width 128 x 2 layers, 609,561 weights. Training from cardsense's start (u39) to u98 added +2.7 ± 0.65 win points on the 5,000 check seeds (71.3% against 68.6%). The inputs that came with it are barely used:

| Weights | Mean size |
|---|---|
| `token_in` (the old item inputs) | 0.134 |
| `play_in` (each play's kernel score) | 0.0077 |
| `hand_embed` (each play's hand type) | 0.0047 |
| `text_in` (card text) | 0.0020 |

They started at zero and every update may move the policy only 0.005 (`--target-change`), so cardsense's 98 updates moved them very little. On the last hand u98 still passes over the best play: forcing the top play there turned 13 of 491 seeds from loss to win and none the other way.

Masking each mistake was ruled out (Tyler). Instead: a fresh network about twice the size learns to copy u98 with no cap on how far each weight moves, so the new inputs get their full weight from the start, then trains on in PPO from there.

## Prior run: b187_w256

This has been tried once, from the bot (2026-11-16). `b187_w256` was 4 layers x width 256 on the same 23,500 bot games as b187. It agreed with the bot more (whole action 84.8% against 80.4%, cards 73.1% against 67.1%), and on 5,000 fresh seeds it won 5.7% against 4.5%, +0.22 ante a seed (s.e. 0.03). So a bigger copy of the same teacher played better.

It was also slower to play: 1,780 steps/s against b187's 3,050, one process, PC idle.

## Shape

Counts from `Policy(width, layers, heads)` as the code stands:

| Shape | Weights | Transformer part |
|---|---|---|
| 128 x 2, 4 heads (u98) | 609,561 | 264,960 |
| 128 x 4, 4 heads | 874,521 | 529,920 |
| **160 x 3, 4 heads** | **1,106,745** | **619,680** |
| 192 x 2, 4 heads | 1,246,105 | 594,048 |
| 160 x 4, 4 heads | 1,313,305 | 826,240 |

Recommended: **160 x 3**. The third layer gives each card and joker one more round of reading the others, which is where joker-on-joker and joker-on-card interactions live. The extra width gives every token more room for what it carries.

`Policy` already takes width, layers and heads, and saves them in its config, so `load_model`, PPO, the stream and the panel load any shape with no change.

## Steps

### 1. Record u98's games

New `rl/record.py`. It plays u98 on its own seed series, so none overlaps the evaluation seeds or the check seeds (`RLE-…`), and writes every decision to shards with `dataset.ShardWriter`. Each decision is stored with the view as the model saw it, including the new inputs, and the move u98 made. Games are cut, stepped and ordered on a `Table`, as in self-play. Workers go through `rl.parallel.Workers` on `.venv-rl`.

- Output: `rl/data/distill/u98/shard_*.npz`. The last 500 games are held out for agreement.
- The old bot shards can't be used: they predate the new inputs and read them as zeros.
- Measured on 200 games (8 workers, 2026-12-06):
  - 280 decisions per game (greedy 279, sampled 286) at 2,731 decisions/s, so 10,000 games is ~2.8M decisions and ~17 minutes.
  - On disk: 122 bytes per decision, ~340 MB for 10,000 games.
  - In memory: about 10 KB per decision once loaded and prepared. 4.4 KB is arrays, the largest being the play scores at 1.3 KB; `Prepared` adds ~6 KB.
    - All 10,000 games is ~29 GB of the PC's 64 GB. `--games` trains on fewer.
  - Sampled u98 games won 76% (50 games) against greedy's 78% (150). Drawing moves costs u98 little, unlike b187 (3.0% against 5.2%).

### 2. Teach the new model (distillation)

Extend `rl/train.py` instead of writing a second trainer. It already does training from scratch, the warm-up and cosine schedule, held-out agreement and checkpoints.

- `--teacher PATH` changes the loss. The model learns u98's whole spread of preferences at each decision, not only its pick: a near-tie between two plays teaches "these two are close", where copying the pick teaches "this one, always".
  - Per head, the loss is how far the student's probabilities are from the teacher's (KL divergence), along the move the teacher made. That move is the one stored in the shard, so teacher and student score the same move type, the same item and the same legal card sets.
  - The teacher's probabilities are computed on the fly each batch. Its pass needs no gradients, so it costs about a third of a training step.
  - Nothing extra is stored on disk.
- Value head: it learns u98's value prediction for each state (squared error), at a small weight. Branch runs don't use the value head, so this is only so it doesn't start blank.
- New flags:
  - `--heads` beside `--width` and `--layers`.
  - `--device` for the GPU, as in `rl.ppo`. b187_w256's 4 epochs took 7h22m on the CPU, and GPU learning was 6x faster than CPU in the PPO measurement.
- Held out: 500 greedy games (`recorded_heldout`), so held-out agreement means agreeing with the teacher's likeliest move. The report adds the teacher loss on them, next to the per-head and per-move-type agreement `rl.train` already prints.
- Speed: a GPU smoke run took 0.19 s a step with the teacher's pass (160 x 3, batch 512, the 200 probe games, CPU busy recording). That puts one epoch of 2.8M decisions at about 17 minutes. Unverified at full size.

Run from the repo root on `.venv-gpu`:

```
.venv-gpu\Scripts\python.exe -m rl.train --shards rl\data\distill\u98 --teacher rl/data/ppo/cardsense/u00098.pt --width 160 --layers 3 --heads 4 --device gpu --name u98-160x3
```

### 3. Check it against u98

Both models play the same 5,000 check seeds, greedy, in the bot's play order, compared seed by seed (`eval_compare.compare`).

- **Pass:** within one win point of u98 (±0.65 is the noise at 5,000 seeds).
- **Also measured:**
  - top-play share on the last hand, against u98's (`playgap.py`)
  - mean weight size of `play_in`, `hand_embed` and `text_in` against `token_in`, as in the table above
  - play speed: steps/s on one process and decisions/s with 8 workers, against u98

**Results (2026-12-06).** Held-out agreement with u98 on 500 greedy games (139,617 decisions), then the 5,000 check seeds, endless:

| | 160 x 3 | 128 x 2 control | u98 |
|---|---|---|---|
| Whole move agreed | 93.8% | 93.2% | |
| Cards agreed | 89.0% | 87.9% | |
| Teacher loss | 0.141 | 0.169 | |
| Training time (GPU) | 3,918 s | 3,762 s | |
| Won, 5,000 seeds | 71.72% | 71.32% | 71.30% |
| Against u98 | +0.42 ± 0.62 | +0.02 ± 0.64 | |

Both pass. The bigger size shows no measurable gain in wins yet. The saves are `rl/data/models/u98-160x3.pt` and `u98-128x2.pt`.

Mean weight size of the inputs:

| Weights | u98 | 160 x 3 | 128 x 2 control |
|---|---|---|---|
| `token_in` | 0.134 | 0.151 | 0.155 |
| `play_in` | 0.0077 | 0.187 | 0.202 |
| `hand_embed` | 0.0047 | 0.226 | 0.253 |
| `text_in` | 0.0020 | 0.086 | 0.093 |

The last hand of a round, greedy on check seeds 1 to 1,000, by the kernel's expected score:

| | u98 | 160 x 3 | 128 x 2 control |
|---|---|---|---|
| Last hands | 1,066 | 1,063 | 1,109 |
| Played the top play | 66.5% | 67.6% | 69.4% |
| Passed over a play that reaches the target for one that doesn't | 47 | 47 | 45 |

So the students weigh the new inputs but copied u98's last-hand mistakes with the rest. Fixing those is PPO's job.

Play speed with the Jackdaw fork: one CPU process, same 200 seeds, u98 1,209 steps/s and 160 x 3 1,053; 8 workers, 1,000 sampled games each, u98 5,105 decisions/s and 160 x 3 4,319.

### 4. PPO from the new model

The new model's save goes to `rl/data/models/<name>.pt`, and a Train tab run starts from it like any copy. Its drift penalty and "vs u0" line then measure against the distilled copy. This step waits for Tyler.

Planned run, `big160`: cardsense's settings with only the start changed, so the two runs compare.

| Setting | Value |
|---|---|
| Start | `u98-160x3` |
| Method | same seed, 4 plays of each, 2,048 games per step |
| Change, beta | 0.005, 0.1 |
| Points | win bonus 0, endless 1, overkill 0.2 weighted by ante |
| Deck, stake | Blue, White |
| Play, learning | 4 CPU workers (Tyler uses the PC while it runs), GPU |
| Hours | 10, an evaluation of 1,000 games every half hour, final check on 5,000 seeds |

Same seed, not branches: cardsense and the six runs before it used it and each ended above its start on the 5,000 check seeds (+3.6, +2.4, +0.7, +1.1, +0.8, +0.2, then cardsense's +2.7, each ± about 0.65).

Expected: about 260 s of play per update (4 workers play the 160 x 3 at 2,577 decisions/s, 500 sampled games, PC in use) and 100 to 130 s of learning (not measured), so 90 to 100 updates in 10 hours. Cardsense did 98 with 8 workers before the Jackdaw fork.

How to read the final check, against the run's own start (± about 0.65):

- +2 or more: the bigger model is still climbing. Extend it.
- Between: extend once, then decide.
- Under +0.7: no clear gain. Run the same 10 hours from `u98-128x2` to tell whether size is the limit or training is.

`big160` ran 1.5 hours. Its update 13 (kept as `rl/data/models/big160-u13.pt`) won 72.88% of the 5,000 check seeds: +1.16 ± 0.62 against `u98-160x3`, +1.58 ± 0.64 against u98.

### 5. A student with the inputs the model lacked

An audit of what the model sees found that it picked the kind of move (play, discard, use...) without its plays' scores, and lacked skip and held tags, jokers' live numbers, shop playing cards' faces, pack picks and The Fool's card. On 300 greedy games of `u98-160x3`, on a round's last hand with discards left and a play expected to beat the blind, it discarded 181 times and played 94. How those rounds ended was not tracked, and the overkill points reward holding out for a bigger hand.

The inputs are in `rl/features.py` (`run_extras`, `live_values`, `shop_cards`) and `rl/model.py` (`best_plays`). Then, as steps 1 to 4 with `big160-u13` as the teacher:

1. Record 10,000 of its games, a quarter sampled.
2. Teach a fresh 160 x 3 its choices.
3. Check it on the 5,000 seeds against the teacher.
4. The 10-hour run from it, with `big160`'s settings.

Result: `inputs-160x3` won 72.82% of the 5,000 seeds against its teacher's 72.88% (-0.06 +/- 0.58 points). The 10-hour run from it, `inputs160`, played 84 updates.

Its final check: update 84 won 75.30% of the 5,000 seeds against 72.82% for its start, +2.48 +/- 0.60 points, mean final ante 8.18 against 8.09. The run doesn't separate what the inputs added from what training longer added. Its inputs had the face-down leak of step 7.

### 6. The rest of the game state

Every field of 995 real game states was changed one at a time, and the changes that left the network's inputs the same were listed. What a player knows and the model didn't is now in `rl/features.py` (`run_sight`, `item_extras`, `aims_on_offer`) and `rl/model.py` (`Policy.pile`):

- each upgraded card in the draw and discard piles as a whole card: rank, suit, enhancement, edition, seal, bonus chips, and for The Pillar whether it was played this ante (8.7 such cards per decision over 60 games of `big160-u13`)
- the edition and stickers of a joker in a pack, and a Negative consumable
- the target of a joker in the shop or a pack (The Idol, To Do List and the like)
- Cerulean Bell's forced card and the hand cards played this ante
- The Ox's hand, the Handy and Garbage Tags' payouts, Ectoplasm's next cost, the Small and Big Blind's targets, a round's hands and discards before a boss's effect, the cash-out, the voucher a shop has shown, bosses faced, whether the boss was rerolled, Gros Michel extinct, tag packs waiting, the run won, deck and stake

`rl/tests/test_sight.py` repeats the survey on built states. A field no input shows fails it unless the test lists why it needn't be seen. "Seen" means the inputs change, not that the network has learned to use it.

Saved policies load with zero weights on these inputs and play the same moves (100 games each of `big160-u13` and `u98-160x3`). A teacher that can't see them can't show a student how to use them, so learning them is up to PPO, from the step 5 run's last save or from a student of it.

### 7. Face-down cards

Under The House, The Wheel, The Mark and The Fish the inputs gave the face-down cards away: the play scores used their true faces, and the draw pile's counts and draw odds showed which cards were missing. On the 5,000 seeds `big160-u13` won 72.88% with the leak. With it hidden, the change was (+/- one standard error):

- -0.16 +/- 0.19 points when a play with a hidden card has no score
- -0.08 +/- 0.17 points when it has its average score over cards it could be

3,433 of the 5,000 games met a face-down card. Results measured with the leak therefore stand.

`rl/hidden.py` takes the second way. The piles are counted with the face-down cards, and those discarded face down, back in the draw pile. A play's score is its average over 12 hands drawn from that pile (only face cards under The Mark). A play that includes a face-down card goes in hand order. `rl/tests/test_hidden.py` exchanges a face-down card for another it could be and requires every input to stay the same. A view with face-down cards takes about 6.6 ms instead of 0.6.

`rl.convert` doesn't track cards discarded face down, so its examples count those as known.

### 8. A run with the inputs of steps 6 and 7

`sight160`: 6 hours from `inputs160`'s update 84, with `inputs160`'s other settings. Its final check compares it with that save, both playing with the new inputs and without the leak, so the start is played again instead of reusing its 75.30%.

## Open questions

1. **Which games to record:**
   1. Greedy u98 games only.
   2. Greedy, plus a share played with each move sampled from u98's probabilities.
   3. Sampled only.

   Recommend 2, at about a quarter sampled. Sampled games reach states u98's own line never does, where the student still needs the teacher's answer. Sampled b187 won 3.0% against 5.2% greedy, so those games end earlier.
2. **How many games:** recommend 10,000. b187 and b187_w256 each learned from 23,500 bot games. Rule of thumb: if held-out agreement is still rising at the last epoch, record more.
3. **Shape:** 160 x 3 as above. Also train a 128 x 2 student on the same games, as a control: it shows how much of any gain is the size and how much is the fresh start.

## Not changing

The inputs, the action space, PPO, branches, the boss-rule mask, play order, the stream. A fresh `Policy` still starts `text_in`, `hand_embed` and `play_in` at zero. That doesn't hold them back here: their gradients are not zero, and distillation has no per-step cap.
