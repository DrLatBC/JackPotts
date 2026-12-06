# A bigger model, taught by u98

Status: steps 1 and 2 done, step 3's win check passed (2026-12-06; results under step 3). Tyler approved the plan with its recommendations: 160 x 3, 10,000 games with a quarter sampled, and a 128 x 2 control. Still to measure in step 3: the last-hand top-play share and the input weight sizes. Step 4, PPO from the 160 x 3, waits for Tyler's go.

## Problem

The model is width 128 x 2 layers, 609,561 weights. Training from cardsense's start (u39) to u98 added +2.7 ± 0.65 win points on the 5,000 check seeds (71.3% against 68.6%). The inputs that came with it are barely used:

| Weights | Mean size |
|---|---|
| `token_in` (the old item inputs) | 0.134 |
| `play_in` (each play's kernel score) | 0.0077 |
| `hand_embed` (each play's hand type) | 0.0047 |
| `text_in` (card text) | 0.0020 |

They started at zero and every update may move the policy only 0.005 (`--target-change`), so 59 updates moved them very little. On the last hand u98 still passes over the best play: forcing the top play there turned 13 of 491 seeds from loss to win and none the other way.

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

Play speed, one CPU process, same 200 seeds, with the Jackdaw fork: u98 1,209 steps/s, 160 x 3 1,053. Not measured with 8 workers.

### 4. PPO from the new model

The new model's save goes to `rl/data/models/<name>.pt`, and a Train tab run starts from it like any copy: branches, GPU, the usual options. Its drift penalty and "vs u0" line then measure against the distilled copy. This step waits for Tyler.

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
