# Release notes

## Unreleased

- The learning code reads Jackdaw's private attributes in one module, `rl/jackdaw_access.py`: the observation, mask and state in one engine call (`env_view`), the raw snapshot, the hands' this-round play counts, and copying an environment or setting it to a game (`copy_env`, `attach`). A Jackdaw upgrade that renames one raises `JackdawAPIError` naming the installed version instead of breaking features, masks or playback elsewhere. The blind is read through Jackdaw's public `Game.blind`, and a test's game copy through `Game.clone`. Checked old code against new on 60 seeded games played by b187 (7,665 decisions, 414 environment copies): every observation, mask, state, extra column, play preview and snapshot matched, and 1,000 stored games (179,462 steps) played back identically.
- The rule bot is retired and archived in `archive/rule_bot/`: its engine, rules and policies, the supervisor and the panel's Batches tab, `stats/`, the batch scripts, its tests and live-game integration scripts, and its docs and skills (knobs, mismatch, tune). The control panel has Train and Stream only. What the model uses stays in `src/balatro_bot/`: the state adapter, round context and search, the kernel scorer, play order, jobs and the stream. `jobs` lost the batch job, its pause request and command queue; `game_server` keeps only `LiveGame`; `config.SupervisorConfig` is `config.GameInstall`; the `balatro-bot` command and the `runtime` extra are gone.
- A learning run's three ways of collecting an update's games are game sources (`rl/sources.py`: `Branches`, `SameSeed`, `ValueHead`), picked from the run's options by `for_run`. Each plays, judges the moves and hands `rl.ppo.train` one update's learning material (`collect`), saves its own state and files (`save`: next seed, next big start, the start pool, `decisions.jsonl`) and stops its workers (`close`); `train` no longer branches on the method. Branch and same-seed play workers share one process runner (`rl.parallel.Workers`); each keeps its own message. `copy_logp`, `seed_share` and `explained` moved from `rl.ppo` to `rl.sources`. Nothing a run saves changed. Checked with seeded short runs of each source through `rl.ppo train`, old code against new: branches with 1 and 2 workers, with and without the start pool; same seed with 1 and 2 workers, by PPO passes and by single steps; value head by passes and by single steps; five of them stopped and resumed. Every log line (fields, values and order, timings aside), `state.json`, `latest.pt`, `optim.pt`, `starts.json.gz`, `decisions.jsonl` and the printed lines were identical (55 files), as were two runs of the old code.
- The model's plays go out in the order the bot's round search gives (`rl.ordering.bot_order` asks `RoundContext.from_snapshot(...).search.order`) instead of a second copy of the round's settings, so a setting the round search gains reaches the model's plays too. About 0.5 ms more on each play whose order can change, about 0.25% of a training game; the quick check that skips plays no joker or card can reorder stays (it saves about 90 ms a game and missed none of 14,706 skipped plays). Checked on 400 batch-186 games (17,382 plays): the same cards played, the same hand after the reorder and the same score, old code against new.
- The control panel's Train tab decides what it shows in one module, `src/balatro_bot/train_view.py` (no Tk): which learning run it follows, the form's values and enabled fields, Start / Resume / Stop, the note, the stat cards and their notes, the card tips, the compact line, the tray message when a run stops playing, and the new-run checks. `TrainTab` only draws it, and the rules are tested from plain run rows and a fake disk (`tests/test_train_view.py`). `learning.follow`, which nothing called and which differed from the tab's rule, is gone. Visible: with two learning runs playing and none picked, the tab shows the newer one (it picked either at random), and two tray messages in one refresh come in run list order. Checked with a script driving the real tab in a hidden window through 46 scenarios (156 steps: the new-run form, every phase with and without a save to resume, checks and comparisons, follow and pin, launches, tray messages), recording every widget, the form, the tips and what each button does: identical except those two changes.
- The stream launcher takes its game and its player (`stream.run(args, game, player)`; by default the visible, unlocked `LiveGame` and `stream.Player` running `rl.stream`), so its tests hand it stand-ins instead of patching the game server's save folder, install paths, unlock-all and port check. Starting a child that prints into a log and reading a log's last line are one each in `jobs.py` (`jobs.start`, `jobs.tail`), used by `Job.spawn`, `Job.console_tail` and the stream. Checked with a script that drives the old and new launcher through eleven endings (stop before the game opens, the game exiting or never opening, a stopped player, a player dying with and without output, the game window closed, a stop timing out, a taken overlay port, a player that fails to start, no `--follow`), faking only processes, the port check and the clock: every process started, status written, kill, exit code and file left was identical.
- The control panel shows a job it just started through one rule, `jobs.Launch` (Train, Stream and Batches tabs): starting while the process runs, failed with its last printed line once it exits before its first status, then the job's own status. The Batches tab now keeps the supervisor's process too, so a supervisor that dies at startup shows `failed` with its error at once instead of "starting" for a minute and then the old status; a resume that dies leaves the batch paused. A stop or pause asked while a job is starting shows as stopping / pausing at once (`Job.status`), and `supervisor --finish-paused` claims the batch as stopping. Starting any job asks about each other one playing, so a learning run now asks about the stream and the stream about learning runs. One phase colour map (`JOB_COLOURS`). Checked with a scripted run of each tab through launch, failure before status, claim, running, stop and pause, pausing, ending a paused batch and a dead supervisor: identical except those changes and that starting a stream keeps the deck and model just picked instead of showing the last stream's until the first status.
- Which moves the model may make is one module (`rl/legal.py`): the card selections a play, discard, consumable or pack card allows (bounds, Aura's one card without an edition, Cerulean Bell's forced card), the boss mask, and the stream's refused moves. Conversion (`check`), the tests (`card_sets`) and training and play (`selections`) all go through one rule; before, it was written three times and the Aura rule twice. The boss mask now covers The Psychic: the model never plays fewer than five cards against it while a five-card play exists, so self-play, evaluation and the stream play differently there. Conversion knows the boss mask too: a bot play the boss scores 0 while another play scores is kept for playback and flagged `BOSS_ZEROED`, and imitation training leaves it out instead of stopping on it. In 600 re-converted replays that was 203 bot plays, 198 of them fewer than five cards against The Psychic (in 76 games), 5 against The Mouth. The saved shards predate the boss mask and still hold those plays unflagged until they are converted again. Checked on those 600 replays (111,210 decisions, 127,703 card-selecting moves) and 74,652 stored examples from 6 shards, old code against new: every selection, mask and check matched except The Psychic's plays and the flagged bot plays.
- The model's moves go through one interface (`rl/model.py`). How likely the policy finds a move (its log-probability) comes from one pass through its three heads (`Heads`), whether the policy picks the move or is given it: `act`, `choose`, `weigh` and `complete` for play, `heads` (imitation) and `scored` (PPO) for learning, which moved here from `rl.train` and `rl.ppo`. `complete` now fills in a move given only its type, so branch play's forced moves no longer reach into the model's private code. Checkpoints are saved and loaded here too (`save_model`, `load_model`, `save_optimizer`, `load_optimizer`), so ppo no longer imports the imitation trainer, and a `Policy` knows its own settings (`config`): new saves record width, layers, heads and dropout. Existing `latest.pt`, `u#####.pt`, `start.pt` and `optim.pt` files load unchanged. Checked on cardsense's `latest.pt`, `u00098.pt` and `optim.pt` and s2's older `start.pt`, before and after: loaded weights and optimizer moments, learning's log-probabilities, entropy and values, likeliest and seeded drawn moves, `weigh`, filled-in and forced moves, self-play, branch play, one PPO update, one `one_step` and 12 imitation steps were all identical.
- A learning run's folder is one module (`src/balatro_bot/run_folder.py`, `RunFolder`): every file's path (log, state, saves, evaluations, final checks, start pool and the rest) and the readers for the log, the state and the evaluation files. ppo, the noise-scale measurement, the panel and the dashboard uploader all go through it, and tests move the folder by patching `run_folder.ROOT` alone. The log's long names ("points per finished game", "agreement with copy") are shortened in one place, `run_folder.numbers`, and the panel's charts now use the same "points per game" name as the run list. Checked on all 37 run folders: run list rows, chart history, a resumed run's first numbers, evaluation summaries and every payload the uploader sends were identical. Also: a resumed run's first status and the run list skip a half-written last log line instead of failing on it or showing nothing.
- A learning run's options are one table (`src/balatro_bot/train_options.py`): each `rl.ppo train` option is a row with its flag, ppo's default (what a run that never set it plays with), the panel's default or fixed value, its method, its run-settings label and its Train tab field, tip, range and check. ppo's parser and status, the panel's new-run and Resume commands, the run settings in the run list and the Train tab's fields are all built from it. Checked on every saved run and on new runs of each method and device: identical commands, parsed arguments and settings, except four runs saved before games per step existed (`s2-beta003`, `s2-beta01`, `s2-beta03`, `s2-hour`), which now show and resume at 0 (the learning passes they played) instead of 1024. Also visible: a same-seed run's STARTS and POOL fields are greyed out like DECISIONS, the status names the run's change limit, and a field that isn't a number names itself in the error.
- Self-play, evaluation and branch training play each game on a table (`rl/table.py`), which puts plays in the bot's order, ends a game on a refused move, no legal action, a step the engine can't take or the step limit, counts points (`Reward`: win bonus, endless bonus, overkill, overkill by ante, built once per learning run) and writes the end-of-run row. The same seeds played on the old and new code gave identical moves, points and rows, except: training rows of games won into endless mode now carry `endless ante` and `endless cut` as evaluation rows do; evaluation `steps` count a game played into endless mode to its end, not to its win, so they match the stream's; self-play and branch cut text reads `not ported: ...` as evaluation's does; and the noise-scale measurement now counts overkill by ante when the run uses it.
- Held cards and Red Seals score as in the game. A held card's Red Seal repeats what it does (Steel, Baron, Shoot the Moon, Raised Fist), as Mime does; plays without jokers now count Red Seals and held Steel cards; and the jokers that read held cards act in joker order, so Raised Fist left of Baron adds before Baron multiplies. Checked against Jackdaw on 130,800 plays from 600 random hands heavy in seals and Steel, with and without those jokers, copies and Hanging Chad: every play matched in its best order (34,326 of 65,400 differed before). 151 saved kernel answers changed with it.
- Scoring in debt: Bootstraps adds Mult only while money is $5 or more, and Bull adds Chips only while money is above $0, as in the game. The kernel used to add negative amounts in debt (Credit Card, or The Tooth taking money for each card played), so those hands scored below what the game gives.
- The model now sees scoring, jokers, the deck and the coming boss (`rl.features.view_from`, after AnteZero's inputs): every legal play scored by the bot's kernel search (`rl/scoring.py`: hand type, chips, mult, total, scoring cards, chips still needed; chance effects at their expected value), fed to each card selection in the card head as its hand type and score; per hand and pack card, the suits it counts as (Wild, Smeared), face under Pareidolia, and whether it is The Idol's card, Mail-In Rebate's rank, Ancient Joker's or Castle's suit while that joker is held; per joker its target suit, rank or poker hand (To Do List); the draw pile by rank and suit, enhancement, edition and seal; this ante's boss and its target until it is beaten; and a text embedding of every card's description (`rl/text.py`, built once from the player's own Balatro.exe with all-MiniLM-L6-v2 into `rl/data/text_embeddings.npz`; the game's text is never stored). Each new input enters through weights that start at zero, so a saved network loads and plays exactly as it did (u39 played the same 200 games before and after); older example shards read them as zeros. u39 picked the top-scoring play 73.1% of the time on 500 check seeds, and played a Pair where a Straight or Flush was best in 2.5% of plays.
- Same-seed play and evaluations run over WORKERS processes (`rl.parallel.ParallelSelfPlay`, `play_split`; every method now, default 1), each on `.venv-rl`'s Python on the CPU, whole seeds per worker. The new inputs cost about 2 ms a decision in Python (the game snapshot and the kernel search); 8 workers play about 1,750 decisions a second, 12 about 2,100.
- GPU learning runs: the Train tab's DEVICE field (`rl.ppo train --device gpu`) plays and learns on an AMD Radeon through AMD's ROCm build of PyTorch in `.venv-gpu` (setup in installation.md). The model, its copy and the optimizer live on the GPU; inputs follow the model (`Prepared.tokens(idx, device)`); sampled draws stay on the CPU generator; saves are CPU tensors, so `.venv-rl` and the stream load them as before. A same-seed GPU run plays 128 seeds at once instead of 32 (`learning.GPU_SEEDS`; only how many play side by side). On the RX 6900 XT one 2,048-game update learned in 75 s against 465 s on the CPU, with play unchanged at about 400 s; a network the size of AnteZero's (d384 x 8, 11M weights) learns and plays on the GPU at about the speed today's 0.54M one does on the CPU. Branch runs' play workers stay on the CPU. BY ANTE is now an unlabelled checkbox inside the OVERKILL cell, so DEVICE fits the row.
- Twitch bot for the stream (`balatro_bot/twitch.py`, `balatro_bot/obs.py`), off until turned on in the Stream tab's Twitch window. It only reads the stream's files. Chat commands: !run, !why, !record, !best, !model, !commands, each with a 10-second cooldown. It posts a line when a run is won and when a run ends, switches OBS to a between-runs scene for a set number of seconds after each run, and fills the stream title from a template after each run. It logs in with Twitch's device code from the Twitch window, to the account whose channel it chats in.
- Shop branches removed (`rl/shop_branches.py`, with `VOUCHER_PAIRS` and `VOUCHER_CONFLICTS`, which only they read). Every training run with them lost to its start on the 5,000-seed check (day6 -3.2 points, night6v2 -5.7, night7 -3.1, night8 sliding 57.9 to 51.1% by u6 at 120,000 decisions a step), and the runs before them gained (night4v2 +2.3, night5 +1.3). Branch training keeps draws, forced moves and seal branches; a branch is now one move, then the policy.
- Parallel branch play (`rl/parallel.py`): a branch run's play can split over WORKERS processes (Train tab, 2 torch threads each; `--workers`, default 1 from the command line), each keeping its own games across updates and playing its share of the step's decisions with the current weights. Worker `w` plays every WORKERS-th training seed from `w`, and the run's one big-starts pool is copied to each worker per update and merged back (best ratio per entry, every worker's draws decaying it). One process played 2.8 decisions/s on 4 threads and one 2-thread worker about 2.7, so play speeds up close to the worker count. The noise-scale measurement (`rl/noise_scale.py`) put night7 u8 at about 50,000 decisions and night5 u7 at 75,000, so 24,000-decision steps were mostly noise.

- Big starts (`rl/starts.py`, from wardn's "big-starts" run): branch training keeps each game's copies at its last 9 build decisions (shop moves, pack picks, blind selects). A hand scoring 5 times its blind's target or more puts the oldest copy in a pool that keeps the best 200. Once the pool holds 128, a share of new training games start from a pool copy, each use making an entry 0.6 as likely to be drawn again. Restarted games keep their own name and are left out of the run's game counts, wins and mean ante; the pool is saved with the run. Train tab: STARTS (share, 0.25 for new runs) and POOL (200).
- Reward: every blind beaten or skipped earns a third of a point before the win as well as after (it was one point per boss), and OVERKILL (0.01 for new runs) adds that many points per natural log of a beaten blind's score over target, capped at 24. New runs default to win bonus 0 and endless 1, so every ante is worth the same.
- Shop branch chances lowered: synergy and voucher synergy 1.0 → 0.2, best joker from ante 6 0.5 → 0.2. In night6v2 these fired 1.1 to 1.9 times a game, the model's own move did better in most (synergy 5,429 to 2,859), and updates took 5 hours.
- Branch training no longer crashes when a run's hand size drops to zero or below: the shop branches' hand-score test deals empty hands there, and a lineup (as held or after a proposed buy) whose next blind draws no cards ends the run on the test's copy and scores 0, so no score-gated branch fires and no branch buys into it. night6 stopped on this 4.5 hours in, night7 at 14.5.
- Pack card branches: in a Standard pack, when the model passes over a Red Seal card, branch training tries taking it; when it takes a plain card while one with a seal, enhancement or edition is on offer, it tries a sealed card first, else an enhanced or edition one, at half of picks. From night5 u7's evals the model took enhanced cards at about the rate random picks would (47% vs 46%), Mult cards aside. Pack logs now name each playing card's seal and edition too (`H_7 m_bonus red_seal foil`).
- Copy-joker branches place what they buy: after buying Blueprint the branch moves it to the spot where the lineup scores best, since a bought joker lands on the right, where Blueprint copies nothing; after buying Brainstorm, which copies the leftmost joker, it moves the joker that scores best there to the left end. No buy branch sells a joker the rule bot never sells (`SELL_PROTECTED`: the scaling jokers, Blueprint and Brainstorm); a trace from night5 u7 had forced sales of Hologram, Constellation and similar costing 4 to 8 points each.
- Voucher and joker pairs: a shop voucher that feeds a held joker (Crystal Ball with Campfire and the card creators, Wasteful with the discard jokers, Seed Money with To the Moon, Observatory with Perkeo, Magic Trick with Hologram, Reroll Surplus with Flash Card, ...) gets a `voucher synergy` branch that redeems it, selling consumables to afford it but never a joker. The synergy branch also buys a joker that pairs with an owned voucher. Conflicts (Director's Cut or Retcon beside Chicot or Luchador, Wasteful beside Burglar, Petroglyph beside the discard scalers, Hieroglyph beside the per-hand scalers) get a conflict branch that skips the redeem or the joker. Tables: `VOUCHER_PAIRS` and `VOUCHER_CONFLICTS` in `scaling.py`, from the game's own voucher and joker text.

- Campfire branch: when the model is about to buy Campfire, branch training tries the shop visit without that buy and lets the model play on with its next pick, so the results decide what Campfire is worth instead of a rule. Tallied as `shop pass joker`.
- Madness conflicts: buying Madness while holding a joker it would cost you (one that stores value on itself, whether kept all run or reset on its own, plus Blueprint, Brainstorm and the legendaries) now gets a conflict branch that tries the shop visit without it. The list (`MADNESS_CONFLICTS` in `scaling.py`) came from checking every joker against the game's code; jokers whose value comes from the run (Fortune Teller, Throwback, Steel Joker, ...) or that decay are left out.
- More joker pairs: Merry Andy with the discard scalers (Castle, Yorick, Hit the Road) and Marble Joker with Stone Joker and Hologram (each Stone card Marble adds is a card added, X0.25 for Hologram per blind) join `AMPLIFICATION_PAIRS`, so the synergy branch tries them.
- Late joker swaps: from ante 6 the best-joker branch is tried at half of shop visits instead of a tenth, so the model gets practice replacing jokers that fall off late (Smiley Face and other flat +mult) with ones that raise the average hand score.
- Joker pair branches: when a joker on sale pairs with a held one (Pareidolia and face jokers, Smeared and suit jokers, Four Fingers, Shortcut, Splash, Oops, Ride the Bus; either way round), branch training tries buying it, never selling the partner to make room. When the model is about to buy a joker that works against a held one (Vampire with Glass Joker or Lucky Cat, Oops with Glass, Cavendish or Gros Michel, and the rest of the rule bot's conflict list), it tries the visit without that buy. Both come from the rule bot's own tables (`AMPLIFICATION_PAIRS`, `ANTI_SYNERGY`, now both in `scaling.py`). Tallied as `shop synergy` and `shop conflict`. The Midas Mask branch no longer sells Vampire to make room.
- Shop branches: branch training tries buys and uses the model under-makes, each once per shop visit at its own chance: Blueprint or Brainstorm, Midas Mask beside Vampire, the joker that raises the average best-hand score most (10% or more, selling a joker or consumables first if needed), a joker for an open slot it leaves the shop with while holding Madness (fodder for it to destroy), using an enhancing tarot held through a shop visit, and passing on a planet for a hand the run does not play. Every move of a branch's plan is trained at its own state with the branch's result. `decisions.jsonl` tallies each as `shop <kind>`.
- Boss-rule mask: under The Eye and The Mouth the model can no longer play a hand the boss scores 0 (a hand type already played, or any type but the round's first) while another play still scores. It applies in training, evaluations, final checks and the stream. On the 5,000 check seeds, night5 u7 wins 56.7% with it against 52.6% without (+4.0 ± 0.3 points).
- The model stream plays won games on into endless mode, and moves that only rearrange cards or jokers skip the delay.
- Learning runs can score past the win: with an endless bonus, won training games play on into endless mode and each endless blind beaten or skipped earns a third of the bonus. Both lines of a branch that win no longer tie by default. The Train tab sets it (ENDLESS) along with the step-size limit (CHANGE).
- The compiled Rust kernel is the only scorer. The Python scorer, the panel's KERNEL box, the supervisor's `--kernel` flag, `BALATRO_KERNEL` and PyPy simulator bots are gone; every bot runs on CPython with the kernel, which must be built first ([installation](installation.md)). Play is unchanged: batches already scored with the kernel.

## v2.0.0 — 2026-11-17

Jack Potts now has two players. The rule-based bot is joined by a model that started as a copy of it, then taught itself by playing the Jackdaw simulator. On 5,000 simulator seeds (Blue Deck, White Stake) it wins 33.8%, against about 14% for the bot over a 24,000-game batch. Around it: simulator batches at about 24,000 games an hour, a compiled Rust scoring kernel, and a desktop control panel for batches, learning runs and a live model stream.

### The model

- **Copy of the bot.** `rl.convert` turns simulator replays into examples and `rl.train` fits a transformer that picks the action type, its item and the set of hand cards. The first copy (`b187`, 24,000 bot games) wins 4.5% on the 5,000 evaluation seeds.
- **Learning by playing.** `rl.ppo train` plays Jackdaw and learns from the results. A game earns one point per boss beaten plus a win bonus. *Same-seed* runs play each seed four times and judge every game against the others. *Branch* runs copy the game at a decision, play another move on the copy, and learn the move that did better at that state. Runs pick their deck, stake and win bonus.
- **Progress, on the same 5,000 seeds:** 4.5% (copy) → 8.9% (after 1 hour) → 22.8% (a 9-hour run) → 33.8% (6 more hours), mean final ante 3.96 → 6.23.
- **Model stream.** A saved model plays the real, visible game through balatrobot with a shadow Jackdaw run checking every move. An OBS overlay shows what the model weighed before each move.

### Simulator and speed

- Batches can run on [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro), a Rust reimplementation of the game, with an adapter that serves the fields the balatrobot fork adds. Balatro's own Lua runs headless as the exact cross-check.
- Simulator games are saved as compact replays (about 650 bytes a game); the dashboard gets their summaries.
- Hand search and scoring are about 4x faster in Python (card and lineup facts built once). A compiled Rust kernel (`kernel/`) gives the same answers about 85 times faster per search. Simulator bots run on PyPy when the kernel is off.
- Joker values are read from structured gamestate fields instead of description text.

### Control panel

`python -m balatro_bot.gui` (desktop shortcut "JackPotts"), a tray app that runs everything windowless:

- **Batches**: start, pause, resume and stop batches of up to 100 instances. Add or remove instances mid-batch with their own deck and stake. Pick the simulator and the kernel. Live per-instance detail and games per minute. Some instances can explore runner-up shop plans and pack picks.
- **Train**: start, stop, extend and compare learning runs. Each finished run is checked against its start, seed by seed.
- **Stream**: run the model stream.
- Batches run below normal priority and end with their supervisor, so the desktop stays usable and nothing is orphaned.

### Bot play

- Death keeps the better card (the right-hand one), in both the consumable and pack paths.
- Cerulean Bell's forced card is in every play and discard the bot chooses, including when Death copies it.
- Shop swaps run as one committed sell-then-buy plan; a queued buy never lands on full joker slots.
- Planets no longer build a hand the bot never plays.
- Scoring fixes: debuffed jokers score nothing in any phase, every Baseball Card multiplies, the Four Fingers flush suit follows the game, retrigger jokers and Blueprint/Brainstorm copy chains are counted in full, and held cards score left to right in large hands.
- Pack soft-locks are broken by a forced skip and a stall watchdog. A stuck simulator bot restarts after a minute.

### Dashboard and records

- Every shop and pack decision is logged with its scored options; final hands, blind antes and pack jokers are recorded.
- Failed game uploads are retried, 25 at a time.
- Learning runs and the model stream are sent to the dashboard.

### Project

- `GLOSSARY.md` and architecture decision records in `docs/adr/`.
- Tests: 454 → 842 (755 bot and panel, 87 for the model).

---

## v1.1.0 — 2026-04-19

Valuation refactor epic (#32). Eight phases folded the ad-hoc cascade of post-hoc floors, fallbacks, and patched-on adjustments in `evaluate_joker_value` into a single `SimContext` that carries everything the sim needs. Every new joker used to require its own patch layer; now it slots into a typed context that already knows about held cards, lifetime state, deck density, boss effects, and run-level observations.

### Headline changes

**`SimContext` consolidation.** Replaced the parameter cascade (`evaluate_joker_value` → `_scoring_delta` → `_synthetic_hand`) with one frozen dataclass carrying candidate, owned jokers, hand levels, strategy, ante, deck profile, held cards, lifetime state, live run stats, active boss, and MC sample count. All post-hoc floors and adjustments collapse into sim inputs.

**Held-in-hand phase sim.** Baron, Shoot the Moon, Raised Fist, Mime, and Blackboard now fire in the synthetic hand. Previously their value was estimated via bolted-on multipliers; now the sim sees the actual held cards and their effects apply naturally through the joker pipeline.

**Deck-density-aware synthetic hands.** Valuation now samples against the actual deck composition (rank / suit / enhancement density) rather than a vanilla 52-card assumption. Flush-build rosters get realistic flush-proc rates; Steel-heavy decks properly value Steel Joker.

**`LifetimeState` for scaling xmult.** Live "Currently X…" anchors parsed from owned joker effect text for Madness, Hologram, Canio, Vampire, Obelisk, Yorick, Campfire, Constellation, Throwback, Hit the Road, Lucky Cat, and Glass. A mid-run Hologram at X4.5 is now projected against its actual anchor, not X1.0.

**Economy joker ROI.** Unified dollars-to-value conversion (`DOLLARS_PER_VALUE_UNIT × ECO_ANTE_DECAY`) behind `utility_value.py`. Credit Card, Golden Ticket, Matador, Astronomer, Satellite, To Do List, Cloud 9, Delayed Gratification, Faceless, Gift Card, Business Card, and Rocket all share one ROI primitive.

**Event-generator ROI.** Thirteen new valuators cover DNA, Space, Vagabond, Cartomancer, Hallucination, Seance, Perkeo, Riff-Raff, Midas Mask, Certificate, Burnt, Merry Andy, Turtle Bean, and Marble — each projecting expected dollars over remaining rounds with joker-specific realization rates.

**Boss-blind-aware sim.** `BossBlindState` templates 13 bosses (Plant, Needle, Hook, Manacle, Pillar, Arm, Flint, Eye, Mouth, Head, Club, Window, Goad). In-round valuation uses the active boss; shop-phase valuation blends across the upcoming-boss pool weighted by `BOSS_WEIGHT`. Photograph collapses under Plant, Acrobat lifts under Needle, etc.

**Joker-order normalization.** `reorder_for_scoring` ports the live bot's `ReorderJokersForScoring` logic into the sim (chips → mult → xmult, Blueprint rightmost-compatible, Brainstorm leftmost). Hologram, Blueprint, and Brainstorm are no longer understated by owned-order scoring.

**Monte Carlo for stochastic jokers.** Misprint, Lucky Cat, Bloodstone, and Oops now route through an MC sample loop (default 16 samples) instead of expected-value approximations. Common random numbers — same seed for baseline and candidate — shrinks paired-difference variance.

### Live-run plumbing

- `LiveRunStats` observed by the bot each tick (`avg_discards_per_round`, `avg_sells_per_ante`, `avg_plays_per_round`) feed `LifetimeState`. Yorick and Campfire now project against actual per-run behavior instead of 1.5/1.5 defaults.
- Mid-round `blind_name` threads into `evaluate_joker_value` call sites (Hex selldown targeting, Buffoon pack picks) so boss-aware valuation fires outside the shop.

### Fixes

- `shop_events` sell records now populate `item_type` (`"joker"` / `"consumable"`). The filter in `_compute_live_stats` was silently returning 0 joker sells, overriding the 1.5 default with 0.0 for any sell-scaling projection.
- Retrigger jokers (Hanging Chad, Dusk, Sock and Buskin, Seltzer) now reach the scoring sim.
- Zero-value trap on face/rank-affinity jokers in shop valuation fixed.
- Blueprint/Brainstorm copy-incompatibility plumbed through valuation.

### Post-release valuation audit

Review turned up several jokers that were unmodeled or mis-modeled. All fixed under v1.1.0:

- **Caino typo**: codebase referenced `j_canio` everywhere (scaling registry, effect dispatch, lifetime anchor, projection); the real game key is `j_caino`. Caino was completely unmodeled — no anchor parsing, no effect fires, no projection floor. Now wired correctly.
- **Card Sharp**: fired on `played_this_round > 0` but the sim always built hand_levels with 0, so the X3 mult never triggered. Now synthesizes `played_this_round=1` during valuation and scales `raw_delta × 0.65` to account for the ~2-of-3.5 proc rate on repeat-type plays.
- **Acrobat**: the sim defaults `hands_left=1`, so Acrobat's finisher-only X3 always fired in the sim, overvaluing it 2-3×. Now scaled by `× 0.45` to reflect "fires on 1 of 3.5 hands, but the planned finisher."
- **Golden Ticket / Rough Gem / Chaos**: no ROI valuator. Added entries in `utility_value.py`.
- **Money threading**: `Bull`, `Bootstraps`, and `Banner` depend on `ScoreContext.money` / `discards_left`, which defaulted to 0 in the sim. Added `money` and `discards_left` fields to `SimContext`, threaded through `evaluate_joker_value` → `score_hand`, and wired `shop_evaluator` to pull from the live state.
- **Half Joker**: sim's synthetic hand pads every play to 5 cards; Half only fires at `played_cards ≤ 3`. Live bot already drops padding when Half is in the roster (`FEWER_CARDS_JOKERS`). Sim now mirrors that on High Card / Pair / Three of a Kind.

### Tooling

- Test count: 380 → 454
- Issue #32 epic closed (all 8 phase sub-issues shipped: #33, #34, #35, #36, #37, #38, #39, #40)

---

## v1.0.0 — 2026-04-18

First stable release. The codebase has been through a structural overhaul since `v0.2.0-beta`; enough subsystems were rewritten that the old rules engine is barely recognizable.

### Headline changes

**Unified shop evaluator.** Replaced 11 siloed shop rules with a single evaluator that scores the roster, computes a BUILD/FLEX/SPEND budget, enumerates every candidate action plan (buy, sell, reorder, reroll, pack, voucher, consumable, fodder move, campfire feed, Diet Cola sell, …), ranks by `net_value`, and emits the first step of the best plan. Plans can span multiple ticks; stateful sell-downs validate per tick.

**Unified discard ranking.** All discard decisions now flow through one Monte Carlo primitive — `_expected_play_value(keep_indices, ctx)`. It samples random deck draws, runs `best_hand()` with full joker effects, and averages. The old three-pass design ranked candidates with a joker-blind heuristic and buried high-value chases (Bloodstone + hearts, Triboulet + K/Q, Steel Joker + enhanced cards, The Idol target) before scoring ever saw them.

**The Idol mod patch.** Upstream balatrobot didn't expose the per-round idol target — ~99% of hands with The Idol had wrong predictions. Shipped a patch on our fork that adds `round.idol_card` to the gamestate serializer; threaded it through `Snapshot -> RoundContext -> ScoreContext` to apply ×2 mult per matching scored card.

**Typed data pipeline.** Raw API dicts now flow through `adapt_state()` into frozen `Snapshot` / `Card` / `Joker` / `HandLevel` / `DeckProfile` dataclasses. Eliminates a long tail of `.get(...) or []` bugs and makes the contract between adapter, context, and policy explicit.

**JackPotts dashboard integration.** New `dashboard_client.py` buffers per-game data and flushes gzip-compressed bulk uploads every 120s. Supervisor handles batch lifecycle (start / heartbeat / finish). Payload includes rich per-game arrays: actions, ante snapshots, hand scores, shop events, joker tracking. Live instance at [jackpotts.drlat.dev](https://jackpotts.drlat.dev).

**`CardProtection` consolidation.** Six separate parameters (`blackboard`, `rank_affinity`, `scoring_suit`, `strategy`, …) previously plumbed through every `cards_not_in` caller collapsed into one scored view built from `ctx.strategy`, jokers, boss state, and The Idol target.

**Scaling registry.** All scaling jokers now declare a `ScalingProfile` (trigger, gain, exploitation strategy) in `scaling.py`. Derived sets (`PLAY_SCALERS`, `DISCARD_SCALERS`, `FINAL_HAND_JOKERS`, `SELL_PROTECTED`, etc.) replace scattered hardcoded lists.

**Hand sequencing.** New round-level planner (`domain/policy/hand_sequencing.py`): milk early hands, set up Card Sharp, reserve Acrobat / Dusk for the finisher.

**Per-instance save profile isolation.** The supervisor launches each Balatro instance with its own save profile, so parallel runs don't clobber each other. Graceful shutdown added.

### Scoring & policy tweaks

- Raised chase margin from 1.3× to 1.4× play_ev
- Madness fodder gate is now one-way, nudges toward fodder buys
- Ceremonial Dagger positioning as a ranked shop plan
- Risk-adjusted Misprint mult; low-probability upside discounted
- Discard scarcity margin (chases must meaningfully beat play EV)
- Flush Pot / Four Fingers / Shortcut edge cases fixed
- Vampire + Flower Pot stripping fixed; order-dependent before-phase fixed
- `id()`-based card identity replaced with `is` checks
- Boss-specific scoring fixes: The Ox most-played tracking, The Wall milk margin, Verdant Leaf unlock, Crimson Heart discount, Cerulean Bell forced card, The Psychic 5-card min

### Tooling

- Test count: 266 → 380
- CI on Python 3.13; `balatrobot` moved to optional `[runtime]` extra
- Eager config validation with actionable error messages
- Integration harness: `setup_game_full`, `force_boss`, `advance_to_boss_select`, `inject_god_mode`, `burn_discards`, `cheat_win_if_needed`

### Bot split

The single `bot.py` has been decomposed — `run_bot()` is down from 642 lines to ~205 — with helpers split into `bot_logging.py` and `bot_format.py`. The rules layer uses `rules/_helpers.py` for shared padding and sort utilities.

---

## v0.2.0-beta and earlier

See [git history](https://github.com/DrLatBC/JackPotts/commits/master) for pre-1.0 changes.
