# Jack Potts

A learned model that plays Balatro on its own. These are the words the project uses for its own parts. Balatro's own terms (ante, blind, joker, tarot, planet, seal, edition, enhancement) keep their in-game meaning and aren't repeated here. The retired rule bot's terms are in [archive/rule_bot/GLOSSARY.md](archive/rule_bot/GLOSSARY.md).

## The game

**Round search**:
Every play the round allows, scored, with the game's own rules for the round in force: the boss's effects, Cerulean Bell's forced card, The Mouth's hand type once one is played, open joker slots, and The Idol's and Ancient Joker's targets (`RoundSearch.from_snapshot`). The model's play previews and play order come from it; no choice of a player narrows it.
_Avoid_: Best-hand call, constrained search

**Roster**:
The jokers the bot currently owns, in slot order.
_Avoid_: Lineup, joker hand

**Boss mask**:
The plays the model may not make because the boss scores them 0 (The Eye, The Mouth, The Psychic) while another play still scores. The game takes them; the model never makes them, and a bot play among them is left out of imitation training.
_Avoid_: Zeroed hands, debuff mask

## Learning and playing

**Game server**:
What a bot plays against on a port: the live game (Balatro running the balatrobot mod) or the simulator (Jackdaw).
_Avoid_: Server (alone), backend, environment

**Run**:
One game of Balatro from the first ante until a win or a loss.
_Avoid_: Episode

**Job**:
One long-running process the control panel starts, watches and stops: a learning run or the stream. It goes on whether or not the panel is open.
_Avoid_: Task, process (in conversation)

**Launch**:
A job the control panel has just started, from the moment it starts until the job writes its first status. The panel shows a launch as starting, or as failed if the process ends before that first status.
_Avoid_: Early status, pending job

**Learning run**:
One training of a model from a start, played for a set number of hours.
_Avoid_: Run (alone), training session

**Run folder**:
A learning run's files (`rl/data/ppo/<run>/`): its log, state, saves, evaluations and final checks.
_Avoid_: Run dir, output folder

**Train view**:
What the control panel's Train tab shows, decided from the run list and the form: the learning run it follows, the form's values and enabled fields, the buttons, the note, the cards and the tray messages.
_Avoid_: Run view (that was the rule bot's view of one game), tab state

**Train option**:
One setting of a learning run (`rl.ppo train`'s flags), with two defaults: the old value a run that never set it plays with, and the new value the panel starts a new run at.
_Avoid_: Run setting (that is how a run's chosen options are shown), parameter

**Checkpoint**:
A saved policy (`latest.pt`, `u#####.pt`, `start.pt`, the copies in `rl/data/models/`) with its settings, its meta and the Jackdaw and action versions it plays, beside its optimizer state (`optim.pt`). Saved and loaded only by `rl.model`.
_Avoid_: Model file, weights (alone)

**Game source**:
Where a learning run's updates get what they learn from (`rl.sources`): branch play, same-seed games or value-head rollouts, each in one process or over play workers. It plays, judges the moves and saves what the next update and a resume carry on from.
_Avoid_: Mode, method (the Train tab's name for the choice), collector

**Move log-probability**:
The log of how likely the policy finds a move: its type, its item and its cards together, from one pass through the heads (`rl.model.Heads`). Play records it and learning recomputes it.
_Avoid_: Action score, logit

**Table**:
One run being played by the model in Jackdaw: how it started (a seed, a big-starts game or a copy of another table), its moves, its points and its end-of-run row. Self-play, evaluation and branch training all play their games on tables.
_Avoid_: Slot, line, env, episode

**Stream**:
A model playing the visible game, move for move, for viewers.
_Avoid_: Live run

**Player**:
The stream's model process (`rl.stream`), which the stream launcher starts once the game is up and which plays that game.
_Avoid_: Bot (the rule bot plays batches), agent
