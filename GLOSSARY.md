# Jack Potts

A rule-based bot that plays Balatro on its own. These are the words the project uses for its own decisions. Balatro's own terms (ante, blind, joker, tarot, planet, seal, edition, enhancement) keep their in-game meaning and aren't repeated here.

## Playing a round

**Round plan**:
The bot's intended sequence of hands for the current round, with each hand marked as a milk, setup, finisher or scoring play. It is advisory: when a step can't run, the normal play rules decide instead.
_Avoid_: Hand sequence, schedule

**Milk**:
A play or discard made mainly to grow a scaling joker rather than to score, spent only when the bot is far enough ahead to afford it.
_Avoid_: Farm, feed, grind

**Setup play**:
A hand played to put a joker into the state the finisher needs, such as playing a hand type early so Card Sharp fires later in the round.

**Finisher**:
The round's strongest hand, held back for the final hand so jokers that pay out only on the last hand (Acrobat, Dusk) apply to it.
_Avoid_: Closer, last play

**Chase**:
Discarding toward a better hand type that isn't held yet (for example, keeping four hearts to draw a flush), taken only when its expected score beats playing now by a margin.
_Avoid_: Draw, fish

**Chase margin**:
How much better a chase's expected score must be than the best play available now. It rises as discards run out and relaxes for hand types the build favours.

**Play EV**:
The expected score of a keep-set once the discarded cards are replaced by random draws from the remaining deck.
_Avoid_: Hand value, expected hand

**Junk padding**:
Cards added to a play that don't change its hand type, so they leave the hand without spending a discard.
_Avoid_: Filler, free discard

**Card protection**:
How strongly a card should be kept rather than discarded or destroyed, combining build affinity, boss constraints and The Idol's target card.
_Avoid_: Keep priority, card value

**Round search**:
Finding the hands the bot could play this round with the round's rules already in force: the boss's effects, Cerulean Bell's forced card, open joker slots, The Idol's and Ancient Joker's targets and the Mouth commit. A question asked of it names only what differs from the round, such as a target hand type or fewer hands left.
_Avoid_: Best-hand call, constrained search

## Building a run

**Build**:
The run's current direction (which hand types, ranks, suits and enhancements it leans on), inferred from owned jokers, deck makeup and hand levels.
_Avoid_: Strategy (in conversation), deck plan

**Affinity**:
How strongly the build favours a particular hand type, rank, suit or enhancement. Every keep, buy and tarot decision reads it.
_Avoid_: Preference, bias

**Archetype**:
A named build theme that cuts across hand types, such as face cards, with member jokers, amplifier jokers and anti-jokers.
_Avoid_: Deck type, synergy group

**Roster**:
The jokers the bot currently owns, in slot order.
_Avoid_: Lineup, joker hand

**Roster order**:
The slot order the bot keeps its roster in: scoring jokers ordered +chips, then +mult, then xmult; Blueprint just left of its best copy target; Brainstorm last with a position-free target in the first slot; Ceremonial Dagger beside its fodder only when blind select comes next. The same order is used to play, to plan in the shop and to price jokers.
_Avoid_: Scoring order, joker layout

**Scaling joker**:
A joker whose value grows from a repeatable trigger (playing, discarding, selling, rerolling, using a planet). The trigger defines how the bot can milk it.
_Avoid_: Growth joker, stacking joker

**Anchor**:
A scaling joker's current value (what the game shows as "Currently X"), which values project forward from.

**Projection**:
A scaling joker's expected value at the end of the run: its anchor plus the gain its trigger is expected to add over the runway left.

**Fodder**:
A joker bought or kept so another joker can consume it, chiefly Ceremonial Dagger eating the joker to its right.
_Avoid_: Sacrifice, food

**Anti-synergy**:
A pair of jokers whose effects work against each other, so owning one lowers the other's value.

## The shop

**Economy phase**:
The shop's spending posture for the current ante: BUILD (antes 1 to 3), FLEX (antes 4 to 5) or SPEND (ante 6 onward). Each sets a cash reserve and the two aggression levels.
_Avoid_: Budget mode, stage

**Scoring aggression**:
How eagerly the shop buys scoring power, such as jokers and planets.

**Speculative aggression**:
How eagerly the shop makes variance spends, such as rerolls and packs.

**Action plan**:
An ordered set of shop steps (buy, sell, reorder, reroll, open pack, use consumable) ranked as one unit. The bot runs one step per tick and checks the rest again before each one.
_Avoid_: Shop move, combo

**Shop view**:
Everything one shop decision is made from: the run view, the budget, each owned joker's value and sell price, what is for sale (cards, packs, vouchers), the consumables held, joker and consumable slots, and the rerolls made this shop. Every kind of action plan is built from the shop view.
_Avoid_: Shop state, shop context

**Joker value**:
What one joker is worth to this run right now: its scoring gain against the real deck and roster, adjusted for synergy, ante urgency and likely bosses. It is the single price used to buy, sell, pick from packs and pick Hex targets.
_Avoid_: Joker score, EV delta (in conversation)

**Run view**:
Everything the bot knows about the run right now that a joker's value depends on: the roster, hand levels, ante, joker slots, deck, build, money, discards a round gives, how the bot has been playing, planets used, and the boss when in a round. Every joker value is priced against the run view.
_Avoid_: Valuation inputs, sim context

**Value map**:
A table of joker values computed across standard scenarios (archetype by ante), published to the dashboard so valuation changes can be compared between batches.

## Running and measuring

**Game server**:
What a bot plays against on a port: the live game (Balatro running the balatrobot mod) or the simulator (Jackdaw).
_Avoid_: Server (alone), backend, environment

**Instance**:
One game server plus the bot driving it, identified by its port.
_Avoid_: Worker, slot

**Instance report**:
The record an instance's bot keeps of what it is doing (games started and finished, that it is still moving, that it is stuck), which the supervisor reads to watch the instance.
_Avoid_: Status (a job's), progress, log

**Batch**:
A numbered set of games played across all instances in one supervisor session. It is the unit for stats and comparisons.
_Avoid_: Run (a run is one game), session

**Run**:
One game of Balatro from the first ante until a win or a loss.
_Avoid_: Episode

**Job**:
One long-running process the control panel starts, watches and stops: a batch, a learning run or the stream. It goes on whether or not the panel is open.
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
_Avoid_: Run view (that is the bot's view of one game), tab state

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

**Stream**:
A model playing the visible game, move for move, for viewers.
_Avoid_: Live run

**Player**:
The stream's model process (`rl.stream`), which the stream launcher starts once the game is up and which plays that game.
_Avoid_: Bot (the rule bot plays batches), agent

**Table**:
One run being played by the model in Jackdaw: how it started (a seed, a big-starts game or a copy of another table), its moves, its points and its end-of-run row. Self-play, evaluation and branch training all play their games on tables.
_Avoid_: Slot, line, env, episode

**Boss mask**:
The plays the model may not make because the boss scores them 0 (The Eye, The Mouth, The Psychic) while another play still scores. The game takes them; the model never makes them, and a bot play among them is left out of imitation training.
_Avoid_: Zeroed hands, debuff mask

**Mismatch**:
A hand where the bot's predicted score differs from the score the game reported.
_Avoid_: Scoring bug, divergence
