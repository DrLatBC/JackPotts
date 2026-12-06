# Price every joker through one simulation-based valuation

Every joker decision (shop buy, sell, pack pick, Hex target) uses one valuation. It scores a synthetic hand drawn from the real deck with and without the joker, and passes everything the run knows (held cards, scaling anchors, observed play rates, likely bosses) into the simulation. We considered per-joker floors and adjustment layers, and rejected them: each new joker needed its own patch, and the patches disagreed with one another. A joker the simulation can't capture gets a new simulation input or an ROI model for its money, not a special-case override.

Superseded (2026-12-05): the model picks jokers itself; the bot's joker valuation is archived in `archive/rule_bot/`. See [0012](0012-a-learned-model-plays.md).
