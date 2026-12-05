# rl play order through the bot's round search

## Problem

`rl/ordering.py`'s `bot_order` builds `sort_play_order`'s round settings itself: hand
levels, jokers, money, hands and discards left, joker limit, Ancient Joker's suit, The
Idol's card, the blind name blanked when the boss is disabled, and The Ox's hand only
under The Ox. The bot keeps the same settings on its round search
(`RoundContext.from_snapshot(snapshot).search`, `RoundSearch.order`). Two copies of the
round settings can drift: a setting added to the round search would not reach rl's plays.

The Mouth, The Eye, The Psychic and Cerulean Bell's forced card decide which cards are
played, not their left-to-right order, so neither copy uses them for ordering.

## Measured (400 batch-186 games, shards 0000 and 0060)

- 2,263 plays the order can change: today's order, `ctx.search.order` and a thin
  round-settings builder agree on every one.
- Per such play: today 1.9 to 2.0 ms (game to bot view 1.6, adapt 0.2, kernel 0.02);
  the full `RoundContext` adds 0.5 to 0.6 ms, about 2 to 3 ms a game, about 0.25% of a
  training game (cardsense: about 1 worker-second a game).
- The quick filter `order_can_change` skipped 14,706 plays and none of them had another
  order; without it ordering costs about 90 ms more a game (about 9%).

## Decision (Tyler)

1a: `bot_order` asks the round search. Keep the quick filter.

## Change

- `rl/ordering.py`: `bot_order(game, cards)` =
  `RoundContext.from_snapshot(adapt_state(bot_state(game))).search.order(cards)`.
  `scoring_hand_levels` and `sort_play_order` imports go.
- Test: on the fixture games, `bot_order` equals the round search's order (the round search
  is now the one rule; the test pins that rl reaches it) and existing ordering tests pass.

## Proof

Run the 400-game comparison old code against new: every order identical.
