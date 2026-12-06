"""State adapter — converts raw balatrobot API dicts into typed snapshots."""

from __future__ import annotations

from dataclasses import replace

from balatro_bot.domain.models.card import card_from_dict
from balatro_bot.domain.models.hand_level import hand_levels_from_dict
from balatro_bot.domain.models.joker import Joker, joker_from_dict
from balatro_bot.domain.models.snapshot import BlindSnapshot, RoundSnapshot, Snapshot
from balatro_bot.joker_effects.live_values import current_values


def _joker(raw: dict, state: dict) -> Joker:
    """A joker with its ``value.current``: the one the state carries, else computed from
    its ability and the state's counters, as the game shows it."""
    joker = joker_from_dict(raw)
    if not isinstance(raw, dict) or "current" in (raw.get("value") or {}):
        return joker
    return replace(joker, value=replace(joker.value, current=current_values(raw, state)))


def adapt_state(state: dict) -> Snapshot:
    """Extract a typed Snapshot from a raw API state dict.

    Extraction only, no boss-blind logic; the one computed part is each joker's
    current values (``joker_effects.live_values``) when the state lacks them.
    """
    # Find the current blind
    current_blind = BlindSnapshot(key="", name="", score=0, status="")
    for b in state.get("blinds", {}).values():
        if isinstance(b, dict) and b.get("status") == "CURRENT":
            current_blind = BlindSnapshot(
                key=b.get("key", ""),
                name=b.get("name", ""),
                score=b.get("score", 0),
                status="CURRENT",
                boss_disabled=state.get("_boss_disabled", False),
            )
            break

    rnd = state.get("round", {})
    round_snap = RoundSnapshot(
        chips=rnd.get("chips", 0),
        hands_left=rnd.get("hands_left", 0),
        discards_left=rnd.get("discards_left", 0),
        ancient_suit=rnd.get("ancient_suit"),
        most_played_poker_hand=rnd.get("most_played_poker_hand"),
        idol_rank=(rnd.get("idol_card") or {}).get("rank"),
        idol_suit=(rnd.get("idol_card") or {}).get("suit"),
    )

    return Snapshot(
        state_name=state.get("state", ""),
        seed=state.get("seed", ""),
        ante=state.get("ante_num", 1),
        round_num=state.get("round_num", 1),
        money=state.get("money", 0),
        joker_limit=state.get("jokers", {}).get("limit", 5),
        deck_count=state.get("cards", {}).get("count", 0),
        round=round_snap,
        current_blind=current_blind,
        hand_cards=[card_from_dict(c) for c in state.get("hand", {}).get("cards", [])],
        hand_levels=hand_levels_from_dict(state.get("hands", {})),
        jokers=[_joker(j, state) for j in state.get("jokers", {}).get("cards", [])],
        deck_cards=[card_from_dict(c) for c in state.get("cards", {}).get("cards", [])],
        consumables=[card_from_dict(c) for c in state.get("consumables", {}).get("cards", [])],
        shop_cards=[card_from_dict(c) for c in state.get("shop", {}).get("cards", [])],
        vouchers=[card_from_dict(c) for c in state.get("vouchers", {}).get("cards", [])],
        pack_cards=[card_from_dict(c) for c in state.get("pack", {}).get("cards", [])],
    )
