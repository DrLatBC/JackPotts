"""Shared constants used across the balatro_bot package.

This module contains only literal data — no functions, no imports from other
balatro_bot modules. Everything can import from here without cycle risk.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Card data
# ---------------------------------------------------------------------------

RANK_ORDER: dict[str, int] = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
}

RANK_CHIPS: dict[str, int] = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "T": 10, "J": 10, "Q": 10, "K": 10, "A": 11,
}

# A tuple, not a set: suit ties are broken in this order, the same in every process.
ALL_SUITS = ("H", "D", "C", "S")

FACE_RANKS = {"J", "Q", "K"}

# ---------------------------------------------------------------------------
# Hand types
# ---------------------------------------------------------------------------

HAND_TYPES: list[tuple[str, int, int]] = [
    ("Flush Five",      160, 16),
    ("Flush House",     140, 14),
    ("Five of a Kind",  120, 12),
    ("Straight Flush",  100,  8),
    ("Four of a Kind",   60,  7),
    ("Full House",       40,  4),
    ("Flush",            35,  4),
    ("Straight",         30,  4),
    ("Three of a Kind",  30,  3),
    ("Two Pair",         20,  2),
    ("Pair",             10,  2),
    ("High Card",         5,  1),
]

HAND_INFO: dict[str, tuple[int, int, int]] = {
    name: (chips, mult, i)
    for i, (name, chips, mult) in enumerate(HAND_TYPES)
}
