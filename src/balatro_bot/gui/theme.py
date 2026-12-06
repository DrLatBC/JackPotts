"""The panel's colours, font and screen scale."""

from __future__ import annotations

# Dashboard palette
BG = "#1a1a2e"
CARD = "#1f2b47"
CARD_HOVER = "#26345a"
BORDER = "#2a3550"
TEXT = "#e0e0e0"
MUTED = "#8892a4"
DIM = "#5a6478"
GOLD = "#d4a843"
GREEN = "#4caf50"
RED = "#e74c3c"
BLUE = "#3498db"
PURPLE = "#9b59b6"
PURPLE_FILL = "#33284d"
YELLOW = "#f1c40f"

# A job's phase (``jobs.PHASES``), plus "idle" (no job) and "outside" (one this panel
# didn't start).
JOB_COLOURS = {"idle": DIM, "starting": BLUE, "running": GREEN, "stopping": YELLOW,
               "stopped": MUTED, "finished": GOLD, "failed": RED, "outside": PURPLE}

FONT = "Segoe UI"

# Screen pixels per 96-dpi pixel; set once the window exists. The panel's sizes are
# written at 96 dpi and pass through px() so the panel stays sharp and in
# proportion on scaled displays.
_scale = 1.0


def px(n: float) -> int:
    return int(round(n * _scale))


def set_scale(scale: float) -> None:
    global _scale
    _scale = scale


def blend(a: str, b: str, t: float) -> str:
    """The colour ``t`` of the way from ``a`` to ``b``."""
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))
