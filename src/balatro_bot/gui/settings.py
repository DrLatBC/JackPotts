"""The panel's saved choices, shared by both tabs."""

from __future__ import annotations

import json

from balatro_bot import train_options
from balatro_bot.config import LOG_DIR

SETTINGS_FILE = LOG_DIR / "gui_settings.json"

DEFAULTS = {**train_options.panel_defaults(),
            "stream_source": "", "stream_checkpoint": "latest", "stream_deck": "BLUE",
            "stream_stake": "WHITE", "stream_delay": 1.5}


def load_settings() -> dict:
    try:
        saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    return {**DEFAULTS, **{k: v for k, v in saved.items() if k in DEFAULTS}}


def save_settings(changes: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps({**load_settings(), **changes}), encoding="utf-8")
