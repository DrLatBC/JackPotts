"""Thin HTTP client for the JackPotts dashboard API.

Sends nothing while JACKPOTTS_URL is not set.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

_TIMEOUT = 10.0


def _url() -> str:
    return os.environ.get("JACKPOTTS_URL", "").rstrip("/")


def configured() -> bool:
    """Whether a dashboard URL is set."""
    return bool(_url())


def post_learning(path: str, payload: dict) -> Optional[dict]:
    """One learning-run or stream send (``balatro_bot.learning_sync``); the reply says
    what the dashboard holds, or None if it couldn't be reached."""
    url = _url()
    if not url:
        return None
    try:
        resp = httpx.post(
            f"{url}{path}",
            json=payload,
            headers={
                "Authorization": f"Bearer {os.environ.get('JACKPOTTS_API_KEY', '')}",
                "Content-Type": "application/json",
            },
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception:
        logger.warning("Dashboard API call failed: %s", path, exc_info=True)
        return None
