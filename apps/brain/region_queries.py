"""Shared async DB query helpers for brain regions.

Cross-app query helpers: uses deferred imports to access Pulse models
(PulseState, ConsoleState) from brain regions. The pulse/services.py module
provides similar queries -- consider consolidating in a future cleanup.
"""
from __future__ import annotations

import logging
import time

from asgiref.sync import sync_to_async

logger = logging.getLogger(__name__)


async def get_hours_since_last_session() -> float | None:
    """Return hours since the last pulse session ended, or None if unknown."""
    def _query() -> float | None:
        from apps.pulse.models import PulseState
        state = PulseState.objects.first()
        if not state or not state.last_session_end:
            return None
        return (time.time() - state.last_session_end.timestamp()) / 3600.0

    try:
        return await sync_to_async(_query)()
    except Exception:
        logger.warning('Session history query failed', exc_info=True)
        return None


async def get_console_recency_seconds() -> float | None:
    """Return seconds since last console activity, or None if unknown."""
    def _query() -> float | None:
        from apps.pulse.models import ConsoleState
        state = ConsoleState.objects.first()
        if not state or not state.last_activity:
            return None
        return time.time() - state.last_activity.timestamp()

    try:
        return await sync_to_async(_query)()
    except Exception:
        logger.warning('Console recency query failed', exc_info=True)
        return None
