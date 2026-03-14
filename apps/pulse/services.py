"""Pulse service functions for cross-app queries.

Provides a clean interface for other apps (e.g. brain regions) to read
pulse state without importing pulse models directly.
"""
from __future__ import annotations

import logging
import time

from asgiref.sync import sync_to_async

from apps.pulse.models import ConsoleState, Message, PulseState

logger = logging.getLogger(__name__)

__all__ = [
    'get_latest_inbox_id',
    'get_new_inbound_messages',
    'get_console_activity_status',
    'get_pulse_status_summary',
]


async def get_latest_inbox_id() -> int:
    """Return the ID of the most recent inbound message, or 0 if none exist."""
    def _query() -> int:
        msg = Message.objects.filter(direction='inbound').order_by('-id').first()
        return msg.id if msg else 0

    return await sync_to_async(_query)()


async def get_new_inbound_messages(since_id: int) -> tuple[list[str], int]:
    """Return new inbound message texts and the latest ID seen.

    Args:
        since_id: Only return messages with id > this value.

    Returns:
        Tuple of (list of message texts, new latest id). If no new messages,
        returns ([], since_id).
    """
    def _query() -> tuple[list[str], int]:
        new_messages = Message.objects.filter(
            direction='inbound', id__gt=since_id,
        ).order_by('id')
        texts = [m.text for m in new_messages]
        latest_id = new_messages.last().id if new_messages else since_id
        return texts, latest_id

    return await sync_to_async(_query)()


async def get_console_activity_status() -> str | None:
    """Return console activity status: 'active', 'recent', or None."""
    def _query() -> str | None:
        state = ConsoleState.objects.first()
        if not state or not state.last_activity:
            return None
        age = time.time() - state.last_activity.timestamp()
        if age < 60:
            return 'active'
        if age < 300:
            return 'recent'
        return None

    try:
        return await sync_to_async(_query)()
    except ConsoleState.DoesNotExist:
        return None
    except Exception:
        logger.warning('ConsoleState query failed', exc_info=True)
        return None


async def get_pulse_status_summary() -> str | None:
    """Return a human-readable pulse status summary, or None if unavailable."""
    def _query() -> str | None:
        state = PulseState.objects.first()
        if not state:
            return None
        parts = [f'sessions={state.session_count}']
        if state.last_session_end:
            age = time.time() - state.last_session_end.timestamp()
            if age < 3600:
                parts.append(f'last_session={age:.0f}s ago')
            else:
                parts.append(f'last_session={age / 3600:.1f}h ago')
        return ', '.join(parts)

    try:
        return await sync_to_async(_query)()
    except PulseState.DoesNotExist:
        return None
    except Exception:
        logger.warning('PulseState query failed', exc_info=True)
        return None
