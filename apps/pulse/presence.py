"""Presence detection for operator console activity.

Tracks whether the operator is actively at the console by monitoring
the ConsoleState model. Provides an async interface for the pulse
engine to query and update presence state.

The presence detector does NOT use Win32 APIs directly -- it reads
from the ConsoleState model which is updated by external hooks or
platform-specific code in the composition root.
"""
from __future__ import annotations

import logging

from asgiref.sync import sync_to_async
from django.utils import timezone

from apps.pulse.models import ConsoleState

__all__ = ['PresenceDetector']

logger = logging.getLogger(__name__)


class PresenceDetector:
    """Tracks operator presence via console activity markers.

    Reads and updates the ConsoleState model to determine whether
    the operator is actively at the console. The console_timeout
    controls how long since last activity before the console is
    considered inactive.

    Args:
        console_timeout: Seconds since last activity before
            the console is considered inactive.
    """

    def __init__(self, console_timeout: int = 3600) -> None:
        self._console_timeout = console_timeout

    async def update(self) -> None:
        """Check console state and update the is_active flag.

        If the last_activity timestamp is older than console_timeout,
        marks the console as inactive.
        """
        state, _ = await sync_to_async(ConsoleState.objects.get_or_create)(
            pk=1,
            defaults={'last_activity': timezone.now(), 'is_active': False},
        )

        elapsed = (timezone.now() - state.last_activity).total_seconds()
        was_active = state.is_active
        is_now_active = elapsed < self._console_timeout

        if was_active != is_now_active:
            state.is_active = is_now_active
            await sync_to_async(state.save)(update_fields=['is_active', 'updated_at'])
            logger.info(
                'Console presence: %s -> %s (%.0fs since last activity)',
                'active' if was_active else 'inactive',
                'active' if is_now_active else 'inactive',
                elapsed,
            )

    async def is_console_active(self) -> bool:
        """Check if the operator is actively at the console.

        Returns:
            True if the console is active (last activity within timeout).
        """
        state = await sync_to_async(ConsoleState.objects.filter(pk=1).first)()
        return state.is_active if state is not None else False

    async def mark_activity(self) -> None:
        """Record console activity right now.

        Updates last_activity to now and sets is_active to True.
        Called by external hooks when console interaction is detected.
        """
        state, _ = await sync_to_async(ConsoleState.objects.update_or_create)(
            pk=1,
            defaults={'last_activity': timezone.now(), 'is_active': True},
        )
        logger.debug('Console activity marked')
