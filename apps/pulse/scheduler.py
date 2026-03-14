"""Free-time session scheduler.

Manages scheduling of autonomous free-time sessions on a configurable
interval. Coordinates with presence detection to avoid interrupting
the operator, and supports manual triggers via the Escalation model.
"""
from __future__ import annotations

import logging
import time
from datetime import timedelta

from asgiref.sync import sync_to_async
from django.utils import timezone

# Pulse→Brain coupling: scheduler reads Escalation records to detect
# manually-triggered sessions. Brain creates Escalations; pulse consumes
# them. Both apps share the DB, so this is a model-level dependency only.
from apps.brain.models import Escalation
from apps.pulse.models import Session
from apps.pulse.presence import PresenceDetector

__all__ = ['FreeTimeScheduler']

logger = logging.getLogger(__name__)

# How long to postpone when operator is at the console
_POSTPONE_SECONDS = 3600


class FreeTimeScheduler:
    """Schedules free-time sessions on a configurable interval.

    Tracks time since the last free-time session and triggers a new one
    when the interval elapses, provided the operator is not actively
    at the console.

    Args:
        interval_hours: Hours between free-time sessions.
    """

    def __init__(self, interval_hours: float = 4.0, presence: PresenceDetector | None = None) -> None:
        self._interval = interval_hours * 3600
        self._next_free_time = time.monotonic() + self._interval
        self._presence = presence

    async def check(self) -> list[Escalation]:
        """Check for pending escalations and timer-based free-time triggers.

        Consumes all pending escalations first (immediate trigger), then
        falls back to timer-based scheduling with console presence gating.

        Returns:
            List of consumed Escalation instances (empty if none, or a
            sentinel single-element list with triggered_by='_timer' for
            timer-based triggers).
        """
        # Escalations bypass the timer -- they need immediate attention
        escalations = await self._consume_escalations()
        if escalations:
            for esc in escalations:
                logger.info(
                    'Escalation consumed: %s (score=%.2f)',
                    esc.triggered_by, esc.escalation_score,
                )
            self._next_free_time = time.monotonic() + self._interval
            return escalations

        if time.monotonic() < self._next_free_time:
            return []

        # Don't trigger if operator is at the console
        presence = self._presence or PresenceDetector()
        if await presence.is_console_active():
            self._next_free_time = time.monotonic() + _POSTPONE_SECONDS
            logger.info('Free-time postponed %ds -- console is active', _POSTPONE_SECONDS)
            return []

        # Check for manual triggers
        manual_triggered = await self._check_manual_trigger()
        if manual_triggered:
            logger.info('Free-time triggered manually')

        self._next_free_time = time.monotonic() + self._interval
        # Return a sentinel escalation to signal timer-based trigger
        timer_sentinel = Escalation(triggered_by='_timer', escalation_score=0.0, context_summary='')
        return [timer_sentinel]

    async def _check_manual_trigger(self) -> bool:
        """Check if a manual free-time trigger exists and consume it.

        Looks for recent unprocessed Session records with session_type='manual_trigger',
        marks them as consumed by updating session_type to 'manual_trigger_consumed'.

        Returns:
            True if a manual trigger was found and consumed.
        """
        cutoff = timezone.now() - timedelta(minutes=5)

        def _consume() -> int:
            qs = Session.objects.filter(
                session_type='manual_trigger',
                started_at__gte=cutoff,
            )
            count = qs.count()
            if count:
                qs.update(session_type='manual_trigger_consumed')
            return count

        count = await sync_to_async(_consume)()
        return count > 0

    async def _consume_escalations(self) -> list[Escalation]:
        """Consume all unconsumed escalations in one batch.

        Returns:
            List of consumed Escalation instances, ordered by creation time.
        """
        def _consume() -> list[Escalation]:
            now = timezone.now()
            escalations = list(
                Escalation.objects.filter(consumed=False).order_by('created_at')
            )
            if escalations:
                pks = [esc.pk for esc in escalations]
                Escalation.objects.filter(pk__in=pks).update(consumed=True, consumed_at=now)
                # Update in-memory objects to reflect the DB state
                for esc in escalations:
                    esc.consumed = True
                    esc.consumed_at = now
            return escalations

        return await sync_to_async(_consume)()

    def reset(self) -> None:
        """Reset the timer (e.g., after a session ends)."""
        self._next_free_time = time.monotonic() + self._interval
        logger.debug('Free-time timer reset, next in %.0fs', self._interval)

    @property
    def seconds_until_next(self) -> float:
        """Seconds remaining until the next free-time session."""
        return max(0.0, self._next_free_time - time.monotonic())
