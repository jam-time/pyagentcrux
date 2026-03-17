"""Tests for apps.pulse.scheduler."""
from __future__ import annotations

import time
from datetime import timedelta
from unittest.mock import AsyncMock

import pytest
from django.utils import timezone

from apps.pulse.scheduler import FreeTimeScheduler, _POSTPONE_SECONDS


class TestFreeTimeScheduler:
    """Tests for FreeTimeScheduler."""

    def test_init_defaults(self) -> None:
        sched = FreeTimeScheduler()
        assert sched._interval == 4.0 * 3600

    def test_init_custom_interval(self) -> None:
        sched = FreeTimeScheduler(interval_hours=2.0)
        assert sched._interval == 2.0 * 3600

    def test_seconds_until_next(self) -> None:
        sched = FreeTimeScheduler(interval_hours=1.0)
        remaining = sched.seconds_until_next
        assert 0 < remaining <= 3600

    def test_seconds_until_next_never_negative(self) -> None:
        sched = FreeTimeScheduler(interval_hours=0.001)
        sched._next_free_time = time.monotonic() - 100
        assert sched.seconds_until_next == 0.0

    def test_reset_pushes_timer(self) -> None:
        sched = FreeTimeScheduler(interval_hours=1.0)
        sched._next_free_time = time.monotonic() - 100  # expired
        sched.reset()
        assert sched.seconds_until_next > 3500

    @pytest.mark.django_db(transaction=True)
    async def test_check_returns_empty_before_interval(self) -> None:
        sched = FreeTimeScheduler(interval_hours=1.0)
        result = await sched.check()
        assert result == []

    @pytest.mark.django_db(transaction=True)
    async def test_check_consumes_escalations(self) -> None:
        from apps.brain.models import Escalation
        await Escalation.objects.acreate(
            triggered_by='amygdala',
            escalation_score=0.8,
            context_summary='test escalation',
            consumed=False,
        )

        sched = FreeTimeScheduler(interval_hours=1.0)
        result = await sched.check()

        assert len(result) == 1
        assert result[0].triggered_by == 'amygdala'
        assert result[0].consumed is True

        esc = await Escalation.objects.afirst()
        assert esc.consumed is True

    @pytest.mark.django_db(transaction=True)
    async def test_check_consumes_multiple_escalations(self) -> None:
        from apps.brain.models import Escalation
        await Escalation.objects.acreate(
            triggered_by='amygdala', escalation_score=0.8,
            context_summary='esc1', consumed=False,
        )
        await Escalation.objects.acreate(
            triggered_by='sensory', escalation_score=0.5,
            context_summary='esc2', consumed=False,
        )

        sched = FreeTimeScheduler(interval_hours=1.0)
        result = await sched.check()
        assert len(result) == 2

    @pytest.mark.django_db(transaction=True)
    async def test_check_ignores_consumed_escalations(self) -> None:
        from apps.brain.models import Escalation
        await Escalation.objects.acreate(
            triggered_by='amygdala', escalation_score=0.8,
            context_summary='already consumed', consumed=True,
        )

        sched = FreeTimeScheduler(interval_hours=1.0)
        result = await sched.check()
        assert result == []

    @pytest.mark.django_db(transaction=True)
    async def test_check_timer_trigger_when_console_inactive(self) -> None:
        mock_presence = AsyncMock()
        mock_presence.is_console_active.return_value = False

        sched = FreeTimeScheduler(interval_hours=0.001, presence=mock_presence)
        sched._next_free_time = time.monotonic() - 1

        result = await sched.check()
        assert len(result) == 1
        assert result[0].triggered_by == '_timer'

    @pytest.mark.django_db(transaction=True)
    async def test_check_postpones_when_console_active(self) -> None:
        mock_presence = AsyncMock()
        mock_presence.is_console_active.return_value = True

        sched = FreeTimeScheduler(interval_hours=0.001, presence=mock_presence)
        sched._next_free_time = time.monotonic() - 1

        result = await sched.check()
        assert result == []
        assert sched.seconds_until_next > (_POSTPONE_SECONDS - 5)

    @pytest.mark.django_db(transaction=True)
    async def test_check_manual_trigger(self) -> None:
        from apps.pulse.models import Session
        await Session.objects.acreate(
            session_type='manual_trigger',
            started_at=timezone.now(),
            model='test',
        )

        mock_presence = AsyncMock()
        mock_presence.is_console_active.return_value = False

        sched = FreeTimeScheduler(interval_hours=0.001, presence=mock_presence)
        sched._next_free_time = time.monotonic() - 1

        result = await sched.check()
        assert len(result) == 1
        assert result[0].triggered_by == '_timer'

        session = await Session.objects.afirst()
        assert session.session_type == 'manual_trigger_consumed'

    @pytest.mark.django_db(transaction=True)
    async def test_check_old_manual_trigger_ignored(self) -> None:
        from apps.pulse.models import Session
        old_time = timezone.now() - timedelta(minutes=10)
        await Session.objects.acreate(
            session_type='manual_trigger',
            started_at=old_time,
            model='test',
        )

        mock_presence = AsyncMock()
        mock_presence.is_console_active.return_value = False

        sched = FreeTimeScheduler(interval_hours=0.001, presence=mock_presence)
        sched._next_free_time = time.monotonic() - 1

        await sched.check()

        session = await Session.objects.afirst()
        assert session.session_type == 'manual_trigger'

    @pytest.mark.django_db(transaction=True)
    async def test_escalation_resets_timer(self) -> None:
        from apps.brain.models import Escalation
        await Escalation.objects.acreate(
            triggered_by='amygdala', escalation_score=0.9,
            context_summary='urgent', consumed=False,
        )

        sched = FreeTimeScheduler(interval_hours=1.0)
        sched._next_free_time = time.monotonic() - 100
        await sched.check()

        assert sched.seconds_until_next > 3500
