"""Integration tests for the pulse engine orchestrator.

Tests cover message dispatch through the pulse engine, free-time scheduling,
and presence detection affecting engine behavior. Real Django models and
real scheduler/presence components are used; inference and session injection
are mocked.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from django.utils import timezone

from apps.brain.models import Escalation
from apps.pulse.engine import PulseEngine
from apps.pulse.models import ConsoleState, Message, Session
from apps.pulse.outbox import OutboxProcessor
from apps.pulse.presence import PresenceDetector
from apps.pulse.scheduler import FreeTimeScheduler


@pytest.mark.integration
@pytest.mark.django_db
class TestPulseEngineProcessesInboundMessages:
    """Feed messages through the pulse engine and verify dispatch."""

    async def test_on_new_message_injects_into_session(self) -> None:
        """Inbound SMS text is tagged and injected into the Claude session."""
        engine = PulseEngine(config={'console_timeout': 3600})

        mock_session = MagicMock()
        mock_session.inject_text.return_value = True
        engine._session = mock_session

        await engine._on_new_message('Hello from operator', 'operator@test.com')

        mock_session.inject_text.assert_called_once_with('[SMS] Hello from operator')

    async def test_on_new_message_queues_on_injection_failure(self, tmp_path) -> None:
        """When session injection fails, message is queued to stimulus queue."""
        engine = PulseEngine(config={'console_timeout': 3600})

        mock_session = MagicMock()
        mock_session.inject_text.return_value = False
        engine._session = mock_session

        # Prevent re-adoption from succeeding
        with patch.object(engine, '_readopt_session', new_callable=AsyncMock):
            with patch('apps.pulse.engine.get_stimulus_queue') as mock_get_queue:
                mock_queue = MagicMock()
                mock_get_queue.return_value = mock_queue

                await engine._on_new_message('Queued message', 'operator@test.com')

                mock_queue.enqueue.assert_called_once()
                call_args = mock_queue.enqueue.call_args
                assert '[SMS] Queued message' in call_args[0][0]

    async def test_system_notify_creates_outbound_message(self) -> None:
        """system.notify bus message creates an outbound Message record."""
        engine = PulseEngine(config={})

        bus_msg: dict[str, Any] = {
            'content': 'Alert: inference failure rate high',
            'region': 'metacognition',
            'metadata': {'sender': 'metacognition'},
        }

        await engine._handle_system_notify(bus_msg)

        msg = await asyncio.to_thread(
            Message.objects.filter(direction='outbound', text='Alert: inference failure rate high').first
        )
        assert msg is not None
        assert msg.sender == 'metacognition'

    async def test_system_inject_injects_into_session(self) -> None:
        """system.inject bus message injects tagged text into session."""
        engine = PulseEngine(config={})

        mock_session = MagicMock()
        mock_session.inject_text.return_value = True
        engine._session = mock_session

        bus_msg: dict[str, Any] = {
            'content': 'Health check failed',
            'region': 'sensory',
            'metadata': {'sender': 'sensory'},
        }

        await engine._handle_system_inject(bus_msg)

        mock_session.inject_text.assert_called_once()
        injected_text = mock_session.inject_text.call_args[0][0]
        assert 'sensory' in injected_text
        assert 'Health check failed' in injected_text


@pytest.mark.integration
@pytest.mark.django_db
class TestPulseEngineFreeTimeScheduling:
    """Verify the scheduler triggers free-time sessions at correct intervals."""

    async def test_scheduler_triggers_on_timer(self) -> None:
        """When interval elapses and console is inactive, scheduler fires."""
        presence = PresenceDetector(console_timeout=3600)

        # Ensure console is inactive
        await asyncio.to_thread(
            ConsoleState.objects.update_or_create,
            pk=1,
            defaults={
                'last_activity': timezone.now() - timezone.timedelta(hours=2),
                'is_active': False,
            },
        )

        scheduler = FreeTimeScheduler(interval_hours=0.001, presence=presence)
        # Force timer to expire immediately
        scheduler._next_free_time = time.monotonic() - 1

        escalations = await scheduler.check()

        assert len(escalations) == 1
        assert escalations[0].triggered_by == '_timer'

    async def test_scheduler_postpones_when_console_active(self) -> None:
        """When console is active, free-time is postponed."""
        presence = PresenceDetector(console_timeout=3600)

        # Mark console as recently active
        await asyncio.to_thread(
            ConsoleState.objects.update_or_create,
            pk=1,
            defaults={
                'last_activity': timezone.now(),
                'is_active': True,
            },
        )

        scheduler = FreeTimeScheduler(interval_hours=0.001, presence=presence)
        scheduler._next_free_time = time.monotonic() - 1

        escalations = await scheduler.check()

        assert len(escalations) == 0
        # Timer should have been pushed out
        assert scheduler.seconds_until_next > 0

    async def test_escalation_consumed_immediately(self) -> None:
        """Pending escalations are consumed immediately regardless of timer."""
        presence = PresenceDetector(console_timeout=3600)
        scheduler = FreeTimeScheduler(interval_hours=100, presence=presence)

        # Create an unconsumed escalation
        await asyncio.to_thread(
            Escalation.objects.create,
            triggered_by='social_cortex',
            escalation_score=0.85,
            context_summary='Operator seems distressed',
        )

        escalations = await scheduler.check()

        assert len(escalations) == 1
        assert escalations[0].triggered_by == 'social_cortex'
        assert escalations[0].consumed is True

        # Verify it was consumed in DB
        esc = await asyncio.to_thread(Escalation.objects.first)
        assert esc.consumed is True
        assert esc.consumed_at is not None

    async def test_scheduler_loop_creates_session_on_escalation(self) -> None:
        """The engine's scheduler loop creates a free-time Session on escalation."""
        engine = PulseEngine(config={'free_time_interval_hours': 100})

        mock_session = MagicMock()
        mock_session.inject_text.return_value = True
        engine._session = mock_session
        engine._running = True

        # Create an escalation that will be consumed
        await asyncio.to_thread(
            Escalation.objects.create,
            triggered_by='social_cortex',
            escalation_score=0.9,
            context_summary='Need to reach out',
        )

        # Run one iteration of the scheduler loop
        with patch.object(engine, '_inject_free_time_nudge'):
            # Patch sleep to break the loop after one iteration
            iteration = 0

            async def _counted_sleep(seconds: float) -> None:
                nonlocal iteration
                iteration += 1
                if iteration >= 1:
                    engine._running = False

            with patch('asyncio.sleep', side_effect=_counted_sleep):
                await engine._scheduler_loop()

        # A free-time session should have been created
        session = await asyncio.to_thread(
            Session.objects.filter(session_type='free_time').first
        )
        assert session is not None


@pytest.mark.integration
@pytest.mark.django_db
class TestPresenceDetectionAffectsBehavior:
    """Verify presence detection affects pulse engine routing."""

    async def test_console_active_detected(self) -> None:
        """PresenceDetector correctly reports active console."""
        detector = PresenceDetector(console_timeout=3600)

        await asyncio.to_thread(
            ConsoleState.objects.update_or_create,
            pk=1,
            defaults={
                'last_activity': timezone.now(),
                'is_active': True,
            },
        )

        is_active = await detector.is_console_active()
        assert is_active is True

    async def test_console_inactive_after_timeout(self) -> None:
        """Console becomes inactive after timeout elapses."""
        detector = PresenceDetector(console_timeout=60)

        await asyncio.to_thread(
            ConsoleState.objects.update_or_create,
            pk=1,
            defaults={
                'last_activity': timezone.now() - timezone.timedelta(minutes=5),
                'is_active': True,
            },
        )

        await detector.update()

        is_active = await detector.is_console_active()
        assert is_active is False

    async def test_mark_activity_activates_console(self) -> None:
        """mark_activity() sets console to active state."""
        detector = PresenceDetector(console_timeout=3600)

        # Start inactive
        await asyncio.to_thread(
            ConsoleState.objects.update_or_create,
            pk=1,
            defaults={
                'last_activity': timezone.now() - timezone.timedelta(hours=2),
                'is_active': False,
            },
        )

        await detector.mark_activity()

        is_active = await detector.is_console_active()
        assert is_active is True

    async def test_outbox_routes_when_console_inactive(self) -> None:
        """Outbound messages are processed when console is inactive (SMS path)."""
        # Clear any leftover outbound messages from prior tests
        await asyncio.to_thread(
            Message.objects.filter(direction='outbound', processed=False).delete
        )

        mock_transport = MagicMock(return_value=True)

        await asyncio.to_thread(
            Message.objects.create,
            direction='outbound',
            text='Routed via SMS',
            sender='social_cortex',
        )

        processor = OutboxProcessor(transport=mock_transport, poll_interval=1)
        count = await processor.process()

        assert count == 1
        mock_transport.assert_called_once_with('Routed via SMS')

    async def test_presence_update_transitions_correctly(self) -> None:
        """Presence detector transitions from active to inactive correctly."""
        detector = PresenceDetector(console_timeout=10)

        # Set as active recently
        await asyncio.to_thread(
            ConsoleState.objects.update_or_create,
            pk=1,
            defaults={
                'last_activity': timezone.now(),
                'is_active': True,
            },
        )

        await detector.update()
        assert await detector.is_console_active() is True

        # Backdate activity to trigger inactive
        await asyncio.to_thread(
            ConsoleState.objects.filter(pk=1).update,
            last_activity=timezone.now() - timezone.timedelta(seconds=30),
        )

        await detector.update()
        assert await detector.is_console_active() is False
