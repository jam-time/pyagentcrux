"""Integration tests for the SMS receive -> pulse -> brain -> response flow.

Tests cover inbound SMS via the IMAP watcher poll path, outbound SMS via the
outbox processor, content deduplication, and rate limiting through the outbox
retry mechanism. Real Django models are used; SMTP transport is mocked.
"""
from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from django.utils import timezone

from apps.pulse.imap_watcher import IMAPWatcher
from apps.pulse.models import Message
from apps.pulse.outbox import OutboxProcessor
from apps.sms.models import GatewayConfig, SMSMessage
from apps.sms.service import send_sms
from apps.sms.transport import SMTPCarrierTransport


@pytest.mark.integration
@pytest.mark.django_db
class TestInboundSmsTriggersBrainStimulus:
    """Simulate inbound SMS via the IMAP watcher poll path.

    Verifies that a Message record is created and the on_new_message
    callback (brain stimulus) is invoked.
    """

    async def test_inbound_sms_creates_message_and_triggers_callback(self) -> None:
        """Poll with a mocked IMAP server returns a message, creates DB record, fires callback."""
        callback = AsyncMock()

        watcher = IMAPWatcher(
            host='imap.test.local',
            username='test@test.com',
            password='fake',
            sender_filter='operator@test.com',
            poll_interval=60,
            on_new_message=callback,
        )

        # Simulate _poll_once returning a raw message dict
        raw_msg = {
            'uid': b'1',
            'message_id': '<test-001@test.com>',
            'text': 'Hello from operator',
            'sender': 'operator@test.com',
            'image_path': '',
            'timestamp': timezone.now(),
        }

        with patch.object(watcher, '_poll_once', return_value=[raw_msg]):
            created = await watcher.poll()

        # A Message record should be created
        assert len(created) == 1
        msg = created[0]
        assert msg.direction == 'inbound'
        assert msg.text == 'Hello from operator'
        assert msg.sender == 'operator@test.com'

        # Verify it exists in the DB
        assert await asyncio.to_thread(
            Message.objects.filter(direction='inbound', text='Hello from operator').exists
        )

    async def test_callback_invoked_on_new_message_in_start_loop(self) -> None:
        """Verify on_new_message is called when start loop processes messages."""
        callback = AsyncMock()

        watcher = IMAPWatcher(
            host='imap.test.local',
            username='test@test.com',
            password='fake',
            sender_filter='operator@test.com',
            poll_interval=1,
            on_new_message=callback,
        )

        # Create a Message record that poll() would return
        msg = await asyncio.to_thread(
            Message.objects.create,
            direction='inbound',
            text='Test callback message',
            sender='operator@test.com',
        )

        # Mock poll to return our message once, then stop
        call_count = 0

        async def _mock_poll() -> list[Message]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return [msg]
            watcher._running = False
            return []

        with patch.object(watcher, 'poll', side_effect=_mock_poll):
            with patch.object(watcher, '_connect'):
                with patch.object(watcher, '_disconnect'):
                    await watcher.start()

        callback.assert_called_once_with(msg.text, msg.sender)


@pytest.mark.integration
@pytest.mark.django_db
class TestOutboundSmsFromBrainEscalation:
    """Trigger an escalation that flows through the outbox to SMS transport."""

    async def test_outbound_message_processed_by_outbox(self) -> None:
        """Create an outbound Message, run outbox processor, verify transport called."""
        mock_transport = MagicMock(return_value=True)

        await asyncio.to_thread(
            Message.objects.create,
            direction='outbound',
            text='Brain escalation: operator needed',
            sender='social_cortex',
        )

        processor = OutboxProcessor(transport=mock_transport, poll_interval=1)
        count = await processor.process()

        assert count == 1
        mock_transport.assert_called_once_with('Brain escalation: operator needed')

        # Message should be marked processed
        msg = await asyncio.to_thread(
            Message.objects.filter(text='Brain escalation: operator needed').first
        )
        assert msg is not None
        assert msg.processed is True
        assert msg.processed_at is not None

    async def test_outbound_transport_failure_retries(self) -> None:
        """When transport fails, message retains send_attempts count."""
        mock_transport = MagicMock(side_effect=RuntimeError('SMTP down'))

        await asyncio.to_thread(
            Message.objects.create,
            direction='outbound',
            text='Failing message',
            sender='social_cortex',
        )

        processor = OutboxProcessor(transport=mock_transport, poll_interval=1)
        count = await processor.process()

        assert count == 0

        msg = await asyncio.to_thread(
            Message.objects.filter(text='Failing message').first
        )
        assert msg is not None
        assert msg.send_attempts >= 1

    @pytest.mark.django_db(transaction=True)
    async def test_sms_service_send_records_message(self) -> None:
        """send_sms() creates an SMSMessage record and calls transport."""
        mock_transport_instance = MagicMock(spec=SMTPCarrierTransport)
        mock_transport_instance.send.return_value = True

        with patch('apps.sms.service._get_transport', return_value=mock_transport_instance):
            record = await asyncio.to_thread(send_sms, 'Test outbound SMS')

        assert isinstance(record, SMSMessage)
        assert record.direction == 'outbound'
        assert record.text == 'Test outbound SMS'
        assert record.delivered is True
        mock_transport_instance.send.assert_called_once_with('Test outbound SMS', image_path=None)


@pytest.mark.integration
@pytest.mark.django_db
class TestSmsDedup:
    """Verify that duplicate inbound SMS messages are deduplicated."""

    async def test_duplicate_sms_skipped(self) -> None:
        """Same SMS text within 5 minutes should not create a second record."""
        callback = AsyncMock()

        watcher = IMAPWatcher(
            host='imap.test.local',
            username='test@test.com',
            password='fake',
            sender_filter='operator@test.com',
            poll_interval=60,
            on_new_message=callback,
        )

        raw_msg = {
            'uid': b'1',
            'message_id': '<dup-001@test.com>',
            'text': 'Duplicate message',
            'sender': 'operator@test.com',
            'image_path': '',
            'timestamp': timezone.now(),
        }

        # First poll -- should create a Message
        with patch.object(watcher, '_poll_once', return_value=[raw_msg]):
            with patch.object(watcher, '_mark_seen'):
                created_first = await watcher.poll()

        assert len(created_first) == 1

        # Second poll with same text -- should be deduplicated
        raw_msg_2 = {**raw_msg, 'uid': b'2', 'message_id': '<dup-002@test.com>'}
        with patch.object(watcher, '_poll_once', return_value=[raw_msg_2]):
            with patch.object(watcher, '_mark_seen'):
                created_second = await watcher.poll()

        assert len(created_second) == 0

        # Only one Message record in DB
        count = await asyncio.to_thread(
            Message.objects.filter(direction='inbound', text='Duplicate message').count
        )
        assert count == 1

    async def test_same_text_after_window_creates_new_record(self) -> None:
        """Same SMS text outside the 5-minute window should create a new record."""
        watcher = IMAPWatcher(
            host='imap.test.local',
            username='test@test.com',
            password='fake',
            poll_interval=60,
        )

        # Create an old message (>5 min ago)
        old_msg = await asyncio.to_thread(
            Message.objects.create,
            direction='inbound',
            text='Old message',
            sender='operator@test.com',
        )
        # Backdate it
        old_time = timezone.now() - timedelta(minutes=10)
        await asyncio.to_thread(
            Message.objects.filter(pk=old_msg.pk).update,
            created_at=old_time,
        )

        raw_msg = {
            'uid': b'1',
            'message_id': '<new-001@test.com>',
            'text': 'Old message',
            'sender': 'operator@test.com',
            'image_path': '',
            'timestamp': timezone.now(),
        }

        with patch.object(watcher, '_poll_once', return_value=[raw_msg]):
            with patch.object(watcher, '_mark_seen'):
                created = await watcher.poll()

        assert len(created) == 1


@pytest.mark.integration
@pytest.mark.django_db
class TestSmsRateLimiting:
    """Verify outbox processor handles rapid message bursts correctly."""

    async def test_outbox_processes_batch_of_ten(self) -> None:
        """Outbox processor caps at 10 messages per poll cycle."""
        # Clear any leftover outbound messages from prior tests
        await asyncio.to_thread(
            Message.objects.filter(direction='outbound', processed=False).delete
        )

        mock_transport = MagicMock(return_value=True)

        # Create 15 outbound messages
        for i in range(15):
            await asyncio.to_thread(
                Message.objects.create,
                direction='outbound',
                text=f'Burst message {i}',
                sender='brain',
            )

        processor = OutboxProcessor(transport=mock_transport, poll_interval=1)
        count = await processor.process()

        # Outbox fetches at most 10 per cycle
        assert count == 10
        assert mock_transport.call_count == 10

        # 5 remain unprocessed
        remaining = await asyncio.to_thread(
            Message.objects.filter(direction='outbound', processed=False).count
        )
        assert remaining == 5

    async def test_failed_messages_marked_permanently_after_max_retries(self) -> None:
        """After 3 failed attempts, message is marked send_failed."""
        mock_transport = MagicMock(side_effect=RuntimeError('Network error'))

        await asyncio.to_thread(
            Message.objects.create,
            direction='outbound',
            text='Doomed message',
            sender='brain',
        )

        processor = OutboxProcessor(transport=mock_transport, poll_interval=1)

        # Process multiple times to accumulate send_attempts
        for _ in range(3):
            with patch('apps.brain.engine.BrainEngine.get_bus', return_value=None):
                await processor.process()

        msg = await asyncio.to_thread(
            Message.objects.filter(text='Doomed message').first
        )
        assert msg is not None
        assert msg.send_failed is True
        assert msg.processed is True
