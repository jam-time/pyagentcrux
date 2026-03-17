"""Tests for apps.brain.bus -- MessageBus pub/sub and staleness tracking."""
from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from apps.brain.bus import DEFAULT_FRESHNESS_MAX_AGE, MAX_BUFFER, MessageBus


class TestMessageBus:
    """Tests for the MessageBus class using the mock_bus fixture (no ORM)."""

    async def test_publish_stores_message(self, mock_bus: MessageBus) -> None:
        """Published messages appear in the internal buffer."""
        await mock_bus.publish(region='sensory', content='hello')
        messages = await mock_bus.drain()
        assert len(messages) == 1
        assert messages[0]['region'] == 'sensory'
        assert messages[0]['content'] == 'hello'

    async def test_subscribe_receives_messages(self, mock_bus: MessageBus) -> None:
        """A subscriber callback is invoked when a message is published to its region."""
        received: list[dict[str, Any]] = []
        callback = AsyncMock(side_effect=lambda msg: received.append(msg))

        mock_bus.subscribe('sensory', callback)
        await mock_bus.publish(region='sensory', content='stimulus')

        callback.assert_awaited_once()
        assert len(received) == 1
        assert received[0]['content'] == 'stimulus'

    async def test_staleness_tracking(self, mock_bus: MessageBus) -> None:
        """Publishing updates _last_publish_at for that region."""
        assert mock_bus._last_publish_at.get('sensory') is None
        await mock_bus.publish(region='sensory', content='tick')
        assert 'sensory' in mock_bus._last_publish_at
        assert mock_bus._last_publish_at['sensory'] <= time.time()

    async def test_is_fresh_returns_true_for_recent(self, mock_bus: MessageBus) -> None:
        """is_fresh returns True immediately after a publish."""
        await mock_bus.publish(region='sensory', content='fresh')
        assert mock_bus.is_fresh('sensory') is True

    async def test_is_fresh_returns_false_for_stale(self, mock_bus: MessageBus) -> None:
        """is_fresh returns False when the publish timestamp is older than max_age."""
        await mock_bus.publish(region='sensory', content='old')
        mock_bus._last_publish_at['sensory'] = time.time() - (DEFAULT_FRESHNESS_MAX_AGE + 10)
        assert mock_bus.is_fresh('sensory') is False

    async def test_is_fresh_returns_true_for_unknown_region(self, mock_bus: MessageBus) -> None:
        """is_fresh returns True for regions that have never published (backwards compat)."""
        assert mock_bus.is_fresh('nonexistent') is True

    async def test_is_fresh_custom_max_age(self, mock_bus: MessageBus) -> None:
        """is_fresh respects custom max_age_seconds parameter."""
        await mock_bus.publish(region='sensory', content='tick')
        mock_bus._last_publish_at['sensory'] = time.time() - 5.0
        assert mock_bus.is_fresh('sensory', max_age_seconds=10.0) is True
        assert mock_bus.is_fresh('sensory', max_age_seconds=3.0) is False

    async def test_get_region_age(self, mock_bus: MessageBus) -> None:
        """get_region_age returns seconds since last publish."""
        assert mock_bus.get_region_age('sensory') is None

        await mock_bus.publish(region='sensory', content='tick')
        age = mock_bus.get_region_age('sensory')
        assert age is not None
        assert age < 2.0

    async def test_get_region_age_returns_none_for_unknown(self, mock_bus: MessageBus) -> None:
        """get_region_age returns None for regions that have never published."""
        assert mock_bus.get_region_age('unknown') is None

    async def test_publish_with_no_subscribers(self, mock_bus: MessageBus) -> None:
        """Publishing with no subscribers succeeds without error."""
        await mock_bus.publish(region='sensory', content='no listeners')
        messages = await mock_bus.drain()
        assert len(messages) == 1

    async def test_wildcard_subscriber_receives_all(self, mock_bus: MessageBus) -> None:
        """A wildcard subscriber receives messages from any region."""
        received: list[dict[str, Any]] = []
        callback = AsyncMock(side_effect=lambda msg: received.append(msg))

        mock_bus.subscribe('*', callback)
        await mock_bus.publish(region='sensory', content='a')
        await mock_bus.publish(region='amygdala', content='b')

        assert len(received) == 2

    async def test_drain_clears_buffer(self, mock_bus: MessageBus) -> None:
        """drain() returns buffered messages and empties the buffer."""
        await mock_bus.publish(region='sensory', content='msg1')
        await mock_bus.publish(region='sensory', content='msg2')

        messages = await mock_bus.drain()
        assert len(messages) == 2

        empty = await mock_bus.drain()
        assert len(empty) == 0

    async def test_publish_metadata_preserved(self, mock_bus: MessageBus) -> None:
        """Metadata dict is preserved through publish and drain."""
        meta = {'source': 'test', 'priority': 'high'}
        await mock_bus.publish(region='sensory', content='tick', metadata=meta)
        messages = await mock_bus.drain()
        assert messages[0]['metadata'] == meta

    async def test_publish_escalation_score_preserved(self, mock_bus: MessageBus) -> None:
        """Escalation score is preserved through publish and drain."""
        await mock_bus.publish(region='sensory', content='alert', escalation_score=0.9)
        messages = await mock_bus.drain()
        assert messages[0]['escalation_score'] == 0.9

    async def test_publish_defaults_metadata_to_empty_dict(self, mock_bus: MessageBus) -> None:
        """Metadata defaults to empty dict when not provided."""
        await mock_bus.publish(region='sensory', content='bare')
        messages = await mock_bus.drain()
        assert messages[0]['metadata'] == {}

    async def test_publish_defaults_escalation_to_zero(self, mock_bus: MessageBus) -> None:
        """Escalation score defaults to 0.0 when not provided."""
        await mock_bus.publish(region='sensory', content='calm')
        messages = await mock_bus.drain()
        assert messages[0]['escalation_score'] == 0.0

    async def test_publish_message_contains_timestamp(self, mock_bus: MessageBus) -> None:
        """Published messages include a timestamp field."""
        before = time.time()
        await mock_bus.publish(region='sensory', content='timed')
        after = time.time()
        messages = await mock_bus.drain()
        assert before <= messages[0]['timestamp'] <= after

    async def test_subscribe_region_specific_ignores_other_regions(self, mock_bus: MessageBus) -> None:
        """A region-specific subscriber does not receive messages from other regions."""
        callback = AsyncMock()
        mock_bus.subscribe('amygdala', callback)
        await mock_bus.publish(region='sensory', content='not for amygdala')
        callback.assert_not_awaited()

    async def test_multiple_subscribers_same_region(self, mock_bus: MessageBus) -> None:
        """Multiple subscribers on the same region all receive the message."""
        cb1 = AsyncMock()
        cb2 = AsyncMock()
        mock_bus.subscribe('sensory', cb1)
        mock_bus.subscribe('sensory', cb2)

        await mock_bus.publish(region='sensory', content='broadcast')

        cb1.assert_awaited_once()
        cb2.assert_awaited_once()

    async def test_wildcard_plus_region_subscriber(self, mock_bus: MessageBus) -> None:
        """Both wildcard and region-specific subscribers receive the message."""
        wildcard_cb = AsyncMock()
        region_cb = AsyncMock()
        mock_bus.subscribe('*', wildcard_cb)
        mock_bus.subscribe('sensory', region_cb)

        await mock_bus.publish(region='sensory', content='dual')

        wildcard_cb.assert_awaited_once()
        region_cb.assert_awaited_once()


class TestMessageBusORM:
    """Tests for ORM-backed MessageBus methods (publish, get_recent, prune)."""

    @pytest.mark.django_db
    async def test_publish_persists_to_database(self) -> None:
        """publish() creates a BusMessage record in the database."""
        from apps.brain.models import BusMessage as BusMessageModel

        bus = MessageBus()
        await bus.publish(region='sensory', content='persisted', escalation_score=0.5, metadata={'key': 'val'})

        from asgiref.sync import sync_to_async
        count = await sync_to_async(BusMessageModel.objects.count)()
        assert count == 1

        msg = await sync_to_async(BusMessageModel.objects.first)()
        assert msg.region == 'sensory'
        assert msg.content == 'persisted'
        assert msg.escalation_score == 0.5
        assert msg.metadata == {'key': 'val'}

    @pytest.mark.django_db
    async def test_publish_orm_failure_returns_early(self) -> None:
        """When ORM persistence fails, publish returns without buffering."""
        bus = MessageBus()

        with patch('apps.brain.bus.sync_to_async') as mock_sta:
            mock_sta.return_value = AsyncMock(side_effect=RuntimeError('db down'))
            await bus.publish(region='sensory', content='fail')

        messages = await bus.drain()
        assert len(messages) == 0

    @pytest.mark.django_db
    async def test_publish_orm_failure_does_not_notify_subscribers(self) -> None:
        """When ORM persistence fails, subscribers are still notified (callbacks are after the else block)."""
        bus = MessageBus()
        cb = AsyncMock()
        bus.subscribe('sensory', cb)

        with patch('apps.brain.bus.sync_to_async') as mock_sta:
            mock_sta.return_value = AsyncMock(side_effect=RuntimeError('db down'))
            await bus.publish(region='sensory', content='fail')

        # Callbacks should NOT fire because publish returns early on ORM error
        cb.assert_not_awaited()

    @pytest.mark.django_db
    async def test_publish_subscriber_exception_logged(self) -> None:
        """Subscriber exceptions are caught and logged, not re-raised."""
        bus = MessageBus()
        failing_cb = AsyncMock(side_effect=ValueError('callback broke'))
        bus.subscribe('sensory', failing_cb)

        # Should not raise
        await bus.publish(region='sensory', content='trigger')

        failing_cb.assert_awaited_once()

    @pytest.mark.django_db
    async def test_publish_buffer_trim_on_overflow(self) -> None:
        """Buffer is trimmed to MAX_BUFFER when it overflows."""
        bus = MessageBus()

        # Pre-fill the buffer near capacity
        async with bus._buffer_lock:
            bus._message_buffer = [{'region': 'old', 'content': f'msg-{i}'} for i in range(MAX_BUFFER)]

        await bus.publish(region='sensory', content='overflow')
        assert len(bus._message_buffer) == MAX_BUFFER
        # The newest message should be at the end
        assert bus._message_buffer[-1]['content'] == 'overflow'

    @pytest.mark.django_db(transaction=True)
    async def test_get_recent_returns_messages(self) -> None:
        """get_recent() returns persisted messages in chronological order."""
        import time as _time

        before = _time.time()
        bus = MessageBus()
        await bus.publish(region='sensory', content='first')
        _time.sleep(0.01)  # Ensure distinct timestamps
        await bus.publish(region='sensory', content='second')
        _time.sleep(0.01)
        await bus.publish(region='amygdala', content='third')

        messages = await bus.get_recent(since=before)
        assert len(messages) == 3
        contents = [m['content'] for m in messages]
        assert contents == ['first', 'second', 'third']

    @pytest.mark.django_db(transaction=True)
    async def test_get_recent_filters_by_region(self) -> None:
        """get_recent(region=...) filters to a specific region."""
        import time as _time

        bus = MessageBus()
        await bus.publish(region='sensory', content='a')
        _time.sleep(0.01)
        await bus.publish(region='amygdala', content='b')

        messages = await bus.get_recent(region='sensory')
        assert len(messages) == 1
        assert messages[0]['region'] == 'sensory'

    @pytest.mark.django_db
    async def test_get_recent_respects_limit(self) -> None:
        """get_recent(limit=N) caps the number of returned messages."""
        bus = MessageBus()
        for i in range(5):
            await bus.publish(region='sensory', content=f'msg-{i}')

        messages = await bus.get_recent(limit=3)
        assert len(messages) == 3

    @pytest.mark.django_db
    async def test_get_recent_filters_by_since(self) -> None:
        """get_recent(since=...) only returns messages with timestamp >= since."""
        import time as _time

        bus = MessageBus()
        await bus.publish(region='sensory', content='old')
        _time.sleep(0.02)

        cutoff = _time.time()
        _time.sleep(0.02)
        await bus.publish(region='sensory', content='new')

        messages = await bus.get_recent(since=cutoff)
        assert len(messages) == 1
        assert messages[0]['content'] == 'new'

    @pytest.mark.django_db(transaction=True)
    async def test_prune_removes_old_messages(self) -> None:
        """prune() deletes messages older than max_age_hours."""
        from apps.brain.models import BusMessage as BusMessageModel
        from asgiref.sync import sync_to_async

        bus = MessageBus()
        # Create an old message directly in the DB
        old_ts = time.time() - (48 * 3600)  # 48 hours ago
        await sync_to_async(BusMessageModel.objects.create)(
            region='sensory', content='ancient', timestamp=old_ts,
        )
        await bus.publish(region='sensory', content='recent')

        count = await bus.prune(max_age_hours=24)
        assert count == 1

        remaining = await sync_to_async(BusMessageModel.objects.count)()
        assert remaining == 1

    @pytest.mark.django_db
    async def test_prune_returns_zero_when_nothing_to_delete(self) -> None:
        """prune() returns 0 when no messages are older than the cutoff."""
        bus = MessageBus()
        await bus.publish(region='sensory', content='fresh')
        count = await bus.prune(max_age_hours=24)
        assert count == 0
