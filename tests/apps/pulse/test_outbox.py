"""Tests for apps.pulse.outbox."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.pulse.outbox import OutboxProcessor, _BASE_BACKOFF_SECONDS, _MAX_RETRIES


class TestOutboxProcessor:
    """Tests for the OutboxProcessor outbound message queue."""

    def test_init_defaults(self) -> None:
        transport = MagicMock()
        proc = OutboxProcessor(transport=transport)
        assert proc._poll_interval == 5
        assert proc._running is False

    @pytest.mark.asyncio
    async def test_send_with_retry_success_first_attempt(self) -> None:
        transport = MagicMock(return_value=True)
        proc = OutboxProcessor(transport=transport)

        async def fake_s2a(fn):
            async def wrapper(*args, **kwargs):
                return fn(*args, **kwargs)
            return wrapper

        with patch('apps.pulse.outbox.sync_to_async', side_effect=lambda fn: _make_async(fn)):
            result = await proc._send_with_retry('hello')

        assert result is True

    @pytest.mark.asyncio
    async def test_send_with_retry_retries_on_failure(self) -> None:
        call_count = 0

        def transport_fn(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                return False
            return True

        proc = OutboxProcessor(transport=transport_fn)

        with patch('apps.pulse.outbox.sync_to_async', side_effect=lambda fn: _make_async(fn)), \
             patch('apps.pulse.outbox.asyncio.sleep', new_callable=AsyncMock):
            result = await proc._send_with_retry('hello')

        assert result is True
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_send_with_retry_all_attempts_fail(self) -> None:
        transport = MagicMock(return_value=False)
        proc = OutboxProcessor(transport=transport)

        with patch('apps.pulse.outbox.sync_to_async', side_effect=lambda fn: _make_async(fn)), \
             patch('apps.pulse.outbox.asyncio.sleep', new_callable=AsyncMock):
            result = await proc._send_with_retry('hello')

        assert result is False
        assert transport.call_count == _MAX_RETRIES

    @pytest.mark.asyncio
    async def test_send_with_retry_exception_retries(self) -> None:
        call_count = 0

        def transport_fn(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ConnectionError('boom')
            return True

        proc = OutboxProcessor(transport=transport_fn)

        with patch('apps.pulse.outbox.sync_to_async', side_effect=lambda fn: _make_async(fn)), \
             patch('apps.pulse.outbox.asyncio.sleep', new_callable=AsyncMock):
            result = await proc._send_with_retry('hello')

        assert result is True
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_send_with_retry_passes_image_path(self) -> None:
        captured_kwargs: dict = {}

        def transport_fn(*args, **kwargs):
            captured_kwargs.update(kwargs)
            return True

        proc = OutboxProcessor(transport=transport_fn)

        with patch('apps.pulse.outbox.sync_to_async', side_effect=lambda fn: _make_async(fn)):
            await proc._send_with_retry('hello', image_path='/tmp/img.png')

        assert captured_kwargs.get('image_path') == '/tmp/img.png'

    @pytest.mark.asyncio
    @pytest.mark.django_db(transaction=True)
    async def test_process_sends_pending_messages(self) -> None:
        from apps.pulse.models import Message

        msg = await asyncio.to_thread(
            Message.objects.create,
            direction='outbound',
            text='send me',
            processed=False,
            send_failed=False,
        )

        transport = MagicMock(return_value=True)
        proc = OutboxProcessor(transport=transport)

        # Mock _send_with_retry to return True
        async def fake_send(*args, **kwargs):
            return True

        proc._send_with_retry = fake_send  # type: ignore[assignment]
        count = await proc.process()

        assert count == 1
        await asyncio.to_thread(msg.refresh_from_db)
        assert msg.processed is True

    @pytest.mark.asyncio
    @pytest.mark.django_db(transaction=True)
    async def test_process_marks_permanently_failed(self) -> None:
        from apps.pulse.models import Message

        msg = await asyncio.to_thread(
            Message.objects.create,
            direction='outbound',
            text='will fail',
            processed=False,
            send_failed=False,
            send_attempts=_MAX_RETRIES - 1,
        )

        transport = MagicMock()
        proc = OutboxProcessor(transport=transport)

        async def fake_send(*args, **kwargs):
            return False

        proc._send_with_retry = fake_send  # type: ignore[assignment]

        with patch('apps.brain.engine.BrainEngine') as mock_brain:
            mock_brain.get_bus.return_value = None
            count = await proc.process()

        assert count == 0
        await asyncio.to_thread(msg.refresh_from_db)
        assert msg.send_failed is True
        assert msg.processed is True

    @pytest.mark.asyncio
    @pytest.mark.django_db(transaction=True)
    async def test_process_skips_already_processed(self) -> None:
        from apps.pulse.models import Message

        await asyncio.to_thread(
            Message.objects.create,
            direction='outbound',
            text='already done',
            processed=True,
            send_failed=False,
        )

        transport = MagicMock()
        proc = OutboxProcessor(transport=transport)

        async def fake_send(*args, **kwargs):
            return True

        proc._send_with_retry = fake_send  # type: ignore[assignment]
        count = await proc.process()
        assert count == 0

    @pytest.mark.asyncio
    async def test_start_loop_runs_and_stops(self) -> None:
        transport = MagicMock()
        proc = OutboxProcessor(transport=transport, poll_interval=1)

        process_count = 0

        async def fake_process() -> int:
            nonlocal process_count
            process_count += 1
            if process_count >= 2:
                proc._running = False
            return 0

        proc.process = fake_process  # type: ignore[assignment]

        with patch('apps.pulse.outbox.asyncio.sleep', new_callable=AsyncMock):
            await proc.start()

        assert process_count >= 2

    @pytest.mark.asyncio
    async def test_stop_sets_running_false(self) -> None:
        transport = MagicMock()
        proc = OutboxProcessor(transport=transport)
        proc._running = True
        await proc.stop()
        assert proc._running is False


def _make_async(fn):
    """Wrap a sync callable into an async callable (mimics sync_to_async)."""
    async def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)
    return wrapper
