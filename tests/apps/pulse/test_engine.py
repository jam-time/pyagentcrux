"""Tests for apps.pulse.engine."""
from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.pulse.engine import PulseEngine


class TestPulseEngine:
    """Tests for PulseEngine stimulus processing and failure paths."""

    def _make_engine(self, **overrides: Any) -> PulseEngine:
        config = {'console_timeout': 3600, 'free_time_interval_hours': 4.0}
        config.update(overrides)
        with patch('apps.pulse.engine.PresenceDetector'), \
             patch('apps.pulse.engine.FreeTimeScheduler'):
            engine = PulseEngine(config)
        return engine

    def test_drain_stimulus_queue_injects_all(self) -> None:
        engine = self._make_engine()
        mock_session = MagicMock()
        mock_session.inject_text.return_value = True
        engine._session = mock_session

        mock_queue = MagicMock()
        from apps.pulse.stimulus_queue import StimulusEntry
        mock_queue.drain.return_value = [
            StimulusEntry(stimulus='msg1', source='sms', priority=2),
            StimulusEntry(stimulus='msg2', source='web', priority=3),
        ]

        with patch('apps.pulse.engine.get_stimulus_queue', return_value=mock_queue):
            engine._drain_stimulus_queue()

        assert mock_session.inject_text.call_count == 2
        mock_session.inject_text.assert_any_call('msg1')
        mock_session.inject_text.assert_any_call('msg2')

    def test_drain_stimulus_queue_requeues_on_failure(self) -> None:
        engine = self._make_engine()
        mock_session = MagicMock()
        mock_session.inject_text.return_value = False
        engine._session = mock_session

        mock_queue = MagicMock()
        from apps.pulse.stimulus_queue import StimulusEntry
        mock_queue.drain.return_value = [
            StimulusEntry(stimulus='fail-msg', source='test', priority=2),
        ]

        with patch('apps.pulse.engine.get_stimulus_queue', return_value=mock_queue):
            engine._drain_stimulus_queue()

        mock_queue.enqueue.assert_called_once_with('fail-msg', source='test', priority=2, retries=1)

    def test_drain_stimulus_queue_empty(self) -> None:
        engine = self._make_engine()
        mock_session = MagicMock()
        engine._session = mock_session

        mock_queue = MagicMock()
        mock_queue.drain.return_value = []

        with patch('apps.pulse.engine.get_stimulus_queue', return_value=mock_queue):
            engine._drain_stimulus_queue()

        mock_session.inject_text.assert_not_called()

    @pytest.mark.asyncio
    async def test_handle_system_notify_creates_message(self) -> None:
        engine = self._make_engine()
        msg = {'content': 'alert text', 'region': 'sensory', 'metadata': {'sender': 'amygdala'}}

        mock_create = AsyncMock()
        with patch('apps.pulse.engine.sync_to_async', return_value=mock_create):
            await engine._handle_system_notify(msg)

        mock_create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_handle_system_notify_empty_content_skips(self) -> None:
        engine = self._make_engine()
        msg = {'content': '', 'region': 'test'}

        mock_create = AsyncMock()
        with patch('apps.pulse.engine.sync_to_async', return_value=mock_create):
            await engine._handle_system_notify(msg)

        mock_create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_handle_system_inject_success(self) -> None:
        engine = self._make_engine()
        mock_session = MagicMock()
        mock_session.inject_text.return_value = True
        engine._session = mock_session

        msg = {'content': 'inject me', 'metadata': {'sender': 'metacognition'}}

        async def fake_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with patch('apps.pulse.engine.asyncio.to_thread', side_effect=fake_to_thread):
            await engine._handle_system_inject(msg)

        mock_session.inject_text.assert_called_once()
        call_text = mock_session.inject_text.call_args[0][0]
        assert 'inject me' in call_text
        assert 'metacognition' in call_text

    @pytest.mark.asyncio
    async def test_handle_system_inject_empty_content_skips(self) -> None:
        engine = self._make_engine()
        mock_session = MagicMock()
        engine._session = mock_session
        msg = {'content': '', 'metadata': {}}

        async def fake_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with patch('apps.pulse.engine.asyncio.to_thread', side_effect=fake_to_thread):
            await engine._handle_system_inject(msg)

        mock_session.inject_text.assert_not_called()

    @pytest.mark.asyncio
    async def test_on_new_message_injects_sms(self) -> None:
        engine = self._make_engine()
        mock_session = MagicMock()
        mock_session.inject_text.return_value = True
        engine._session = mock_session

        async def fake_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with patch('apps.pulse.engine.asyncio.to_thread', side_effect=fake_to_thread):
            await engine._on_new_message('hey there', sender='5551234')

        call_text = mock_session.inject_text.call_args[0][0]
        assert '[SMS]' in call_text

    @pytest.mark.asyncio
    async def test_on_new_message_slash_command_no_sms_prefix(self) -> None:
        """Messages starting with / should be injected without [SMS] prefix."""
        engine = self._make_engine()
        mock_session = MagicMock()
        mock_session.inject_text.return_value = True
        engine._session = mock_session

        async def fake_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with patch('apps.pulse.engine.asyncio.to_thread', side_effect=fake_to_thread):
            await engine._on_new_message('/defibrillate', sender='5551234')

        call_text = mock_session.inject_text.call_args[0][0]
        assert call_text == '/defibrillate'
        assert '[SMS]' not in call_text

    @pytest.mark.asyncio
    async def test_on_new_message_bang_command_no_sms_prefix(self) -> None:
        """Messages starting with ! should be injected without [SMS] prefix."""
        engine = self._make_engine()
        mock_session = MagicMock()
        mock_session.inject_text.return_value = True
        engine._session = mock_session

        async def fake_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with patch('apps.pulse.engine.asyncio.to_thread', side_effect=fake_to_thread):
            await engine._on_new_message('!restart', sender='5551234')

        call_text = mock_session.inject_text.call_args[0][0]
        assert call_text == '!restart'
        assert '[SMS]' not in call_text

    @pytest.mark.asyncio
    async def test_on_new_message_retries_on_failure(self) -> None:
        engine = self._make_engine()
        mock_session = MagicMock()
        mock_session.inject_text.return_value = False
        engine._session = mock_session

        async def fake_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        mock_readopt = AsyncMock()
        engine._readopt_session = mock_readopt

        mock_queue = MagicMock()
        with patch('apps.pulse.engine.asyncio.to_thread', side_effect=fake_to_thread), \
             patch('apps.pulse.engine.get_stimulus_queue', return_value=mock_queue):
            await engine._on_new_message('test', sender='5551234')

        mock_readopt.assert_awaited_once()
        mock_queue.enqueue.assert_called_once()

    @pytest.mark.asyncio
    async def test_resilient_restarts_on_crash(self) -> None:
        call_count = 0

        async def crashy() -> None:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RuntimeError('boom')
            if call_count >= 4:
                raise asyncio.CancelledError()
            # Third call: succeed and return (triggers normal-exit restart path)

        original_sleep = asyncio.sleep

        async def fast_sleep(delay: float) -> None:
            await original_sleep(0)

        with patch('apps.pulse.engine.asyncio.sleep', side_effect=fast_sleep):
            await PulseEngine._resilient(crashy, 'test', _backoff_cap=0.01)

        assert call_count >= 3

    @pytest.mark.asyncio
    async def test_resilient_stops_on_cancelled(self) -> None:
        async def cancelled_coro() -> None:
            raise asyncio.CancelledError()

        # _resilient should return (not loop) on CancelledError
        await PulseEngine._resilient(cancelled_coro, 'test')

    @pytest.mark.asyncio
    async def test_resilient_resets_backoff_after_success(self) -> None:
        """After a coroutine completes successfully, the next iteration should
        use the initial backoff (5s), not a doubled value from the previous iteration."""
        sleep_delays: list[float] = []
        call_count = 0

        async def normal_return() -> None:
            nonlocal call_count
            call_count += 1
            if call_count >= 4:
                raise asyncio.CancelledError()

        original_sleep = asyncio.sleep

        async def tracking_sleep(delay: float) -> None:
            sleep_delays.append(delay)
            await original_sleep(0)

        with patch('apps.pulse.engine.asyncio.sleep', side_effect=tracking_sleep):
            await PulseEngine._resilient(normal_return, 'test', _backoff_cap=300.0)

        # After each successful (normal) return, backoff should reset to 5.0
        # If the bug exists, we'll see [5.0, 10.0, 20.0] (doubling)
        # After fix, we should see [5.0, 5.0, 5.0] (reset each time)
        assert call_count == 4
        assert len(sleep_delays) == 3
        assert all(d == 5.0 for d in sleep_delays), (
            f'Expected all backoffs to be 5.0 (reset after success), got {sleep_delays}'
        )

    def test_drain_stimulus_queue_drops_after_max_retries(self) -> None:
        """Entries that fail injection N times should be dropped, not re-queued forever."""
        engine = self._make_engine()
        mock_session = MagicMock()
        mock_session.inject_text.return_value = False
        engine._session = mock_session

        mock_queue = MagicMock()
        from apps.pulse.stimulus_queue import StimulusEntry
        # Entry with retries already at max (2) -- next failure should drop it
        entry = StimulusEntry(stimulus='doomed', source='test', priority=2, retries=2)
        mock_queue.drain.return_value = [entry]

        with patch('apps.pulse.engine.get_stimulus_queue', return_value=mock_queue):
            engine._drain_stimulus_queue()

        # Should NOT be re-queued since it already hit max retries
        mock_queue.enqueue.assert_not_called()
