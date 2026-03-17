"""Tests for apps.brain.continuous_region -- ContinuousRegion base class."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.brain.bus import MessageBus
from apps.brain.continuous_region import ContinuousRegion


class ConcreteSSMRegion(ContinuousRegion):
    """Minimal concrete subclass for testing ContinuousRegion."""

    name = 'test_ssm'

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.received_events: list[dict[str, Any]] = []
        self.maintenance_calls: int = 0

    async def _on_bus_event(self, message: dict[str, Any]) -> None:
        self.received_events.append(message)

    async def _maintenance_tick(self) -> None:
        self.maintenance_calls += 1
        await super()._maintenance_tick()


class FailingSSMRegion(ContinuousRegion):
    """Region that raises on first _on_bus_event, then succeeds."""

    name = 'failing_ssm'

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._call_count = 0

    async def _on_bus_event(self, message: dict[str, Any]) -> None:
        self._call_count += 1
        if self._call_count == 1:
            raise RuntimeError('simulated SSM failure')

    async def _maintenance_tick(self) -> None:
        await super()._maintenance_tick()


def _make_region(
    mock_bus: MessageBus,
    agent_config: dict[str, Any],
    cls: type[ContinuousRegion] = ConcreteSSMRegion,
    **kwargs: Any,
) -> ContinuousRegion:
    """Factory to create a ContinuousRegion with mocked dependencies."""
    return cls(
        model=None,
        gpu_device='cpu',
        bus=mock_bus,
        config=agent_config,
        model_name='test-mamba',
        device='cpu',
        **kwargs,
    )


class TestContinuousRegionInit:
    """Tests for ContinuousRegion initialization and class attributes."""

    def test_is_continuous_flag(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """ContinuousRegion sets is_continuous = True."""
        region = _make_region(mock_bus, agent_config)
        assert region.is_continuous is True

    def test_requires_model_false(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """ContinuousRegion sets requires_model = False (no Ollama needed)."""
        region = _make_region(mock_bus, agent_config)
        assert region.requires_model is False

    def test_model_name_and_device_stored(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """model_name and device kwargs are stored as attributes."""
        region = _make_region(mock_bus, agent_config)
        assert region.model_name == 'test-mamba'
        assert region.device == 'cpu'

    def test_initial_state(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """Initial mamba state attributes are None/zero."""
        region = _make_region(mock_bus, agent_config)
        assert region._mamba_model is None
        assert region._mamba_cache is None
        assert region._tokenizer is None
        assert region._messages_processed == 0

    def test_maintenance_interval_from_thresholds(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """Maintenance interval can be overridden via config thresholds."""
        agent_config['brain'] = {
            'thresholds': {
                'test_ssm': {'maintenance_interval': 30.0},
            },
        }
        region = _make_region(mock_bus, agent_config)
        assert region._maintenance_interval == 30.0

    def test_maintenance_interval_default(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """Maintenance interval defaults to 60s without config override."""
        region = _make_region(mock_bus, agent_config)
        assert region._maintenance_interval == 60.0

    def test_process_satisfies_abc(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_process() exists and returns None (satisfies BaseRegion ABC)."""
        region = _make_region(mock_bus, agent_config)
        result = asyncio.get_event_loop().run_until_complete(region._process([]))
        assert result is None


class TestLifecycle:
    """Tests for on_start() and on_stop() lifecycle hooks."""

    async def test_on_start_loads_mamba_model(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """on_start() loads the Mamba model via mamba_backend."""
        region = _make_region(mock_bus, agent_config)
        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        mock_cache = MagicMock()

        mock_backend = MagicMock()
        mock_backend.load_mamba.return_value = (mock_model, mock_tokenizer, mock_cache)

        with patch.dict('sys.modules', {'apps.brain.mamba_backend': mock_backend}):
            with patch.object(region, '_checkpoint_path', return_value=Path('/nonexistent/test_ssm.pt')):
                await region.on_start()

        mock_backend.load_mamba.assert_called_once_with('test-mamba', 'cpu')
        assert region._mamba_model is mock_model
        assert region._tokenizer is mock_tokenizer
        assert region._mamba_cache is mock_cache

    async def test_on_start_restores_checkpoint(self, mock_bus: MessageBus, agent_config: dict[str, Any], tmp_path: Path) -> None:
        """on_start() restores cache from checkpoint if file exists."""
        region = _make_region(mock_bus, agent_config)
        checkpoint = tmp_path / 'test_ssm.pt'
        checkpoint.write_bytes(b'fake checkpoint')

        mock_cache = MagicMock()
        mock_backend = MagicMock()
        mock_backend.load_mamba.return_value = (MagicMock(), MagicMock(), MagicMock())
        mock_backend.restore_cache.return_value = mock_cache

        with patch.dict('sys.modules', {'apps.brain.mamba_backend': mock_backend}):
            with patch.object(region, '_checkpoint_path', return_value=checkpoint):
                await region.on_start()

        mock_backend.restore_cache.assert_called_once_with(checkpoint, 'cpu')
        assert region._mamba_cache is mock_cache

    async def test_on_stop_checkpoints_and_releases(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """on_stop() saves checkpoint and releases GPU references."""
        region = _make_region(mock_bus, agent_config)
        region._mamba_model = MagicMock()
        region._mamba_cache = MagicMock()
        region._tokenizer = MagicMock()

        with patch.object(region, '_checkpoint', new_callable=AsyncMock) as mock_ckpt:
            await region.on_stop()

        mock_ckpt.assert_awaited_once()
        assert region._mamba_model is None
        assert region._mamba_cache is None
        assert region._tokenizer is None

    async def test_on_stop_handles_checkpoint_failure(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """on_stop() logs but does not raise if checkpoint fails."""
        region = _make_region(mock_bus, agent_config)
        region._mamba_model = MagicMock()

        with patch.object(region, '_checkpoint', new_callable=AsyncMock, side_effect=RuntimeError('disk full')):
            await region.on_stop()  # Should not raise

        # Model references should still be cleared
        assert region._mamba_model is None


class TestRunLoop:
    """Tests for the event-driven _run() main loop."""

    async def test_run_processes_bus_events(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_run() processes messages that arrive on the bus via subscriber callback."""
        region = _make_region(mock_bus, agent_config)
        region._maintenance_interval = 999.0  # Prevent maintenance during test

        with patch.object(region, '_save_health', new_callable=AsyncMock):
            region._running = True
            task = asyncio.create_task(region._run())

            # Give the loop time to subscribe and start
            await asyncio.sleep(0.05)

            # Enqueue a message directly (simulates bus callback)
            await region._enqueue_event({
                'region': 'sensory',
                'content': 'stimulus detected',
                'timestamp': 1234567890.0,
                'escalation_score': 0.3,
                'metadata': {},
            })

            await asyncio.sleep(0.1)
            region._running = False
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        assert len(region.received_events) == 1
        assert region.received_events[0]['content'] == 'stimulus detected'

    async def test_run_calls_maintenance_tick(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_run() calls _maintenance_tick() after the maintenance interval elapses."""
        region = _make_region(mock_bus, agent_config)
        region._maintenance_interval = 0.1  # Very short for test

        with patch.object(region, '_save_health', new_callable=AsyncMock):
            with patch.object(region, '_checkpoint', new_callable=AsyncMock):
                region._running = True
                task = asyncio.create_task(region._run())
                await asyncio.sleep(0.35)
                region._running = False
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        assert region.maintenance_calls >= 1

    async def test_run_handles_event_error(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_run() catches errors from _on_bus_event and reports unhealthy."""
        region = _make_region(mock_bus, agent_config, cls=FailingSSMRegion)
        region._maintenance_interval = 999.0

        health_reports: list[dict[str, Any]] = []

        async def track_health(healthy: bool, error: str = '') -> None:
            health_reports.append({'healthy': healthy, 'error': error})

        with patch.object(region, '_save_health', side_effect=track_health):
            region._running = True
            task = asyncio.create_task(region._run())

            await asyncio.sleep(0.05)
            await region._enqueue_event({
                'region': 'test', 'content': 'boom',
                'timestamp': 0.0, 'escalation_score': 0.0, 'metadata': {},
            })

            await asyncio.sleep(0.2)
            region._running = False
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        assert any(not r['healthy'] for r in health_reports)

    async def test_run_respects_stop(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_run() exits cleanly when _running is set to False."""
        region = _make_region(mock_bus, agent_config)
        region._maintenance_interval = 999.0

        with patch.object(region, '_save_health', new_callable=AsyncMock):
            region._running = True
            task = asyncio.create_task(region._run())
            await asyncio.sleep(0.05)
            region._running = False
            # Put a message to unblock the queue wait
            await region._enqueue_event({
                'region': 'test', 'content': 'wake',
                'timestamp': 0.0, 'escalation_score': 0.0, 'metadata': {},
            })
            await asyncio.sleep(0.1)

        assert task.done() or task.cancelled()

    async def test_run_increments_tick_count_on_maintenance(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_tick_count increments each time _maintenance_tick() runs."""
        region = _make_region(mock_bus, agent_config)
        region._maintenance_interval = 0.1
        assert region._tick_count == 0

        with patch.object(region, '_save_health', new_callable=AsyncMock):
            with patch.object(region, '_checkpoint', new_callable=AsyncMock):
                region._running = True
                task = asyncio.create_task(region._run())
                await asyncio.sleep(0.35)
                region._running = False
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        assert region._tick_count >= 1


class TestMaintenanceTick:
    """Tests for _maintenance_tick() default behavior."""

    async def test_maintenance_checkpoints(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_maintenance_tick() calls _checkpoint()."""
        region = _make_region(mock_bus, agent_config)

        with patch.object(region, '_checkpoint', new_callable=AsyncMock) as mock_ckpt:
            await region._maintenance_tick()

        mock_ckpt.assert_awaited_once()

    async def test_maintenance_publishes_heartbeat(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_maintenance_tick() publishes a heartbeat message to the bus."""
        region = _make_region(mock_bus, agent_config)
        region._messages_processed = 42

        published: list[dict[str, Any]] = []
        original_publish = mock_bus.publish

        async def capture(**kwargs: Any) -> None:
            published.append(kwargs)
            await original_publish(**kwargs)

        mock_bus.publish = capture  # type: ignore[assignment]

        with patch.object(region, '_checkpoint', new_callable=AsyncMock):
            await region._maintenance_tick()

        assert len(published) == 1
        assert published[0]['region'] == 'test_ssm'
        assert published[0]['content'] == 'heartbeat'
        assert published[0]['metadata']['heartbeat'] is True
        assert published[0]['metadata']['messages_processed'] == 42
        assert 'last_tick_at' in published[0]['metadata']


class TestForward:
    """Tests for the _forward() convenience method."""

    async def test_forward_calls_mamba_backend(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_forward() tokenizes + forwards through mamba_backend.forward_step()."""
        region = _make_region(mock_bus, agent_config)
        region._mamba_model = MagicMock()
        region._tokenizer = MagicMock()
        original_cache = MagicMock()
        region._mamba_cache = original_cache

        expected_result = {'logits': [0.1, 0.2]}

        mock_backend = MagicMock()
        mock_backend.forward_step.return_value = expected_result

        with patch.dict('sys.modules', {'apps.brain.mamba_backend': mock_backend}):
            result = await region._forward('hello world')

        mock_backend.forward_step.assert_called_once_with(
            region._mamba_model, region._tokenizer, original_cache, 'hello world',
        )
        assert result == expected_result
        assert region._mamba_cache is original_cache  # cache is mutated in-place, not replaced
        assert region._messages_processed == 1

    async def test_forward_increments_counter(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """Each _forward() call increments _messages_processed."""
        region = _make_region(mock_bus, agent_config)
        region._mamba_model = MagicMock()
        region._tokenizer = MagicMock()

        mock_backend = MagicMock()
        mock_backend.forward_step.return_value = ({}, MagicMock())

        with patch.dict('sys.modules', {'apps.brain.mamba_backend': mock_backend}):
            await region._forward('one')
            await region._forward('two')

        assert region._messages_processed == 2

    async def test_forward_raises_without_model(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_forward() raises RuntimeError if model is not loaded."""
        region = _make_region(mock_bus, agent_config)
        assert region._mamba_model is None

        with pytest.raises(RuntimeError, match='Mamba model not loaded'):
            await region._forward('hello')


class TestCheckpoint:
    """Tests for _checkpoint() and _checkpoint_path()."""

    async def test_checkpoint_saves_cache(self, mock_bus: MessageBus, agent_config: dict[str, Any], tmp_path: Path) -> None:
        """_checkpoint() writes cache to disk via mamba_backend."""
        region = _make_region(mock_bus, agent_config)
        region._mamba_cache = MagicMock()

        mock_backend = MagicMock()
        checkpoint_file = tmp_path / 'test_ssm.pt'
        with patch.object(region, '_checkpoint_path', return_value=checkpoint_file):
            with patch.dict('sys.modules', {'apps.brain.mamba_backend': mock_backend}):
                await region._checkpoint()

        mock_backend.checkpoint_cache.assert_called_once_with(
            region._mamba_cache, checkpoint_file,
        )

    async def test_checkpoint_skips_when_no_cache(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_checkpoint() is a no-op when _mamba_cache is None."""
        region = _make_region(mock_bus, agent_config)
        assert region._mamba_cache is None

        # Should not raise or call mamba_backend
        await region._checkpoint()

    def test_checkpoint_path_from_config(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_checkpoint_path() reads from brain.continuous.checkpoint_dir config."""
        agent_config['brain'] = {
            'continuous': {'checkpoint_dir': '/data/checkpoints'},
        }
        region = _make_region(mock_bus, agent_config)

        path = region._checkpoint_path()
        assert path == Path('/data/checkpoints/test_ssm.pt')

    def test_checkpoint_path_fallback_to_state_dir(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_checkpoint_path() falls back to state_dir/checkpoints/ without explicit config."""
        agent_config['state_dir'] = '/var/agent'
        region = _make_region(mock_bus, agent_config)

        path = region._checkpoint_path()
        assert path == Path('/var/agent/checkpoints/test_ssm.pt')

    def test_checkpoint_path_fallback_to_home(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_checkpoint_path() falls back to ~/.pyagentcrux/checkpoints/ as last resort."""
        agent_config.pop('state_dir', None)
        region = _make_region(mock_bus, agent_config)

        path = region._checkpoint_path()
        expected = Path.home() / '.pyagentcrux' / 'checkpoints' / 'test_ssm.pt'
        assert path == expected


class TestEngineCompatibility:
    """Tests that ContinuousRegion works with the existing engine loader."""

    def test_engine_passes_none_model_for_continuous(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """Engine passes model=None when requires_model is False -- region accepts it."""
        region = ConcreteSSMRegion(
            model=None, gpu_device='cpu', bus=mock_bus, config=agent_config,
        )
        assert region._model is None
        assert region.requires_model is False

    def test_constructor_signature_matches_base(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """ContinuousRegion accepts the same (model, gpu_device, bus, config) positional args."""
        region = ConcreteSSMRegion(
            model=None, gpu_device='cpu', bus=mock_bus, config=agent_config,
        )
        assert region._gpu_device == 'cpu'
        assert region._bus is mock_bus
        assert region._config is agent_config

    def test_modes_inherited(self) -> None:
        """ContinuousRegion inherits modes from BaseRegion by default."""
        assert ConcreteSSMRegion.modes == ('low_op', 'full')
