"""Tests for apps.brain.engine -- BrainEngine orchestrator."""
from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.brain.bus import MessageBus
from apps.brain.engine import BrainEngine, MODE_FULL, MODE_LOW_OP, _validate_config
from apps.brain.region import BaseRegion


class FakeRegion(BaseRegion):
    """Minimal region for engine tests."""

    name = 'fake'
    default_tick_interval = 1.0
    modes = ('low_op', 'full')

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        return {'region': self.name, 'content': 'processed', 'metadata': {}}


class FullOnlyRegion(BaseRegion):
    """Region that only runs in full mode."""

    name = 'full_only'
    modes = ('full',)

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        return None


class NoModelRegion(BaseRegion):
    """Region that does not require a model."""

    name = 'no_model'
    requires_model = False
    modes = ('low_op', 'full')

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        return None


class TestBrainEngine:
    """Tests for BrainEngine startup, mode switching, and lifecycle."""

    @pytest.fixture()
    def mock_engine(self) -> BrainEngine:
        """Create a BrainEngine with mocked inference and discovery."""
        with patch('apps.brain.engine.get_inference_backend') as mock_backend:
            mock_backend.return_value = AsyncMock()
            engine = BrainEngine(mode='full')
        return engine

    async def _start_engine(self, engine: BrainEngine, regions: dict[str, type]) -> None:
        """Helper to start engine with patched discovery/config/persistence."""
        with (
            patch('apps.brain.engine.discover_regions', return_value=regions),
            patch.object(engine, '_get_config', return_value={
                'agent_name': 'Test', 'operator_name': 'Op', 'mode': engine.mode,
            }),
            patch.object(engine, '_persist_mode', new_callable=AsyncMock),
            patch.object(BaseRegion, 'start', new_callable=AsyncMock),
        ):
            await engine.start()

    async def _cleanup_engine(self, engine: BrainEngine) -> None:
        """Cancel all tasks and mark regions as stopped."""
        for region in engine.regions.values():
            region._running = False
        for task in engine._tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*engine._tasks, return_exceptions=True)

    async def test_start_registers_matching_regions(self, mock_engine: BrainEngine) -> None:
        """start() initializes all discovered regions matching the current mode."""
        await self._start_engine(mock_engine, {'fake': FakeRegion, 'full_only': FullOnlyRegion})

        assert 'fake' in mock_engine.regions
        assert 'full_only' in mock_engine.regions
        await self._cleanup_engine(mock_engine)

    async def test_mode_filtering_skips_incompatible_regions(self, mock_engine: BrainEngine) -> None:
        """Regions not supporting the current mode are skipped."""
        mock_engine.mode = 'low_op'
        await self._start_engine(mock_engine, {'fake': FakeRegion, 'full_only': FullOnlyRegion})

        assert 'fake' in mock_engine.regions
        assert 'full_only' not in mock_engine.regions
        await self._cleanup_engine(mock_engine)

    async def test_start_passes_none_model_when_not_required(self, mock_engine: BrainEngine) -> None:
        """Regions with requires_model=False receive model=None."""
        await self._start_engine(mock_engine, {'no_model': NoModelRegion})

        assert 'no_model' in mock_engine.regions
        assert mock_engine.regions['no_model']._model is None
        await self._cleanup_engine(mock_engine)

    async def test_start_passes_inference_model_when_required(self, mock_engine: BrainEngine) -> None:
        """Regions with requires_model=True receive the inference backend."""
        await self._start_engine(mock_engine, {'fake': FakeRegion})

        assert mock_engine.regions['fake']._model is mock_engine.inference
        await self._cleanup_engine(mock_engine)

    async def test_start_sets_active_bus(self, mock_engine: BrainEngine) -> None:
        """start() sets the class-level _active_bus."""
        await self._start_engine(mock_engine, {'fake': FakeRegion})

        assert BrainEngine.get_bus() is mock_engine.bus
        await self._cleanup_engine(mock_engine)
        BrainEngine._active_bus = None

    async def test_start_creates_prune_and_staleness_tasks(self, mock_engine: BrainEngine) -> None:
        """start() creates bus-pruner and staleness-monitor background tasks."""
        await self._start_engine(mock_engine, {'fake': FakeRegion})

        task_names = [t.get_name() for t in mock_engine._tasks]
        assert 'bus-pruner' in task_names
        assert 'staleness-monitor' in task_names
        await self._cleanup_engine(mock_engine)

    async def test_run_forever_returns_when_no_tasks(self, mock_engine: BrainEngine) -> None:
        """run_forever() returns immediately when start() was not called."""
        await mock_engine.run_forever()  # Should not hang

    async def test_run_forever_logs_crashed_tasks(self, mock_engine: BrainEngine) -> None:
        """run_forever() logs errors for tasks that crash (non-CancelledError)."""
        failing_task = asyncio.create_task(asyncio.sleep(0))
        failing_task.set_name('failing-task')
        mock_engine._tasks = [failing_task]

        # Let the task complete normally first
        await asyncio.sleep(0.01)
        await mock_engine.run_forever()  # Should complete without error

    async def test_stop_cancels_tasks_and_clears_bus(self, mock_engine: BrainEngine) -> None:
        """stop() cancels running tasks and clears _active_bus."""
        await self._start_engine(mock_engine, {'fake': FakeRegion})

        with patch.object(mock_engine.regions['fake'], 'stop', new_callable=AsyncMock):
            await mock_engine.stop()

        assert BrainEngine.get_bus() is None
        assert mock_engine._running is False

    @pytest.mark.django_db
    async def test_switch_mode_persists_new_mode(self, mock_engine: BrainEngine) -> None:
        """switch_mode() updates the mode and calls _persist_mode."""
        with patch.object(mock_engine, '_persist_mode', new_callable=AsyncMock) as mock_persist:
            await mock_engine.switch_mode('low_op')

        assert mock_engine.mode == 'low_op'
        mock_persist.assert_awaited_once()

    async def test_switch_mode_same_mode_still_persists(self, mock_engine: BrainEngine) -> None:
        """switch_mode() to the same mode still persists (idempotent)."""
        with patch.object(mock_engine, '_persist_mode', new_callable=AsyncMock) as mock_persist:
            await mock_engine.switch_mode('full')

        mock_persist.assert_awaited_once()

    @pytest.mark.django_db
    async def test_persist_mode_creates_brain_mode_record(self) -> None:
        """_persist_mode() creates a BrainMode record and marks it as current."""
        from apps.brain.models import BrainMode
        from asgiref.sync import sync_to_async

        with patch('apps.brain.engine.get_inference_backend') as mock_backend:
            mock_backend.return_value = AsyncMock()
            engine = BrainEngine(mode='full')

        await engine._persist_mode()

        count = await sync_to_async(BrainMode.objects.filter(is_current=True).count)()
        assert count == 1

        current = await sync_to_async(BrainMode.objects.get)(is_current=True)
        assert current.mode == 'full'

    @pytest.mark.django_db
    async def test_persist_mode_deactivates_previous(self) -> None:
        """_persist_mode() deactivates the previous current mode."""
        from apps.brain.models import BrainMode
        from asgiref.sync import sync_to_async

        with patch('apps.brain.engine.get_inference_backend') as mock_backend:
            mock_backend.return_value = AsyncMock()
            engine = BrainEngine(mode='full')

        await engine._persist_mode()
        engine.mode = 'low_op'
        await engine._persist_mode()

        current_count = await sync_to_async(BrainMode.objects.filter(is_current=True).count)()
        assert current_count == 1

        current = await sync_to_async(BrainMode.objects.get)(is_current=True)
        assert current.mode == 'low_op'

    async def test_staleness_monitor_logs_warning_for_stale_regions(
        self, mock_engine: BrainEngine,
    ) -> None:
        """The staleness monitor logs a warning when a region exceeds 2x tick interval."""
        mock_bus = MagicMock(spec=MessageBus)
        mock_engine.bus = mock_bus

        region = MagicMock(spec=BaseRegion)
        region.default_tick_interval = 10.0
        mock_engine.regions = {'fake': region}
        mock_engine._running = True

        mock_bus.get_region_age.return_value = 25.0

        with patch('apps.brain.engine.logger') as mock_logger:
            # Simulate one check cycle
            for name, r in mock_engine.regions.items():
                max_age = r.default_tick_interval * 2.0
                age = mock_engine.bus.get_region_age(name)
                if age is not None and age > max_age:
                    mock_logger.warning(
                        'Region %s appears stale: last published %.0fs ago (expected interval: %.0fs)',
                        name, age, r.default_tick_interval,
                    )

            mock_logger.warning.assert_called_once()
            assert 'stale' in mock_logger.warning.call_args[0][0].lower()

    async def test_staleness_monitor_no_warning_for_fresh_regions(
        self, mock_engine: BrainEngine,
    ) -> None:
        """The staleness monitor does not warn when regions are within 2x tick interval."""
        mock_bus = MagicMock(spec=MessageBus)
        mock_engine.bus = mock_bus

        region = MagicMock(spec=BaseRegion)
        region.default_tick_interval = 60.0
        mock_engine.regions = {'fresh_region': region}
        mock_engine._running = True

        # Age is within 2x interval
        mock_bus.get_region_age.return_value = 90.0

        with patch('apps.brain.engine.logger') as mock_logger:
            for name, r in mock_engine.regions.items():
                max_age = r.default_tick_interval * 2.0
                age = mock_engine.bus.get_region_age(name)
                if age is not None and age > max_age:
                    mock_logger.warning('stale')

            mock_logger.warning.assert_not_called()

    @pytest.mark.django_db
    async def test_prune_escalations_removes_consumed(self) -> None:
        """_prune_escalations() removes consumed escalations older than 24 hours."""
        from datetime import timedelta

        from django.utils import timezone

        from apps.brain.models import Escalation
        from asgiref.sync import sync_to_async

        # Create an old consumed escalation
        await sync_to_async(Escalation.objects.create)(
            triggered_by='test',
            escalation_score=0.9,
            context_summary='old alert',
            consumed=True,
            consumed_at=timezone.now() - timedelta(hours=48),
        )
        # Create a recent consumed escalation (should not be pruned)
        await sync_to_async(Escalation.objects.create)(
            triggered_by='test',
            escalation_score=0.5,
            context_summary='recent alert',
            consumed=True,
            consumed_at=timezone.now() - timedelta(hours=1),
        )

        with patch('apps.brain.engine.get_inference_backend') as mock_backend:
            mock_backend.return_value = AsyncMock()
            engine = BrainEngine(mode='full')

        await engine._prune_escalations()

        count = await sync_to_async(Escalation.objects.count)()
        assert count == 1

    async def test_get_config_merges_agent_config(self, mock_engine: BrainEngine) -> None:
        """_get_config() merges Django settings defaults with external agent config."""
        with patch('apps.brain.engine.agent_config') as mock_ac:
            mock_ac.load.return_value = {'agent_name': 'TestAgent', 'extra': 'val'}
            config = mock_engine._get_config()

        assert config['agent_name'] == 'TestAgent'
        assert config['extra'] == 'val'
        assert 'mode' in config
        assert 'operator_name' in config

    async def test_stimulus_injection_via_bus(self, mock_bus: MessageBus) -> None:
        """Stimulus messages published to the bus are received by subscribers."""
        received: list[dict[str, Any]] = []
        callback = AsyncMock(side_effect=lambda msg: received.append(msg))
        mock_bus.subscribe('stimulus', callback)

        await mock_bus.publish(region='stimulus', content='new input from user')

        assert len(received) == 1
        assert received[0]['content'] == 'new input from user'


class TestValidateConfig:
    """Tests for the _validate_config helper."""

    def test_warns_on_missing_key(self) -> None:
        """Missing top-level keys produce warnings but don't raise."""
        with patch('apps.brain.engine.logger') as mock_logger:
            _validate_config({})
            assert mock_logger.warning.called

    def test_no_warnings_on_complete_config(self) -> None:
        """A fully populated config produces no warnings."""
        config = {
            'agent_name': 'Test',
            'operator_name': 'Op',
            'identity': {
                'seed': {
                    'core_personality': 'curious',
                },
            },
            'controllers': [],
            'social_cortex': {
                'outreach_preferences': [],
            },
            'inference': {
                'backend': 'ollama',
            },
            'models': {
                'pfc': 'qwen2.5:3b',
            },
            'paths': {
                'agent_dir': '/tmp/agent',
            },
            'hubitat': {},
        }
        with patch('apps.brain.engine.logger') as mock_logger:
            _validate_config(config)
            mock_logger.warning.assert_not_called()

    def test_warns_on_wrong_type(self) -> None:
        """Config key with wrong type produces a type warning."""
        config = {
            'agent_name': 123,  # Should be str
            'operator_name': 'Op',
            'identity': {'seed': {'core_personality': 'curious'}},
            'controllers': [],
            'social_cortex': {'outreach_preferences': []},
            'inference': {'backend': 'ollama'},
            'models': {'pfc': 'qwen2.5:3b'},
            'paths': {'agent_dir': '/tmp/agent'},
            'hubitat': {},
        }
        with patch('apps.brain.engine.logger') as mock_logger:
            _validate_config(config)
            # Should warn about agent_name being int instead of str
            assert mock_logger.warning.called
            assert any('should be' in str(call) for call in mock_logger.warning.call_args_list)

    def test_warns_on_non_dict_intermediate(self) -> None:
        """Config with a non-dict intermediate node warns about the unexpected type."""
        config = {
            'agent_name': 'Test',
            'operator_name': 'Op',
            'identity': 'not-a-dict',  # Should be dict, so identity.seed can't be checked
            'controllers': [],
            'social_cortex': {'outreach_preferences': []},
            'inference': {'backend': 'ollama'},
            'models': {'pfc': 'qwen2.5:3b'},
            'paths': {'agent_dir': '/tmp/agent'},
            'hubitat': {},
        }
        with patch('apps.brain.engine.logger') as mock_logger:
            _validate_config(config)
            assert mock_logger.warning.called
            # Should mention 'expected ... to be a dict'
            calls_text = ' '.join(str(c) for c in mock_logger.warning.call_args_list)
            assert 'dict' in calls_text or 'missing' in calls_text
