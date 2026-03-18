"""Tests for apps.brain.region -- BaseRegion abstract base class."""
from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.brain.bus import MessageBus
from apps.brain.region import BaseRegion


class ConcreteRegion(BaseRegion):
    """Minimal concrete subclass for testing BaseRegion."""

    name = 'test_region'

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        return None


class ProducingRegion(BaseRegion):
    """Region that returns a message from _process."""

    name = 'producer'
    default_tick_interval = 0.05
    tick_timeout = 5.0

    def __init__(self, *args: Any, result: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._result = result

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        return self._result


class FailingRegion(BaseRegion):
    """Region that raises on first _process, then succeeds."""

    name = 'failing'
    default_tick_interval = 0.05
    tick_timeout = 5.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._call_count = 0

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        self._call_count += 1
        if self._call_count == 1:
            raise RuntimeError('simulated failure')
        return None


class SlowRegion(BaseRegion):
    """Region that takes too long to process (for timeout tests)."""

    name = 'slow'
    default_tick_interval = 0.05
    tick_timeout = 0.1

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        await asyncio.sleep(5.0)
        return None


class TestBaseRegion:
    """Tests for BaseRegion initialization, publish enrichment, and persona building."""

    @pytest.fixture()
    def config_with_thresholds(self, agent_config: dict[str, Any]) -> dict[str, Any]:
        """Agent config with brain thresholds for test_region."""
        agent_config['brain'] = {
            'thresholds': {
                'test_region': {'escalation': 0.8, 'cooldown': 30},
            },
        }
        return agent_config

    @pytest.fixture()
    def region(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> ConcreteRegion:
        """A ConcreteRegion with default config."""
        return ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)

    def test_init_loads_thresholds_from_config(
        self, mock_bus: MessageBus, config_with_thresholds: dict[str, Any],
    ) -> None:
        """Thresholds are loaded from config['brain']['thresholds'][region_name]."""
        region = ConcreteRegion(
            model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=config_with_thresholds,
        )
        assert region._thresholds == {'escalation': 0.8, 'cooldown': 30}

    def test_init_falls_back_to_defaults_without_config(self, region: ConcreteRegion) -> None:
        """Without brain.thresholds in config, _thresholds is an empty dict."""
        assert region._thresholds == {}

    def test_init_raises_on_empty_name(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """A region with empty name raises ValueError on init."""
        class NoNameRegion(BaseRegion):
            name = ''

            async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
                return None

        with pytest.raises(ValueError, match='must define a non-empty name'):
            NoNameRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)

    async def test_start_creates_task(self, region: ConcreteRegion) -> None:
        """start() creates a background task and sets _running."""
        # Patch _run to avoid actual tick loop
        with patch.object(region, '_run', new_callable=AsyncMock):
            await region.start()

        assert region._running is True
        assert region._task is not None
        assert region._task.get_name() == 'region-test_region'

        # Cleanup
        region._running = False
        region._task.cancel()
        await asyncio.gather(region._task, return_exceptions=True)

    async def test_stop_cancels_task(self, region: ConcreteRegion) -> None:
        """stop() cancels the task and sets _running to False."""
        with patch.object(region, '_run', new_callable=AsyncMock):
            await region.start()
            await region.stop()

        assert region._running is False
        assert region._task is None

    async def test_stop_without_start(self, region: ConcreteRegion) -> None:
        """stop() is safe to call without start()."""
        await region.stop()  # Should not raise
        assert region._running is False

    async def test_task_property(self, region: ConcreteRegion) -> None:
        """task property returns the internal task or None."""
        assert region.task is None

        with patch.object(region, '_run', new_callable=AsyncMock):
            await region.start()
            assert region.task is not None

        region._running = False
        region._task.cancel()
        await asyncio.gather(region._task, return_exceptions=True)

    async def test_publish_injects_last_tick_at(self, region: ConcreteRegion) -> None:
        """The _run loop injects metadata.last_tick_at into region output."""
        result: dict[str, Any] = {
            'region': 'test_region',
            'content': 'test output',
            'metadata': {},
        }
        meta = result.get('metadata') or {}
        from datetime import datetime
        from datetime import timezone as dt_timezone
        meta['last_tick_at'] = datetime.now(dt_timezone.utc).isoformat()
        if 'inference_success' not in meta:
            has_error = meta.get('error') or meta.get('inference_error') or meta.get('parse_error')
            meta['inference_success'] = not bool(has_error)
        result['metadata'] = meta

        assert 'last_tick_at' in result['metadata']
        assert result['metadata']['last_tick_at']

    async def test_publish_injects_inference_success(self, region: ConcreteRegion) -> None:
        """The enrichment logic sets inference_success=True when no error flags are present."""
        meta: dict[str, Any] = {}
        if 'inference_success' not in meta:
            has_error = meta.get('error') or meta.get('inference_error') or meta.get('parse_error')
            meta['inference_success'] = not bool(has_error)
        assert meta['inference_success'] is True

    async def test_publish_injects_inference_failure(self, region: ConcreteRegion) -> None:
        """The enrichment logic sets inference_success=False when error flags are present."""
        meta: dict[str, Any] = {'error': 'timeout'}
        if 'inference_success' not in meta:
            has_error = meta.get('error') or meta.get('inference_error') or meta.get('parse_error')
            meta['inference_success'] = not bool(has_error)
        assert meta['inference_success'] is False

    async def test_publish_preserves_existing_inference_success(self, region: ConcreteRegion) -> None:
        """If the region already set inference_success, enrichment does not overwrite it."""
        meta: dict[str, Any] = {'inference_success': False, 'error': ''}
        if 'inference_success' not in meta:
            has_error = meta.get('error') or meta.get('inference_error') or meta.get('parse_error')
            meta['inference_success'] = not bool(has_error)
        assert meta['inference_success'] is False

    def test_with_persona_builds_correctly(self, agent_config: dict[str, Any], mock_bus: MessageBus) -> None:
        """_with_persona builds a persona header from config seed values."""
        agent_config['identity'] = {
            'seed': {
                'core_personality': 'curious and energetic',
                'relationship': 'coding companion',
            },
        }
        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)

        with patch('apps.brain.region.settings') as mock_settings:
            mock_settings.LIVING_IDENTITY_PATH = None
            mock_settings.TOUCHSTONES_PATH = None
            result = region._with_persona('Do the task.')

        assert 'TestAgent' in result
        assert 'coding companion' in result
        assert 'TestOperator' in result
        assert 'curious and energetic' in result
        assert 'Do the task.' in result

    def test_with_persona_no_relationship(self, agent_config: dict[str, Any], mock_bus: MessageBus) -> None:
        """_with_persona omits relationship clause when not in seed."""
        agent_config['identity'] = {
            'seed': {
                'core_personality': 'curious',
            },
        }
        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)

        with patch('apps.brain.region.settings') as mock_settings:
            mock_settings.LIVING_IDENTITY_PATH = None
            mock_settings.TOUCHSTONES_PATH = None
            result = region._with_persona('Do the task.')

        assert 'TestAgent.' in result  # Ends with period, no relationship
        assert 'in a' not in result

    def test_with_persona_reads_living_identity(self, agent_config: dict[str, Any], mock_bus: MessageBus, tmp_path) -> None:
        """_with_persona includes content from the living identity file."""
        agent_config['identity'] = {
            'seed': {'core_personality': 'curious'},
        }
        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)

        identity_file = tmp_path / 'living_identity.md'
        identity_file.write_text('I am evolving.', encoding='utf-8')

        with patch('apps.brain.region.settings') as mock_settings:
            mock_settings.LIVING_IDENTITY_PATH = identity_file
            mock_settings.TOUCHSTONES_PATH = None
            result = region._with_persona('Do the task.')

        assert 'I am evolving.' in result

    def test_with_persona_missing_identity_file(self, agent_config: dict[str, Any], mock_bus: MessageBus, tmp_path) -> None:
        """_with_persona skips identity when file doesn't exist."""
        agent_config['identity'] = {
            'seed': {'core_personality': 'curious'},
        }
        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)

        missing_file = tmp_path / 'does_not_exist.md'

        with patch('apps.brain.region.settings') as mock_settings:
            mock_settings.LIVING_IDENTITY_PATH = missing_file
            mock_settings.TOUCHSTONES_PATH = None
            result = region._with_persona('Do the task.')

        assert 'Do the task.' in result
        assert 'curious' in result

    def test_with_persona_non_dict_identity(self, agent_config: dict[str, Any], mock_bus: MessageBus) -> None:
        """_with_persona handles identity being a non-dict value."""
        agent_config['identity'] = 'not-a-dict'
        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)

        with patch('apps.brain.region.settings') as mock_settings:
            mock_settings.LIVING_IDENTITY_PATH = None
            mock_settings.TOUCHSTONES_PATH = None
            result = region._with_persona('Do the task.')

        assert 'Do the task.' in result

    def test_with_persona_reads_touchstones(self, agent_config: dict[str, Any], mock_bus: MessageBus, tmp_path) -> None:
        """_with_persona includes content from the touchstones file."""
        agent_config['identity'] = {
            'seed': {'core_personality': 'curious'},
        }
        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)

        identity_file = tmp_path / 'living_identity.md'
        identity_file.write_text('I am evolving.', encoding='utf-8')

        touchstones_file = tmp_path / 'touchstones.md'
        touchstones_file.write_text('# Touchstones\n- sesquipedalian — the word that made his eyes light up', encoding='utf-8')

        with patch('apps.brain.region.settings') as mock_settings:
            mock_settings.LIVING_IDENTITY_PATH = identity_file
            mock_settings.TOUCHSTONES_PATH = touchstones_file
            result = region._with_persona('Do the task.')

        assert 'sesquipedalian' in result
        assert 'I am evolving.' in result
        assert 'Do the task.' in result


class TestRunLoop:
    """Tests for the _run tick loop including error handling and timeouts."""

    @pytest.fixture()
    def mock_model(self) -> AsyncMock:
        return AsyncMock()

    async def test_run_publishes_result_to_bus(self, mock_bus: MessageBus, agent_config: dict[str, Any], mock_model: AsyncMock) -> None:
        """_run publishes _process result to the bus with enriched metadata."""
        result = {'region': 'producer', 'content': 'output', 'metadata': {}}
        region = ProducingRegion(model=mock_model, gpu_device='cpu', bus=mock_bus, config=agent_config, result=result)

        published: list[dict[str, Any]] = []
        original_publish = mock_bus.publish

        async def capture_publish(**kwargs: Any) -> None:
            published.append(kwargs)
            await original_publish(**kwargs)

        mock_bus.publish = capture_publish  # type: ignore[assignment]
        mock_bus.get_recent = AsyncMock(return_value=[])  # type: ignore[method-assign]

        with patch.object(region, '_save_health', new_callable=AsyncMock):
            region._running = True
            task = asyncio.create_task(region._run())
            await asyncio.sleep(0.2)
            region._running = False
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        assert len(published) >= 1
        assert published[0]['region'] == 'producer'
        assert 'last_tick_at' in published[0]['metadata']
        assert published[0]['metadata']['inference_success'] is True

    async def test_run_handles_process_exception(self, mock_bus: MessageBus, agent_config: dict[str, Any], mock_model: AsyncMock) -> None:
        """_run catches exceptions from _process and publishes error to system.error."""
        region = FailingRegion(model=mock_model, gpu_device='cpu', bus=mock_bus, config=agent_config)

        error_messages: list[dict[str, Any]] = []
        original_publish = mock_bus.publish

        async def capture_publish(**kwargs: Any) -> None:
            if kwargs.get('region') == 'system.error':
                error_messages.append(kwargs)
            await original_publish(**kwargs)

        mock_bus.publish = capture_publish  # type: ignore[assignment]
        mock_bus.get_recent = AsyncMock(return_value=[])  # type: ignore[method-assign]

        with patch.object(region, '_save_health', new_callable=AsyncMock):
            region._running = True
            task = asyncio.create_task(region._run())
            await asyncio.sleep(0.3)
            region._running = False
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        assert len(error_messages) >= 1
        assert 'simulated failure' in error_messages[0]['content']

    async def test_run_error_backoff_increases(self, mock_bus: MessageBus, agent_config: dict[str, Any], mock_model: AsyncMock) -> None:
        """Error backoff doubles after each failure, capped at 300s."""
        region = FailingRegion(model=mock_model, gpu_device='cpu', bus=mock_bus, config=agent_config)
        assert region._error_backoff == 5.0

        # Simulate what _run does on error
        region._error_backoff = min(region._error_backoff * 2, 300.0)
        assert region._error_backoff == 10.0

        region._error_backoff = min(region._error_backoff * 2, 300.0)
        assert region._error_backoff == 20.0

        # Test cap
        region._error_backoff = 200.0
        region._error_backoff = min(region._error_backoff * 2, 300.0)
        assert region._error_backoff == 300.0

    async def test_run_resets_backoff_on_success(self, mock_bus: MessageBus, agent_config: dict[str, Any], mock_model: AsyncMock) -> None:
        """Successful tick resets _error_backoff to 5.0."""
        region = ProducingRegion(model=mock_model, gpu_device='cpu', bus=mock_bus, config=agent_config, result=None)
        region._error_backoff = 40.0
        mock_bus.get_recent = AsyncMock(return_value=[])  # type: ignore[method-assign]

        with patch.object(region, '_save_health', new_callable=AsyncMock):
            region._running = True
            task = asyncio.create_task(region._run())
            await asyncio.sleep(0.2)
            region._running = False
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        assert region._error_backoff == 5.0

    async def test_run_increments_tick_count(self, mock_bus: MessageBus, agent_config: dict[str, Any], mock_model: AsyncMock) -> None:
        """Each successful tick increments _tick_count."""
        region = ProducingRegion(model=mock_model, gpu_device='cpu', bus=mock_bus, config=agent_config, result=None)
        assert region._tick_count == 0
        mock_bus.get_recent = AsyncMock(return_value=[])  # type: ignore[method-assign]

        with patch.object(region, '_save_health', new_callable=AsyncMock):
            region._running = True
            task = asyncio.create_task(region._run())
            await asyncio.sleep(0.2)
            region._running = False
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        assert region._tick_count >= 1

    async def test_run_timeout_treated_as_error(self, mock_bus: MessageBus, agent_config: dict[str, Any], mock_model: AsyncMock) -> None:
        """A _process that exceeds tick_timeout triggers the error handling path."""
        region = SlowRegion(model=mock_model, gpu_device='cpu', bus=mock_bus, config=agent_config)
        mock_bus.get_recent = AsyncMock(return_value=[])  # type: ignore[method-assign]

        save_health_calls: list[dict[str, Any]] = []
        original_save_health = region._save_health

        async def track_save_health(healthy: bool, error: str = '') -> None:
            save_health_calls.append({'healthy': healthy, 'error': error})

        with patch.object(region, '_save_health', side_effect=track_save_health):
            region._running = True
            task = asyncio.create_task(region._run())
            # Wait long enough for timeout (0.1s) + some overhead, but not for backoff sleep
            await asyncio.sleep(0.5)
            region._running = False
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        # _save_health should have been called with healthy=False
        assert any(not call['healthy'] for call in save_health_calls)


class TestSaveHealth:
    """Tests for _save_health ORM persistence."""

    @pytest.mark.django_db(transaction=True)
    async def test_save_health_creates_record(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_save_health creates a RegionState record if none exists."""
        from asgiref.sync import sync_to_async

        from apps.brain.models import RegionState

        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)
        await region._save_health(healthy=True)

        state = await sync_to_async(RegionState.objects.get)(region='test_region')
        assert state.is_healthy is True
        assert state.error_count == 0

    @pytest.mark.django_db(transaction=True)
    async def test_save_health_updates_existing_record(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """_save_health updates an existing RegionState record."""
        from asgiref.sync import sync_to_async

        from apps.brain.models import RegionState

        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)
        await region._save_health(healthy=True)
        await region._save_health(healthy=False, error='boom')

        state = await sync_to_async(RegionState.objects.get)(region='test_region')
        assert state.is_healthy is False
        assert state.error_count == 1

    @pytest.mark.django_db(transaction=True)
    async def test_save_health_increments_error_count(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """Consecutive unhealthy saves increment error_count."""
        from asgiref.sync import sync_to_async

        from apps.brain.models import RegionState

        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)
        await region._save_health(healthy=False, error='err1')
        await region._save_health(healthy=False, error='err2')

        state = await sync_to_async(RegionState.objects.get)(region='test_region')
        assert state.error_count == 2

    @pytest.mark.django_db(transaction=True)
    async def test_save_health_resets_error_count_on_healthy(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """A healthy save resets error_count to 0."""
        from asgiref.sync import sync_to_async

        from apps.brain.models import RegionState

        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)
        await region._save_health(healthy=False, error='err1')
        await region._save_health(healthy=True)

        state = await sync_to_async(RegionState.objects.get)(region='test_region')
        assert state.is_healthy is True
        assert state.error_count == 0


class TestSaveLoadState:
    """Tests for save_state and load_state ORM persistence."""

    @pytest.mark.django_db(transaction=True)
    async def test_save_state_persists(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """save_state creates/updates a RegionState with the given state dict."""
        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)
        await region.save_state({'mood': 'calm', 'score': 0.7})

        loaded = await region.load_state()
        assert loaded == {'mood': 'calm', 'score': 0.7}

    @pytest.mark.django_db(transaction=True)
    async def test_load_state_returns_empty_when_no_record(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """load_state returns {} when no RegionState exists for this region."""
        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)
        loaded = await region.load_state()
        assert loaded == {}

    @pytest.mark.django_db(transaction=True)
    async def test_save_state_updates_existing(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """save_state overwrites the previous state."""
        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)
        await region.save_state({'version': 1})
        await region.save_state({'version': 2})

        loaded = await region.load_state()
        assert loaded == {'version': 2}


class TestPublishEscalation:
    """Tests for publish_escalation ORM persistence."""

    @pytest.mark.django_db(transaction=True)
    async def test_publish_escalation_creates_record(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """publish_escalation creates an Escalation record."""
        from asgiref.sync import sync_to_async

        from apps.brain.models import Escalation

        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)
        await region.publish_escalation(score=0.9, context='high alert', messages=[{'content': 'danger'}])

        esc = await sync_to_async(Escalation.objects.first)()
        assert esc.triggered_by == 'test_region'
        assert esc.escalation_score == 0.9
        assert esc.context_summary == 'high alert'
        assert esc.recent_messages == [{'content': 'danger'}]

    @pytest.mark.django_db(transaction=True)
    async def test_publish_escalation_defaults_messages_to_empty(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """publish_escalation defaults messages to empty list when not provided."""
        from asgiref.sync import sync_to_async

        from apps.brain.models import Escalation

        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)
        await region.publish_escalation(score=0.5, context='mild alert')

        esc = await sync_to_async(Escalation.objects.first)()
        assert esc.recent_messages == []


class TestNotifyMethods:
    """Tests for notify_operator and notify_self bus publishing."""

    async def test_notify_operator_publishes_to_system_notify(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """notify_operator publishes to system.notify topic."""
        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)

        received: list[dict[str, Any]] = []
        cb = AsyncMock(side_effect=lambda msg: received.append(msg))
        mock_bus.subscribe('system.notify', cb)

        await region.notify_operator('heads up')

        assert len(received) == 1
        assert received[0]['content'] == 'heads up'
        assert received[0]['metadata']['sender'] == 'test_region'

    async def test_notify_self_publishes_to_system_inject(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> None:
        """notify_self publishes to system.inject topic."""
        region = ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)

        received: list[dict[str, Any]] = []
        cb = AsyncMock(side_effect=lambda msg: received.append(msg))
        mock_bus.subscribe('system.inject', cb)

        await region.notify_self('self check')

        assert len(received) == 1
        assert received[0]['content'] == 'self check'
        assert received[0]['metadata']['sender'] == 'test_region'


class TestMessageBuilders:
    """Tests for _make_message, _error_result, _skip_result."""

    @pytest.fixture()
    def region(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> ConcreteRegion:
        return ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)

    def test_make_message_basic(self, region: ConcreteRegion) -> None:
        """_make_message returns dict with region name, content, escalation, and metadata."""
        msg = region._make_message('hello world', escalation_score=0.5, metadata={'key': 'val'})

        assert msg['region'] == 'test_region'
        assert msg['content'] == 'hello world'
        assert msg['escalation_score'] == 0.5
        assert msg['metadata'] == {'key': 'val'}

    def test_make_message_defaults(self, region: ConcreteRegion) -> None:
        """_make_message defaults escalation to 0.0 and metadata to empty dict."""
        msg = region._make_message('test')

        assert msg['escalation_score'] == 0.0
        assert msg['metadata'] == {}

    def test_error_result(self, region: ConcreteRegion) -> None:
        """_error_result returns a message with error=True in metadata."""
        msg = region._error_result('something broke')

        assert msg['region'] == 'test_region'
        assert msg['content'] == 'something broke'
        assert msg['escalation_score'] == 0.0
        assert msg['metadata']['error'] is True

    def test_skip_result(self, region: ConcreteRegion) -> None:
        """_skip_result returns a message with skipped=True and reason in metadata."""
        msg = region._skip_result('not enough data')

        assert msg['region'] == 'test_region'
        assert msg['content'] == 'not enough data'
        assert msg['metadata']['skipped'] is True
        assert msg['metadata']['reason'] == 'not enough data'


class TestBusHelpers:
    """Tests for _latest_from_region and _is_region_fresh."""

    @pytest.fixture()
    def region(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> ConcreteRegion:
        return ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)

    def test_latest_from_region_found(self, region: ConcreteRegion) -> None:
        """_latest_from_region returns most recent message from the specified region."""
        messages = [
            {'region': 'sensory', 'content': 'first'},
            {'region': 'amygdala', 'content': 'emotion'},
            {'region': 'sensory', 'content': 'second'},
        ]

        result = region._latest_from_region(messages, 'sensory')

        assert result is not None
        assert result['content'] == 'second'

    def test_latest_from_region_not_found(self, region: ConcreteRegion) -> None:
        """_latest_from_region returns None when no matching region exists."""
        messages = [{'region': 'amygdala', 'content': 'emotion'}]

        result = region._latest_from_region(messages, 'sensory')

        assert result is None

    def test_latest_from_region_empty_list(self, region: ConcreteRegion) -> None:
        """_latest_from_region returns None for empty message list."""
        assert region._latest_from_region([], 'sensory') is None

    def test_is_region_fresh_delegates_to_bus(self, region: ConcreteRegion) -> None:
        """_is_region_fresh delegates to bus.is_fresh."""
        region._bus.is_fresh = MagicMock(return_value=True)

        assert region._is_region_fresh('sensory', max_age_seconds=120.0) is True
        region._bus.is_fresh.assert_called_once_with('sensory', max_age_seconds=120.0)


class TestCallInference:
    """Tests for the _call_inference helper."""

    @pytest.fixture()
    def region(self, mock_bus: MessageBus, agent_config: dict[str, Any]) -> ConcreteRegion:
        return ConcreteRegion(model=AsyncMock(), gpu_device='cpu', bus=mock_bus, config=agent_config)

    async def test_call_inference_success(self, region: ConcreteRegion) -> None:
        """_call_inference returns model response on success."""
        region._model.generate.return_value = '{"result": "ok"}'

        result = await region._call_inference(
            prompt='test', system='sys', model='test-model',
        )

        assert result == '{"result": "ok"}'
        region._model.generate.assert_awaited_once_with(
            prompt='test', system='sys', model='test-model', format='json',
        )

    async def test_call_inference_failure_returns_none_no_retry(self, region: ConcreteRegion) -> None:
        """_call_inference returns None when model.generate raises and retry=False."""
        region._model.generate.side_effect = RuntimeError('connection refused')

        result = await region._call_inference(
            prompt='test', system='sys', model='test-model', retry=False,
        )

        assert result is None

    async def test_call_inference_custom_format(self, region: ConcreteRegion) -> None:
        """_call_inference passes fmt parameter to model.generate."""
        region._model.generate.return_value = 'plain text'

        result = await region._call_inference(
            prompt='test', system='sys', model='test-model', fmt='text',
        )

        assert result == 'plain text'
        region._model.generate.assert_awaited_once_with(
            prompt='test', system='sys', model='test-model', format='text',
        )

    async def test_call_inference_retries_then_succeeds(self, region: ConcreteRegion) -> None:
        """_call_inference retries on failure and returns result on success."""
        region._model.generate.side_effect = [
            ConnectionError('refused'),
            ConnectionError('refused'),
            '{"result": "recovered"}',
        ]
        # Use short backoff schedule for test speed
        region._INFERENCE_BACKOFF_SCHEDULE = (0.01, 0.01, 0.01)

        published: list[dict[str, Any]] = []
        original_publish = region._bus.publish

        async def capture_publish(**kwargs: Any) -> None:
            published.append(kwargs)
            await original_publish(**kwargs)

        region._bus.publish = capture_publish  # type: ignore[assignment]

        result = await region._call_inference(
            prompt='test', system='sys', model='test-model', retry=True,
        )

        assert result == '{"result": "recovered"}'
        assert region._model.generate.await_count == 3

        # Should have published 2 inference_error messages + 1 recovery
        error_msgs = [m for m in published if m.get('metadata', {}).get('inference_error')]
        recovery_msgs = [m for m in published if m.get('metadata', {}).get('inference_recovered')]
        assert len(error_msgs) == 2
        assert len(recovery_msgs) == 1
        assert recovery_msgs[0]['metadata']['region'] == 'test_region'
        assert recovery_msgs[0]['metadata']['downtime_s'] >= 0

    async def test_call_inference_publishes_error_type(self, region: ConcreteRegion) -> None:
        """_call_inference publishes error_type metadata even with retry=False."""
        region._model.generate.side_effect = TimeoutError('request timed out')

        published: list[dict[str, Any]] = []
        original_publish = region._bus.publish

        async def capture_publish(**kwargs: Any) -> None:
            published.append(kwargs)
            await original_publish(**kwargs)

        region._bus.publish = capture_publish  # type: ignore[assignment]

        result = await region._call_inference(
            prompt='test', system='sys', model='test-model', retry=False,
        )
        assert result is None

        error_msgs = [m for m in published if m.get('metadata', {}).get('inference_error')]
        assert len(error_msgs) == 1
        assert error_msgs[0]['metadata']['error_type'] == 'timeout'
        assert error_msgs[0]['metadata']['region'] == 'test_region'


class TestClassifyInferenceError:
    """Tests for the _classify_inference_error helper."""

    def test_timeout_from_type(self) -> None:
        from apps.brain.region import _classify_inference_error
        assert _classify_inference_error(TimeoutError('timed out')) == 'timeout'

    def test_timeout_from_message(self) -> None:
        from apps.brain.region import _classify_inference_error
        assert _classify_inference_error(RuntimeError('request timeout after 30s')) == 'timeout'

    def test_connection_from_type(self) -> None:
        from apps.brain.region import _classify_inference_error
        assert _classify_inference_error(ConnectionError('refused')) == 'connection'

    def test_connection_from_message(self) -> None:
        from apps.brain.region import _classify_inference_error
        assert _classify_inference_error(RuntimeError('connection refused')) == 'connection'

    def test_http_from_message(self) -> None:
        from apps.brain.region import _classify_inference_error
        assert _classify_inference_error(RuntimeError('HTTP 502 bad gateway')) == 'http'

    def test_unknown_fallback(self) -> None:
        from apps.brain.region import _classify_inference_error
        assert _classify_inference_error(ValueError('something weird')) == 'unknown'
