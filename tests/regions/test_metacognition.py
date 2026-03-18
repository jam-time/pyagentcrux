"""Tests for the Metacognition brain region."""
from __future__ import annotations

import time
from collections import deque
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from regions.metacognition import Metacognition


def _make_metacognition(
    agent_config: dict[str, Any],
    mock_bus: Any,
    mock_inference: AsyncMock,
    thresholds: dict[str, Any] | None = None,
) -> Metacognition:
    """Build a Metacognition with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['metacognition'] = thresholds or {}
    return Metacognition(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)


@pytest.mark.django_db
class TestMetacognition:

    async def test_health_monitoring(self, agent_config, mock_bus, mock_inference):
        """_check_region_health should detect silent regions after grace period."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'silence_tolerance': 2.0,
        })
        # Set up expected intervals manually (bypass on_start which needs discover_regions)
        region._expected_intervals = {'sensory': 30.0, 'amygdala': 60.0}
        region._startup_grace_until = 0  # Skip grace period
        region._grace_transitioned = True
        region._last_seen = {
            'sensory': time.time() - 300,  # 300s ago, threshold = 30 * 2 = 60s
            'amygdala': time.time(),  # Fresh
        }

        issues = await region._check_region_health([])

        assert len(issues) == 1
        assert 'sensory' in issues[0]

    def test_inference_success_tracking(self, agent_config, mock_bus, mock_inference):
        """_check_inference_health should track success/failure from bus messages."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference)
        region._startup_grace_until = 0
        region._model_dependent_regions = {'amygdala', 'prefrontal_cortex'}
        region._inference_history = {
            'amygdala': deque(maxlen=10),
            'prefrontal_cortex': deque(maxlen=10),
        }

        messages = [
            {
                'region': 'amygdala',
                'content': 'test',
                'timestamp': time.time(),
                'escalation_score': 0.1,
                'metadata': {'inference_success': True},
            },
            {
                'region': 'prefrontal_cortex',
                'content': 'test',
                'timestamp': time.time(),
                'escalation_score': 0.1,
                'metadata': {'inference_success': False},
            },
        ]

        region._check_inference_health(messages)

        assert list(region._inference_history['amygdala']) == [True]
        assert list(region._inference_history['prefrontal_cortex']) == [False]

    def test_rolling_window_calculation(self, agent_config, mock_bus, mock_inference):
        """Rolling window should compute correct success rate."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'inference_rolling_window': 5,
            'inference_failure_threshold': 0.5,
        })
        region._startup_grace_until = 0
        region._model_dependent_regions = {'amygdala'}
        # 1 success out of 5 = 0.2 success rate, clearly below 0.5
        region._inference_history = {'amygdala': deque([False, False, False, False, True], maxlen=5)}

        with patch('regions.metacognition.asyncio.create_task'), \
             patch.object(region, 'notify_self', new_callable=AsyncMock):
            issues = region._check_inference_health([])

        # 1/5 = 0.2 success rate, which is < 0.5 threshold
        assert len(issues) == 1
        assert 'amygdala' in issues[0]
        assert 'degraded' in issues[0]

    def test_failure_threshold_triggers_alert(self, agent_config, mock_bus, mock_inference):
        """Mass inference failure should report per-region degradation issues."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'inference_failure_threshold': 0.5,
            'inference_rolling_window': 5,
        })
        region._startup_grace_until = 0
        region._model_dependent_regions = {'amygdala', 'prefrontal_cortex'}
        # Both regions failing -- 0% success rate, well below 0.5 threshold
        region._inference_history = {
            'amygdala': deque([False, False, False], maxlen=5),
            'prefrontal_cortex': deque([False, False, False], maxlen=5),
        }

        with patch('regions.metacognition.asyncio.create_task'), \
             patch.object(region, 'notify_self', new_callable=AsyncMock):
            issues = region._check_inference_health([])

        # Both should be reported as degraded
        assert len(issues) == 2
        region_names = ' '.join(issues)
        assert 'amygdala' in region_names
        assert 'prefrontal_cortex' in region_names

    async def test_alert_cooldown(self, agent_config, mock_bus, mock_inference):
        """Repeated alerts for the same region should respect cooldown."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'alert_cooldown': 1800.0,
            'silence_tolerance': 2.0,
        })
        region._expected_intervals = {'sensory': 30.0}
        region._startup_grace_until = 0
        region._grace_transitioned = True
        region._last_seen = {'sensory': time.time() - 300}

        with patch.object(region, 'notify_self', new_callable=AsyncMock) as mock_notify:
            # First check should alert
            await region._check_region_health([])
            first_call_count = mock_notify.call_count

            # Second check should be in cooldown
            await region._check_region_health([])
            assert mock_notify.call_count == first_call_count  # No new alert

    def test_threshold_config_loading(self, agent_config, mock_bus, mock_inference):
        """Thresholds from config should override defaults."""
        thresholds = {
            'silence_tolerance': 3.0,
            'alert_cooldown': 900.0,
            'health_report_interval': 300.0,
            'inference_rolling_window': 20,
            'inference_failure_threshold': 0.3,
        }
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds=thresholds)

        assert region._silence_tolerance == 3.0
        assert region._alert_cooldown == 900.0
        assert region._health_report_interval == 300.0
        assert region._inference_rolling_window == 20
        assert region._inference_failure_threshold == 0.3

    # ── on_start: region discovery and initialization ────────────────

    async def test_on_start_discovers_regions(self, agent_config, mock_bus, mock_inference):
        """on_start should discover regions and set up intervals/model deps."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference)

        mock_region_a = type('RegionA', (), {'default_tick_interval': 30.0, 'requires_model': True})
        mock_region_b = type('RegionB', (), {'default_tick_interval': 60.0, 'requires_model': False})
        discovered = {'region_a': mock_region_a, 'region_b': mock_region_b}

        with patch('regions.metacognition.discover_regions', return_value=discovered):
            await region.on_start()

        assert region._expected_intervals == {'region_a': 30.0, 'region_b': 60.0}
        assert region._model_dependent_regions == {'region_a'}
        assert 'region_a' in region._inference_history
        assert 'region_b' not in region._inference_history
        # Grace period should be set ~600s in the future
        assert region._startup_grace_until > time.time() + 590

    # ── Grace period: messages during grace should not flag issues ───

    async def test_grace_period_suppresses_issues(self, agent_config, mock_bus, mock_inference):
        """During startup grace, _check_region_health should return no issues."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference)
        region._expected_intervals = {'sensory': 30.0}
        region._startup_grace_until = time.time() + 600  # Still in grace
        region._last_seen = {'sensory': time.time() - 9999}  # Very stale

        issues = await region._check_region_health([])
        assert issues == []

    # ── Grace transition: resets never-seen regions ──────────────────

    async def test_grace_transition_resets_unseen_regions(self, agent_config, mock_bus, mock_inference):
        """After grace, regions that never emitted should get their last_seen reset."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'silence_tolerance': 2.0,
        })
        now = time.time()
        region._expected_intervals = {'sensory': 30.0, 'amygdala': 60.0}
        region._startup_grace_until = now - 1  # Grace just ended
        region._grace_transitioned = False
        # sensory was seen during grace, amygdala was not
        grace_start = region._startup_grace_until - 600.0
        region._last_seen = {
            'sensory': now - 10,        # recently seen
            'amygdala': grace_start - 5,  # never updated during grace
        }

        with patch.object(region, 'notify_self', new_callable=AsyncMock):
            await region._check_region_health([])

        assert region._grace_transitioned is True
        # amygdala should have been reset to ~now
        assert region._last_seen['amygdala'] > now - 5

    # ── Region silence detection with bus message updates ────────────

    async def test_region_health_updates_last_seen_from_messages(self, agent_config, mock_bus, mock_inference):
        """Bus messages should update _last_seen timestamps."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'silence_tolerance': 2.0,
        })
        now = time.time()
        region._expected_intervals = {'sensory': 30.0}
        region._startup_grace_until = 0
        region._grace_transitioned = True
        region._last_seen = {'sensory': now - 300}

        messages = [{'region': 'sensory', 'timestamp': now - 1}]

        with patch.object(region, 'notify_self', new_callable=AsyncMock):
            issues = await region._check_region_health(messages)

        # sensory should now be seen as recently active
        assert region._last_seen['sensory'] == pytest.approx(now - 1, abs=0.1)
        assert len(issues) == 0

    # ── RegionState fallback for silent regions ──────────────────────

    async def test_region_state_fallback_prevents_alert(self, agent_config, mock_bus, mock_inference):
        """A silent region that has fresh RegionState should not trigger an alert."""
        from asgiref.sync import sync_to_async
        from django.utils import timezone as tz

        from apps.brain.models import RegionState

        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'silence_tolerance': 2.0,
        })
        now = time.time()
        region._expected_intervals = {'hippocampus': 60.0}
        region._startup_grace_until = 0
        region._grace_transitioned = True
        region._last_seen = {'hippocampus': now - 300}

        # Create a fresh RegionState record in the test DB
        await sync_to_async(RegionState.objects.create)(
            region='hippocampus',
            state={},
            last_tick=tz.now(),
            is_healthy=True,
        )

        with patch.object(region, 'notify_self', new_callable=AsyncMock) as mock_notify:
            issues = await region._check_region_health([])

        assert len(issues) == 0
        mock_notify.assert_not_called()

    # ── Alert generation via notify_self ─────────────────────────────

    async def test_silent_region_triggers_notify_self(self, agent_config, mock_bus, mock_inference):
        """A silent region past cooldown should call notify_self."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'silence_tolerance': 2.0,
            'alert_cooldown': 0.0,  # No cooldown for this test
        })
        now = time.time()
        region._expected_intervals = {'sensory': 30.0}
        region._startup_grace_until = 0
        region._grace_transitioned = True
        region._last_seen = {'sensory': now - 300}

        with patch.object(region, 'notify_self', new_callable=AsyncMock) as mock_notify:
            issues = await region._check_region_health([])

        assert len(issues) == 1
        mock_notify.assert_called_once()
        alert_text = mock_notify.call_args[0][0]
        assert 'sensory' in alert_text
        assert 'silent' in alert_text.lower() or 'health' in alert_text.lower()

    # ── _check_region_states: unhealthy and stale detection ──────────

    async def test_check_region_states_unhealthy(self, agent_config, mock_bus, mock_inference):
        """Unhealthy regions should be reported and trigger notify_self."""
        from asgiref.sync import sync_to_async

        from apps.brain.models import RegionState

        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'alert_cooldown': 0.0,
        })
        region._startup_grace_until = 0

        await sync_to_async(RegionState.objects.create)(
            region='amygdala',
            state={},
            is_healthy=False,
            error_count=5,
            last_tick=None,
        )

        with patch.object(region, 'notify_self', new_callable=AsyncMock) as mock_notify:
            issues = await region._check_region_states()

        assert len(issues) == 1
        assert 'amygdala' in issues[0]
        assert 'unhealthy' in issues[0]
        mock_notify.assert_called_once()

    async def test_check_region_states_stale(self, agent_config, mock_bus, mock_inference):
        """Regions with stale last_tick should be flagged."""
        from datetime import datetime, timedelta
        from datetime import timezone as dt_tz

        from asgiref.sync import sync_to_async

        from apps.brain.models import RegionState

        region = _make_metacognition(agent_config, mock_bus, mock_inference)
        region._startup_grace_until = 0

        # Clear any leftover records from other tests, then create our stale one
        await sync_to_async(RegionState.objects.all().delete)()
        await sync_to_async(RegionState.objects.create)(
            region='temporal_cortex',
            state={},
            is_healthy=True,
            error_count=0,
            last_tick=datetime.now(dt_tz.utc) - timedelta(minutes=20),
        )

        issues = await region._check_region_states()

        assert len(issues) == 1
        assert 'stale' in issues[0]

    async def test_check_region_states_during_grace_returns_empty(self, agent_config, mock_bus, mock_inference):
        """During grace period, _check_region_states should return empty."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference)
        region._startup_grace_until = time.time() + 600

        issues = await region._check_region_states()
        assert issues == []

    # ── Inference health: grace period suppression ───────────────────

    def test_inference_health_during_grace_returns_empty(self, agent_config, mock_bus, mock_inference):
        """During grace period, inference health check should return no issues."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference)
        region._startup_grace_until = time.time() + 600
        region._model_dependent_regions = {'amygdala'}
        region._inference_history = {'amygdala': deque([False, False, False], maxlen=5)}

        issues = region._check_inference_health([])
        assert issues == []

    # ── Inference health: duplicate messages per tick ─────────────────

    def test_inference_health_deduplicates_per_tick(self, agent_config, mock_bus, mock_inference):
        """Only the latest message per region per tick should be tracked."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference)
        region._startup_grace_until = 0
        region._model_dependent_regions = {'amygdala'}
        region._inference_history = {'amygdala': deque(maxlen=10)}

        messages = [
            {'region': 'amygdala', 'metadata': {'inference_success': False}, 'timestamp': 1.0},
            {'region': 'amygdala', 'metadata': {'inference_success': True}, 'timestamp': 2.0},
        ]

        region._check_inference_health(messages)

        # Only one entry (latest=True because reversed iteration picks timestamp=2.0 first)
        assert len(region._inference_history['amygdala']) == 1
        assert list(region._inference_history['amygdala']) == [True]

    # ── Inference health: mass failure alert via create_task ──────────

    def test_mass_inference_failure_logs_warning(self, agent_config, mock_bus, mock_inference):
        """When >50% of model regions are degraded, a warning should be logged."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'inference_failure_threshold': 0.5,
            'alert_cooldown': 0.0,
        })
        region._startup_grace_until = 0
        region._model_dependent_regions = {'a', 'b'}
        region._inference_history = {
            'a': deque([False, False, False], maxlen=5),
            'b': deque([False, False, False], maxlen=5),
        }

        with patch('regions.metacognition.logger') as mock_logger:
            region._check_inference_health([])

        # The mass failure should log a warning (no longer fires create_task for notify_self)
        mock_logger.warning.assert_called_once()
        assert 'inference alert' in mock_logger.warning.call_args[0][1].lower()

    # ── _write_health_state: rate limiting and content ───────────────

    async def test_write_health_state_rate_limited(self, agent_config, mock_bus, mock_inference):
        """Writes should be skipped if within the health_report_interval."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'health_report_interval': 600.0,
        })
        region._last_health_write = time.time() - 10  # 10s ago, within 600s interval
        region._model_dependent_regions = set()

        with patch.object(region, 'save_state', new_callable=AsyncMock) as mock_save:
            await region._write_health_state([], [], [])

        mock_save.assert_not_called()

    async def test_write_health_state_writes_when_due(self, agent_config, mock_bus, mock_inference):
        """Writes should proceed when enough time has passed."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'health_report_interval': 600.0,
        })
        region._last_health_write = time.time() - 700  # 700s ago, past 600s interval
        region._model_dependent_regions = set()
        region._expected_intervals = {}

        with patch.object(region, 'save_state', new_callable=AsyncMock) as mock_save:
            await region._write_health_state(['issue1'], [], [])

        mock_save.assert_called_once()
        state = mock_save.call_args[0][0]
        assert state['healthy'] is False
        assert state['region_issues'] == ['issue1']

    async def test_write_health_state_includes_inference_rates(self, agent_config, mock_bus, mock_inference):
        """Health state should include per-region inference success rates."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'health_report_interval': 0.0,
        })
        region._last_health_write = 0
        region._model_dependent_regions = {'amygdala'}
        region._inference_history = {'amygdala': deque([True, True, False], maxlen=5)}
        region._expected_intervals = {}

        with patch.object(region, 'save_state', new_callable=AsyncMock) as mock_save:
            await region._write_health_state([], [], [])

        state = mock_save.call_args[0][0]
        assert state['inference_success_rates']['amygdala'] == pytest.approx(2 / 3)

    # ── _process: full integration ───────────────────────────────────

    async def test_process_healthy_returns_all_healthy(self, agent_config, mock_bus, mock_inference):
        """_process with no issues should report all healthy."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'health_report_interval': 0.0,
        })
        region._expected_intervals = {'sensory': 30.0}
        region._startup_grace_until = 0
        region._grace_transitioned = True
        region._last_seen = {'sensory': time.time()}
        region._model_dependent_regions = set()
        region._inference_history = {}
        region._last_health_write = 0

        with patch.object(region, '_check_region_states', new_callable=AsyncMock, return_value=[]), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            result = await region._process([])

        assert result is not None
        assert result['metadata']['healthy'] is True
        assert 'healthy' in result['content'].lower()
        assert result['metadata']['regions_checked'] == 1

    async def test_process_with_issues_returns_unhealthy(self, agent_config, mock_bus, mock_inference):
        """_process with issues should report unhealthy with escalation."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'health_report_interval': 0.0,
            'silence_tolerance': 2.0,
        })
        now = time.time()
        region._expected_intervals = {'sensory': 30.0}
        region._startup_grace_until = 0
        region._grace_transitioned = True
        region._last_seen = {'sensory': now - 300}
        region._model_dependent_regions = set()
        region._inference_history = {}
        region._last_health_write = 0

        with patch.object(region, '_check_region_states', new_callable=AsyncMock, return_value=[]), \
             patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch.object(region, 'notify_self', new_callable=AsyncMock):
            result = await region._process([])

        assert result is not None
        assert result['metadata']['healthy'] is False
        assert result['escalation_score'] == 0.3  # No inference issues -> 0.3

    # ── API-down detection via _check_api_down ──────────────────────

    def test_check_api_down_detects_pattern(self, agent_config, mock_bus, mock_inference):
        """3+ regions with inference errors within window should trigger API-down escalation."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'api_down_window': 60.0,
            'api_down_threshold': 3,
            'alert_cooldown': 0.0,
        })
        region._startup_grace_until = 0
        region._model_dependent_regions = {'amygdala', 'prefrontal_cortex', 'social_cortex', 'sensory'}

        now = time.time()
        err = {'inference_error': True}
        messages = [
            {'region': 'amygdala', 'timestamp': now, 'metadata': {**err, 'region': 'amygdala'}},
            {'region': 'prefrontal_cortex', 'timestamp': now, 'metadata': {**err, 'region': 'prefrontal_cortex'}},
            {'region': 'social_cortex', 'timestamp': now, 'metadata': {**err, 'region': 'social_cortex'}},
        ]

        with patch('regions.metacognition.asyncio.create_task') as mock_create_task:
            region._check_api_down(messages)

        mock_create_task.assert_called_once()
        assert region._api_down_notified is True

    def test_check_api_down_below_threshold_no_escalation(self, agent_config, mock_bus, mock_inference):
        """Fewer than threshold regions should not trigger API-down escalation."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'api_down_window': 60.0,
            'api_down_threshold': 3,
        })
        region._startup_grace_until = 0
        region._model_dependent_regions = {'amygdala', 'prefrontal_cortex', 'social_cortex'}

        now = time.time()
        err = {'inference_error': True}
        messages = [
            {'region': 'amygdala', 'timestamp': now, 'metadata': {**err, 'region': 'amygdala'}},
            {'region': 'prefrontal_cortex', 'timestamp': now, 'metadata': {**err, 'region': 'prefrontal_cortex'}},
        ]

        with patch('regions.metacognition.asyncio.create_task') as mock_create_task:
            region._check_api_down(messages)

        mock_create_task.assert_not_called()
        assert region._api_down_notified is False

    def test_check_api_down_detects_recovery(self, agent_config, mock_bus, mock_inference):
        """Recovery messages after API-down should publish recovery escalation."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'api_down_window': 60.0,
            'api_down_threshold': 3,
            'alert_cooldown': 0.0,
        })
        region._startup_grace_until = 0
        region._model_dependent_regions = {'amygdala', 'prefrontal_cortex', 'social_cortex'}
        region._api_down_notified = True
        # Pre-populate error timestamps
        now = time.time()
        region._inference_error_timestamps = {
            'amygdala': now - 10,
            'prefrontal_cortex': now - 10,
            'social_cortex': now - 10,
        }

        # Recovery messages from all regions
        rec = {'inference_recovered': True}
        messages = [
            {'region': 'amygdala', 'timestamp': now,
             'metadata': {**rec, 'region': 'amygdala', 'downtime_s': 30.0}},
            {'region': 'prefrontal_cortex', 'timestamp': now,
             'metadata': {**rec, 'region': 'prefrontal_cortex', 'downtime_s': 25.0}},
            {'region': 'social_cortex', 'timestamp': now,
             'metadata': {**rec, 'region': 'social_cortex', 'downtime_s': 28.0}},
        ]

        with patch('regions.metacognition.asyncio.create_task') as mock_create_task:
            region._check_api_down(messages)

        # Should publish recovery escalation
        mock_create_task.assert_called_once()
        assert region._api_down_notified is False

    def test_check_api_down_suppressed_during_grace(self, agent_config, mock_bus, mock_inference):
        """API-down check should be suppressed during startup grace period."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'api_down_threshold': 3,
        })
        region._startup_grace_until = time.time() + 600
        region._model_dependent_regions = {'amygdala', 'prefrontal_cortex', 'social_cortex'}

        now = time.time()
        err = {'inference_error': True}
        messages = [
            {'region': 'amygdala', 'timestamp': now, 'metadata': {**err, 'region': 'amygdala'}},
            {'region': 'prefrontal_cortex', 'timestamp': now, 'metadata': {**err, 'region': 'prefrontal_cortex'}},
            {'region': 'social_cortex', 'timestamp': now, 'metadata': {**err, 'region': 'social_cortex'}},
        ]

        with patch('regions.metacognition.asyncio.create_task') as mock_create_task:
            region._check_api_down(messages)

        mock_create_task.assert_not_called()

    async def test_process_with_inference_issues_escalates_higher(self, agent_config, mock_bus, mock_inference):
        """_process with inference issues should escalate at 0.5."""
        region = _make_metacognition(agent_config, mock_bus, mock_inference, thresholds={
            'health_report_interval': 0.0,
            'inference_failure_threshold': 0.5,
        })
        region._expected_intervals = {'amygdala': 60.0}
        region._startup_grace_until = 0
        region._grace_transitioned = True
        region._last_seen = {'amygdala': time.time()}
        region._model_dependent_regions = {'amygdala'}
        region._inference_history = {'amygdala': deque([False, False, False], maxlen=5)}
        region._last_health_write = 0

        with patch.object(region, '_check_region_states', new_callable=AsyncMock, return_value=[]), \
             patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch('regions.metacognition.asyncio.create_task'), \
             patch.object(region, 'notify_self', new_callable=AsyncMock):
            result = await region._process([])

        assert result is not None
        assert result['metadata']['healthy'] is False
        assert result['escalation_score'] == 0.5
