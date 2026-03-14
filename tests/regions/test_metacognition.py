"""Tests for the Metacognition brain region."""
from __future__ import annotations

import time
from collections import deque
from typing import Any
from unittest.mock import AsyncMock, patch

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
