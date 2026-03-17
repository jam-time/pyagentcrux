"""Tests for the TemporalCortex brain region."""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from regions.temporal_cortex import OPERATOR_PATTERNS, PERIODS, TemporalCortex, _get_period


def _make_temporal_cortex(
    agent_config: dict[str, Any],
    mock_bus: Any,
    mock_inference: AsyncMock,
    thresholds: dict[str, Any] | None = None,
) -> TemporalCortex:
    """Build a TemporalCortex with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['temporal_cortex'] = thresholds or {}
    return TemporalCortex(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)


def _mock_localtime(hour: int, weekday: int = 0):
    """Create a mock datetime for a specific hour and weekday."""
    mock_dt = datetime(2026, 3, 16 + weekday, hour, 30, 0)  # Monday=16th March 2026
    return mock_dt


@pytest.mark.django_db
class TestTemporalCortex:

    async def test_time_aware_output(self, agent_config, mock_bus, mock_inference):
        """_process should produce time-aware content with period, session info."""
        region = _make_temporal_cortex(agent_config, mock_bus, mock_inference)

        with patch('regions.temporal_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=1.5), \
             patch('regions.temporal_cortex.get_console_recency_seconds', new_callable=AsyncMock, return_value=30.0), \
             patch.object(region, 'save_state', new_callable=AsyncMock):

            result = await region._process([])

        assert result is not None
        assert result['region'] == 'temporal_cortex'
        meta = result['metadata']
        assert 'period' in meta
        assert meta['period'] in PERIODS
        assert 'hour' in meta
        assert 'day_of_week' in meta
        assert 'session_duration_minutes' in meta
        # Content should be pipe-delimited
        assert '|' in result['content']

    def test_get_period_helper(self):
        """_get_period should return correct period for each hour range."""
        assert _get_period(2) == 'late_night'
        assert _get_period(5) == 'early_morning'
        assert _get_period(10) == 'morning'
        assert _get_period(14) == 'afternoon'
        assert _get_period(19) == 'evening'
        assert _get_period(22) == 'night'

    def test_threshold_config_loading(self, agent_config, mock_bus, mock_inference):
        """TemporalCortex should load with provided config (no custom thresholds, but base region init works)."""
        region = _make_temporal_cortex(agent_config, mock_bus, mock_inference)
        assert region.name == 'temporal_cortex'
        assert region.default_tick_interval == 60.0

    # ── Period shift detection ───────────────────────────────────────

    async def test_period_shift_detected(self, agent_config, mock_bus, mock_inference):
        """When period changes, period_changed should be True and last_period updated."""
        region = _make_temporal_cortex(agent_config, mock_bus, mock_inference)
        region._last_period = 'morning'

        mock_dt = _mock_localtime(hour=14)  # afternoon

        with patch('regions.temporal_cortex.django_tz') as mock_tz, \
             patch('regions.temporal_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex.get_console_recency_seconds', new_callable=AsyncMock, return_value=None), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            mock_tz.localtime.return_value = mock_dt
            result = await region._process([])

        assert region._last_period == 'afternoon'
        assert result is not None
        assert result['metadata']['period'] == 'afternoon'

    async def test_no_period_shift_when_same(self, agent_config, mock_bus, mock_inference):
        """When period stays the same, no shift logging should occur."""
        region = _make_temporal_cortex(agent_config, mock_bus, mock_inference)
        region._last_period = 'afternoon'

        mock_dt = _mock_localtime(hour=14)

        with patch('regions.temporal_cortex.django_tz') as mock_tz, \
             patch('regions.temporal_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex.get_console_recency_seconds', new_callable=AsyncMock, return_value=None), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            mock_tz.localtime.return_value = mock_dt
            result = await region._process([])

        assert region._last_period == 'afternoon'

    # ── All time periods covered ─────────────────────────────────────

    @pytest.mark.parametrize('hour,expected_period', [
        (0, 'late_night'),
        (3, 'late_night'),
        (4, 'early_morning'),
        (6, 'early_morning'),
        (7, 'morning'),
        (11, 'morning'),
        (12, 'afternoon'),
        (16, 'afternoon'),
        (17, 'evening'),
        (20, 'evening'),
        (21, 'night'),
        (23, 'night'),
    ])
    def test_get_period_all_hours(self, hour, expected_period):
        """Every hour boundary should map to the correct period."""
        assert _get_period(hour) == expected_period

    # ── Operator pattern description ─────────────────────────────────

    @pytest.mark.parametrize('period', list(OPERATOR_PATTERNS.keys()))
    async def test_operator_pattern_includes_name(self, agent_config, mock_bus, mock_inference, period):
        """Each operator pattern should format with the operator name."""
        region = _make_temporal_cortex(agent_config, mock_bus, mock_inference)
        operator_name = agent_config['operator_name']

        raw = OPERATOR_PATTERNS[period]
        formatted = raw.format(name=operator_name)
        assert operator_name in formatted

    async def test_operator_pattern_in_metadata(self, agent_config, mock_bus, mock_inference):
        """operator_pattern_note in metadata should contain the operator name."""
        region = _make_temporal_cortex(agent_config, mock_bus, mock_inference)

        mock_dt = _mock_localtime(hour=22)

        with patch('regions.temporal_cortex.django_tz') as mock_tz, \
             patch('regions.temporal_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex.get_console_recency_seconds', new_callable=AsyncMock, return_value=None), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            mock_tz.localtime.return_value = mock_dt
            result = await region._process([])

        meta = result['metadata']
        assert 'operator_pattern_note' in meta
        assert agent_config['operator_name'] in meta['operator_pattern_note']

    # ── Last session display formatting ──────────────────────────────

    async def test_last_session_under_one_hour(self, agent_config, mock_bus, mock_inference):
        """Last session < 1h should show minutes."""
        region = _make_temporal_cortex(agent_config, mock_bus, mock_inference)

        with patch('regions.temporal_cortex.django_tz') as mock_tz, \
             patch('regions.temporal_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=0.5), \
             patch('regions.temporal_cortex.get_console_recency_seconds', new_callable=AsyncMock, return_value=None), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            mock_tz.localtime.return_value = _mock_localtime(hour=10)
            result = await region._process([])

        assert 'min ago' in result['content']

    async def test_last_session_over_one_hour(self, agent_config, mock_bus, mock_inference):
        """Last session >= 1h should show hours."""
        region = _make_temporal_cortex(agent_config, mock_bus, mock_inference)

        with patch('regions.temporal_cortex.django_tz') as mock_tz, \
             patch('regions.temporal_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=3.5), \
             patch('regions.temporal_cortex.get_console_recency_seconds', new_callable=AsyncMock, return_value=None), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            mock_tz.localtime.return_value = _mock_localtime(hour=10)
            result = await region._process([])

        assert '3.5h ago' in result['content']

    # ── Console recency display ──────────────────────────────────────

    async def test_console_at_console(self, agent_config, mock_bus, mock_inference):
        """Console age < 60s should show 'at console'."""
        region = _make_temporal_cortex(agent_config, mock_bus, mock_inference)

        with patch('regions.temporal_cortex.django_tz') as mock_tz, \
             patch('regions.temporal_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex.get_console_recency_seconds', new_callable=AsyncMock, return_value=30.0), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            mock_tz.localtime.return_value = _mock_localtime(hour=10)
            result = await region._process([])

        assert 'at console' in result['content']

    async def test_console_recent(self, agent_config, mock_bus, mock_inference):
        """Console age 60-300s should show 'console Xmin ago'."""
        region = _make_temporal_cortex(agent_config, mock_bus, mock_inference)

        with patch('regions.temporal_cortex.django_tz') as mock_tz, \
             patch('regions.temporal_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex.get_console_recency_seconds', new_callable=AsyncMock, return_value=180.0), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            mock_tz.localtime.return_value = _mock_localtime(hour=10)
            result = await region._process([])

        assert 'console' in result['content']
        assert 'min ago' in result['content']

    async def test_console_away(self, agent_config, mock_bus, mock_inference):
        """Console age > 300s should show 'away from console'."""
        region = _make_temporal_cortex(agent_config, mock_bus, mock_inference)

        with patch('regions.temporal_cortex.django_tz') as mock_tz, \
             patch('regions.temporal_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex.get_console_recency_seconds', new_callable=AsyncMock, return_value=600.0), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            mock_tz.localtime.return_value = _mock_localtime(hour=10)
            result = await region._process([])

        assert 'away from console' in result['content']

    async def test_console_none_omitted(self, agent_config, mock_bus, mock_inference):
        """Console age None should not add console info to content."""
        region = _make_temporal_cortex(agent_config, mock_bus, mock_inference)

        with patch('regions.temporal_cortex.django_tz') as mock_tz, \
             patch('regions.temporal_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex.get_console_recency_seconds', new_callable=AsyncMock, return_value=None), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            mock_tz.localtime.return_value = _mock_localtime(hour=10)
            result = await region._process([])

        assert 'console' not in result['content']
