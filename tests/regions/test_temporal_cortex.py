"""Tests for the TemporalCortex brain region."""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from regions.temporal_cortex import PERIODS, TemporalCortex, _get_period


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
