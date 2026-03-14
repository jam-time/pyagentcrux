"""Tests for the Thalamus brain region."""
from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock

import pytest

from regions.thalamus import Thalamus


def _make_thalamus(
    agent_config: dict[str, Any],
    mock_bus: Any,
    mock_inference: AsyncMock,
    thresholds: dict[str, Any] | None = None,
) -> Thalamus:
    """Build a Thalamus with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['thalamus'] = thresholds or {}
    return Thalamus(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)


def _msg(region: str = 'sensory', escalation: float = 0.5) -> dict[str, Any]:
    return {
        'region': region,
        'content': 'test signal',
        'timestamp': time.time(),
        'escalation_score': escalation,
        'metadata': {},
    }


@pytest.mark.django_db
class TestThalamus:

    async def test_signal_routing(self, agent_config, mock_bus, mock_inference):
        """_process should route messages into window and compute weighted score."""
        region = _make_thalamus(agent_config, mock_bus, mock_inference)

        result = await region._process([_msg(escalation=0.3), _msg(escalation=0.7)])

        assert result is not None
        assert result['region'] == 'thalamus'
        assert result['escalation_score'] > 0
        assert result['metadata']['window_size'] == 2

    async def test_window_size(self, agent_config, mock_bus, mock_inference):
        """Window should cap at configured size."""
        region = _make_thalamus(agent_config, mock_bus, mock_inference, thresholds={'window_size': 3})

        messages = [_msg(escalation=0.1 * i) for i in range(5)]
        await region._process(messages)

        assert len(region._window) == 3

    async def test_cooldown(self, agent_config, mock_bus, mock_inference):
        """Escalation should be suppressed during cooldown."""
        region = _make_thalamus(agent_config, mock_bus, mock_inference, thresholds={'cooldown': 600.0})
        region._config['escalation_threshold'] = 0.3

        # First tick: high escalation triggers
        result1 = await region._process([_msg(escalation=0.9)])

        # Second tick: should be in cooldown
        result2 = await region._process([_msg(escalation=0.9)])

        assert 'suppressed' in result2['content'].lower() or result2['metadata']['in_cooldown'] is True

    def test_threshold_config_loading(self, agent_config, mock_bus, mock_inference):
        """Thresholds from config should override defaults."""
        thresholds = {'window_size': 20, 'cooldown': 120.0}
        region = _make_thalamus(agent_config, mock_bus, mock_inference, thresholds=thresholds)

        assert region._window_size == 20
        assert region._cooldown == 120.0
        assert region._window.maxlen == 20
