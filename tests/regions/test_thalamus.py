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

    # ── Empty window returns None ────────────────────────────────────

    async def test_empty_window_returns_none(self, agent_config, mock_bus, mock_inference):
        """_process with no messages and empty window should return None."""
        region = _make_thalamus(agent_config, mock_bus, mock_inference)

        result = await region._process([])

        assert result is None

    # ── Weighted score computation ───────────────────────────────────

    def test_compute_weighted_score_empty(self, agent_config, mock_bus, mock_inference):
        """Empty window should return 0.0."""
        region = _make_thalamus(agent_config, mock_bus, mock_inference)
        assert region._compute_weighted_score() == 0.0

    def test_compute_weighted_score_single_message(self, agent_config, mock_bus, mock_inference):
        """Single message: weight=1/1=1, score=msg score."""
        region = _make_thalamus(agent_config, mock_bus, mock_inference)
        region._window.append(_msg(escalation=0.6))
        assert region._compute_weighted_score() == pytest.approx(0.6)

    def test_compute_weighted_score_recency_weighting(self, agent_config, mock_bus, mock_inference):
        """Later messages should have more weight than earlier ones."""
        region = _make_thalamus(agent_config, mock_bus, mock_inference)
        # First message: low score, lower weight
        region._window.append(_msg(escalation=0.0))
        # Second message: high score, higher weight
        region._window.append(_msg(escalation=1.0))

        score = region._compute_weighted_score()
        # weights: 1/2=0.5, 2/2=1.0; weighted_sum = 0*0.5 + 1.0*1.0 = 1.0; total_weight = 1.5
        # score = 1.0/1.5 = 0.6667
        assert score == pytest.approx(2 / 3, abs=0.01)
