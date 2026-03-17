"""Tests for the CircadianOscillator brain region."""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from regions.circadian_oscillator import PHASES, CircadianOscillator, _get_phase


def _make_oscillator(
    agent_config: dict[str, Any],
    mock_bus: Any,
    mock_inference: AsyncMock,
) -> CircadianOscillator:
    """Build a CircadianOscillator with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['circadian_oscillator'] = {}
    return CircadianOscillator(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)


class TestGetPhase:
    """Tests for the _get_phase helper."""

    @pytest.mark.parametrize('hour,expected', [
        (0, 'night'),
        (1, 'deep_night'),
        (3, 'deep_night'),
        (4, 'deep_night'),
        (5, 'dawn'),
        (7, 'dawn'),
        (8, 'morning'),
        (11, 'morning'),
        (12, 'afternoon'),
        (16, 'afternoon'),
        (17, 'evening'),
        (20, 'evening'),
        (21, 'night'),
        (23, 'night'),
    ])
    def test_phase_for_hour(self, hour: int, expected: str) -> None:
        """_get_phase returns correct phase for each hour."""
        assert _get_phase(hour) == expected

    def test_all_hours_covered(self) -> None:
        """Every hour 0-23 should map to a valid phase."""
        valid_phases = set(PHASES.keys())
        for hour in range(24):
            assert _get_phase(hour) in valid_phases


class TestCircadianOscillator:
    """Tests for CircadianOscillator region."""

    def test_region_attributes(self, agent_config, mock_bus, mock_inference) -> None:
        """Region has correct class-level attributes."""
        region = _make_oscillator(agent_config, mock_bus, mock_inference)
        assert region.name == 'circadian_oscillator'
        assert region.default_tick_interval == 30.0
        assert region.requires_model is False
        assert region.modes == ('full',)

    @pytest.mark.asyncio
    async def test_on_start_sets_previous_phase(self, agent_config, mock_bus, mock_inference) -> None:
        """on_start should initialize _previous_phase from current time."""
        region = _make_oscillator(agent_config, mock_bus, mock_inference)
        assert region._previous_phase is None
        await region.on_start()
        assert region._previous_phase is not None
        assert region._previous_phase in PHASES

    @pytest.mark.asyncio
    async def test_process_returns_bus_message(self, agent_config, mock_bus, mock_inference) -> None:
        """_process should return a well-formed bus message with all metadata keys."""
        region = _make_oscillator(agent_config, mock_bus, mock_inference)
        await region.on_start()

        with patch.object(region, 'save_state', new_callable=AsyncMock):
            result = await region._process([])

        assert result is not None
        assert result['region'] == 'circadian_oscillator'
        meta = result['metadata']
        assert set(meta.keys()) == {
            'phase', 'hour', 'arousal_modifier', 'creativity_modifier',
            'analytical_modifier', 'dream_eligible', 'phase_changed',
        }
        assert meta['phase'] in PHASES
        assert 0 <= meta['hour'] <= 23
        assert 0.0 <= meta['arousal_modifier'] <= 1.0
        assert 0.0 <= meta['creativity_modifier'] <= 1.0
        assert 0.0 <= meta['analytical_modifier'] <= 1.0
        assert isinstance(meta['dream_eligible'], bool)
        assert isinstance(meta['phase_changed'], bool)

    @pytest.mark.asyncio
    async def test_content_string_format(self, agent_config, mock_bus, mock_inference) -> None:
        """Content string should contain phase and modifier info."""
        region = _make_oscillator(agent_config, mock_bus, mock_inference)
        await region.on_start()

        with patch.object(region, 'save_state', new_callable=AsyncMock):
            result = await region._process([])

        assert result is not None
        assert result['content'].startswith('Circadian: ')
        assert 'arousal=' in result['content']
        assert 'creativity=' in result['content']
        assert 'dream_eligible=' in result['content']

    @pytest.mark.asyncio
    async def test_phase_change_detection(self, agent_config, mock_bus, mock_inference) -> None:
        """When phase changes, phase_changed=True and escalation is elevated."""
        region = _make_oscillator(agent_config, mock_bus, mock_inference)
        region._previous_phase = 'morning'  # force a mismatch

        with patch('regions.circadian_oscillator.datetime') as mock_dt, \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            mock_now = mock_dt.now.return_value
            mock_now.hour = 20  # evening, different from morning
            result = await region._process([])

        assert result is not None
        assert result['metadata']['phase_changed'] is True
        assert result['escalation_score'] == 0.3
        assert region._previous_phase == 'evening'

    @pytest.mark.asyncio
    async def test_no_phase_change_low_escalation(self, agent_config, mock_bus, mock_inference) -> None:
        """When phase stays the same, escalation should be minimal."""
        region = _make_oscillator(agent_config, mock_bus, mock_inference)
        region._previous_phase = 'evening'

        with patch('regions.circadian_oscillator.datetime') as mock_dt, \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            mock_now = mock_dt.now.return_value
            mock_now.hour = 19  # still evening
            result = await region._process([])

        assert result is not None
        assert result['metadata']['phase_changed'] is False
        assert result['escalation_score'] == 0.01

    @pytest.mark.asyncio
    async def test_dream_eligible_during_night(self, agent_config, mock_bus, mock_inference) -> None:
        """dream_eligible should be True during night and deep_night phases."""
        region = _make_oscillator(agent_config, mock_bus, mock_inference)
        region._previous_phase = 'night'

        with patch('regions.circadian_oscillator.datetime') as mock_dt, \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            mock_now = mock_dt.now.return_value
            mock_now.hour = 22
            result = await region._process([])

        assert result is not None
        assert result['metadata']['dream_eligible'] is True

    @pytest.mark.asyncio
    async def test_dream_not_eligible_during_day(self, agent_config, mock_bus, mock_inference) -> None:
        """dream_eligible should be False during daytime phases."""
        region = _make_oscillator(agent_config, mock_bus, mock_inference)
        region._previous_phase = 'morning'

        with patch('regions.circadian_oscillator.datetime') as mock_dt, \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            mock_now = mock_dt.now.return_value
            mock_now.hour = 10
            result = await region._process([])

        assert result is not None
        assert result['metadata']['dream_eligible'] is False

    @pytest.mark.asyncio
    async def test_save_state_called(self, agent_config, mock_bus, mock_inference) -> None:
        """_process should persist phase and hour via save_state."""
        region = _make_oscillator(agent_config, mock_bus, mock_inference)
        await region.on_start()

        with patch.object(region, 'save_state', new_callable=AsyncMock) as mock_save:
            await region._process([])

        mock_save.assert_awaited_once()
        saved = mock_save.call_args[0][0]
        assert 'phase' in saved
        assert 'hour' in saved
