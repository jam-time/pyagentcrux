"""Tests for the continuous temporal cortex brain region."""
from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from django.utils import timezone as django_tz

from regions.temporal_cortex_continuous import (
    ACTIVITY_BASELINES,
    DAY_NAMES,
    DEFAULT_ACTIVITY_LEVEL,
    DEFAULT_CONTINUITY_SCORE,
    DEFAULT_TRANSITION_SCORE,
    OPERATOR_PATTERNS,
    PERIODS,
    TEMPORAL_DIMENSION_KEYS,
    TEMPORAL_WORDS,
    TemporalCortexContinuous,
    _get_period,
    extract_temporal_signals,
)


def _make_continuous_temporal(
    agent_config: dict[str, Any],
    mock_bus: Any,
    thresholds: dict[str, Any] | None = None,
) -> TemporalCortexContinuous:
    """Build a TemporalCortexContinuous instance with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['temporal_cortex'] = thresholds or {}
    region = TemporalCortexContinuous(model=None, gpu_device='cpu', bus=mock_bus, config=config, model_name='state-spaces/mamba-370m-hf', device='cuda:1')
    return region


class TestTemporalCortexContinuousInit:
    """Tests for initialization and default values."""

    def test_name_is_temporal_cortex(self, agent_config, mock_bus):
        """Region name should be 'temporal_cortex' for drop-in replacement."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        assert region.name == 'temporal_cortex'

    def test_is_continuous_flag(self, agent_config, mock_bus):
        """is_continuous should be True."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        assert region.is_continuous is True

    def test_requires_model_false(self, agent_config, mock_bus):
        """Continuous regions use Mamba, not Ollama -- requires_model should be False."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        assert region.requires_model is False

    def test_default_temporal_state(self, agent_config, mock_bus):
        """Initial temporal state should match defaults."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        assert region._activity_level == DEFAULT_ACTIVITY_LEVEL
        assert region._transition_score == DEFAULT_TRANSITION_SCORE
        assert region._continuity_score == DEFAULT_CONTINUITY_SCORE

    def test_default_thresholds(self, agent_config, mock_bus):
        """Thresholds should use defaults when not configured."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        assert region._ema_alpha == 0.3
        assert region._decay_rate == 0.1

    def test_custom_thresholds(self, agent_config, mock_bus):
        """Config thresholds should override defaults."""
        thresholds = {
            'ema_alpha': 0.5,
            'decay_rate': 0.25,
        }
        region = _make_continuous_temporal(agent_config, mock_bus, thresholds=thresholds)
        assert region._ema_alpha == 0.5
        assert region._decay_rate == 0.25

    def test_mamba_model_config(self, agent_config, mock_bus):
        """Should be configured for mamba-370m-hf on cuda:1."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        assert region.model_name == 'state-spaces/mamba-370m-hf'
        assert region.device == 'cuda:1'

    def test_modes_match_tick_based(self, agent_config, mock_bus):
        """Modes should match the tick-based temporal cortex."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        assert region.modes == ('full',)

    def test_session_start_set(self, agent_config, mock_bus):
        """Session start time should be set at init."""
        before = time.time()
        region = _make_continuous_temporal(agent_config, mock_bus)
        after = time.time()
        assert before <= region._session_start <= after

    def test_period_message_count_starts_at_zero(self, agent_config, mock_bus):
        """Period message count should start at zero."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        assert region._period_message_count == 0


class TestGetPeriod:
    """Tests for the _get_period helper."""

    @pytest.mark.parametrize('hour,expected', [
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
    def test_hour_to_period(self, hour: int, expected: str):
        """Each hour should map to the correct period."""
        assert _get_period(hour) == expected

    def test_boundary_hour_24_returns_night(self):
        """Hour 24 (edge case) should return 'night' as fallback."""
        assert _get_period(24) == 'night'


class TestExtractTemporalSignals:
    """Tests for the heuristic temporal signal extraction from Mamba output tokens."""

    def test_empty_tokens_returns_empty(self):
        """No tokens should produce no temporal signal."""
        result = extract_temporal_signals([])
        assert result == {}

    def test_high_activity_words(self):
        """Active words should produce high activity_level signal."""
        tokens = [
            {'token': 'active', 'probability': 0.5},
            {'token': 'coding', 'probability': 0.3},
            {'token': 'busy', 'probability': 0.2},
        ]
        result = extract_temporal_signals(tokens)
        assert 'activity_level' in result
        assert result['activity_level'] > 0.5

    def test_low_activity_words(self):
        """Quiet/idle words should produce low activity_level signal."""
        tokens = [
            {'token': 'idle', 'probability': 0.5},
            {'token': 'quiet', 'probability': 0.3},
            {'token': 'sleeping', 'probability': 0.2},
        ]
        result = extract_temporal_signals(tokens)
        assert 'activity_level' in result
        assert result['activity_level'] < 0.5

    def test_transition_words(self):
        """Transition words should produce transition signal."""
        tokens = [
            {'token': 'change', 'probability': 0.5},
            {'token': 'shift', 'probability': 0.3},
        ]
        result = extract_temporal_signals(tokens)
        assert 'transition' in result
        assert result['transition'] > 0.0

    def test_continuity_words(self):
        """Continuity words should produce continuity signal."""
        tokens = [
            {'token': 'still', 'probability': 0.5},
            {'token': 'ongoing', 'probability': 0.3},
        ]
        result = extract_temporal_signals(tokens)
        assert 'continuity' in result
        assert result['continuity'] > 0.0

    def test_unrecognized_tokens_produce_no_signal(self):
        """Tokens not in temporal word lists should produce no signal."""
        tokens = [
            {'token': 'the', 'probability': 0.3},
            {'token': 'and', 'probability': 0.2},
        ]
        result = extract_temporal_signals(tokens)
        assert result == {}

    def test_probability_weighting(self):
        """Higher-probability tokens should have more influence."""
        tokens_active = [
            {'token': 'active', 'probability': 0.9},
            {'token': 'idle', 'probability': 0.01},
        ]
        tokens_idle = [
            {'token': 'active', 'probability': 0.01},
            {'token': 'idle', 'probability': 0.9},
        ]
        result_active = extract_temporal_signals(tokens_active)
        result_idle = extract_temporal_signals(tokens_idle)
        assert result_active['activity_level'] > result_idle['activity_level']

    def test_zero_probability_tokens_ignored(self):
        """Tokens with zero probability should not affect signal."""
        tokens = [{'token': 'active', 'probability': 0.0}]
        result = extract_temporal_signals(tokens)
        assert result == {}

    def test_output_values_bounded(self):
        """All output values should be within [0, 1]."""
        tokens = [
            {'token': 'active', 'probability': 1.0},
            {'token': 'change', 'probability': 1.0},
            {'token': 'still', 'probability': 1.0},
        ]
        result = extract_temporal_signals(tokens)
        for dim, value in result.items():
            assert 0.0 <= value <= 1.0, f'{dim}={value} out of bounds'

    def test_punctuation_stripped_from_tokens(self):
        """Punctuation around temporal words should not prevent matching."""
        tokens = [
            {'token': 'active!', 'probability': 0.5},
            {'token': '"busy"', 'probability': 0.3},
        ]
        result = extract_temporal_signals(tokens)
        assert 'activity_level' in result


@pytest.mark.django_db
class TestTemporalCortexContinuousDecay:
    """Tests for temporal signal decay behavior."""

    def test_decay_moves_toward_baselines(self, agent_config, mock_bus):
        """After _apply_decay, dimensions should move toward baselines."""
        region = _make_continuous_temporal(agent_config, mock_bus, thresholds={'decay_rate': 0.5})
        region._activity_level = 1.0
        region._transition_score = 1.0
        region._continuity_score = 1.0

        region._apply_decay()

        for key in TEMPORAL_DIMENSION_KEYS:
            current = getattr(region, f'_{key}')
            baseline = ACTIVITY_BASELINES[key]
            expected = 1.0 + (baseline - 1.0) * 0.5
            assert abs(current - expected) < 0.001, f'{key}: expected {expected}, got {current}'

    def test_repeated_decay_converges(self, agent_config, mock_bus):
        """Many decay cycles should converge to baselines."""
        region = _make_continuous_temporal(agent_config, mock_bus, thresholds={'decay_rate': 0.1})
        region._activity_level = 1.0
        region._transition_score = 1.0

        for _ in range(50):
            region._apply_decay()

        assert abs(region._activity_level - ACTIVITY_BASELINES['activity_level']) < 0.05
        assert abs(region._transition_score - ACTIVITY_BASELINES['transition_score']) < 0.05


@pytest.mark.django_db
class TestTemporalCortexContinuousOnBusEvent:
    """Tests for the event-driven bus message processing."""

    async def test_skips_own_messages(self, agent_config, mock_bus):
        """Messages from temporal_cortex itself should be ignored."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        region._forward = AsyncMock()

        await region._on_bus_event({
            'region': 'temporal_cortex',
            'content': 'Monday 10:00 AM (morning)',
            'escalation_score': 0.0,
            'metadata': {},
        })

        region._forward.assert_not_called()

    async def test_skips_heartbeat_messages(self, agent_config, mock_bus):
        """Heartbeat messages should be ignored."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        region._forward = AsyncMock()

        await region._on_bus_event({
            'region': 'sensory',
            'content': 'heartbeat',
            'escalation_score': 0.0,
            'metadata': {'heartbeat': True},
        })

        region._forward.assert_not_called()

    async def test_forwards_text_through_mamba(self, agent_config, mock_bus):
        """Non-self bus messages should be forwarded through Mamba."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})

        with patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=1.5), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=30.0):
            await region._on_bus_event({
                'region': 'sensory',
                'content': 'stimulus detected',
                'escalation_score': 0.3,
                'metadata': {},
            })

        region._forward.assert_called_once()
        call_text = region._forward.call_args[0][0]
        assert 'sensory' in call_text
        assert 'stimulus detected' in call_text

    async def test_increments_period_message_count(self, agent_config, mock_bus):
        """Each processed bus event should increment the period message count."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        # Pre-set _last_period so _build_temporal_context doesn't detect a
        # period change and reset the counter back to 0.
        region._last_period = _get_period(django_tz.localtime().hour)
        assert region._period_message_count == 0

        with patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=None):
            await region._on_bus_event({
                'region': 'sensory',
                'content': 'test',
                'escalation_score': 0.0,
                'metadata': {},
            })

        assert region._period_message_count == 1

    async def test_blends_activity_signal_with_ema(self, agent_config, mock_bus):
        """Activity signal from Mamba output should be blended via EMA."""
        region = _make_continuous_temporal(agent_config, mock_bus, thresholds={'ema_alpha': 0.5})
        region._activity_level = 0.3

        region._forward = AsyncMock(return_value={
            'top_tokens': [
                {'token': 'active', 'probability': 0.8},
                {'token': 'busy', 'probability': 0.6},
            ],
            'logits': [],
            'hidden_norm': 0.0,
        })

        with patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=None):
            await region._on_bus_event({
                'region': 'sensory',
                'content': 'activity detected',
                'escalation_score': 0.0,
                'metadata': {},
            })

        assert region._activity_level > 0.3

    async def test_publishes_temporal_context_to_bus(self, agent_config, mock_bus):
        """After processing, should publish temporal context to bus."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})

        with patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=2.0), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=45.0):
            await region._on_bus_event({
                'region': 'sensory',
                'content': 'test stimulus',
                'escalation_score': 0.0,
                'metadata': {},
            })

        messages = await mock_bus.drain()
        tc_msgs = [m for m in messages if m['region'] == 'temporal_cortex']
        assert len(tc_msgs) >= 1
        meta = tc_msgs[-1]['metadata']
        assert 'period' in meta
        assert 'hour' in meta
        assert 'local_time' in meta
        assert 'activity_level' in meta

    async def test_bus_message_content_format(self, agent_config, mock_bus):
        """Published bus messages should have pipe-separated content like tick-based."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})

        with patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=2.0), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=45.0):
            await region._on_bus_event({
                'region': 'sensory',
                'content': 'test',
                'escalation_score': 0.0,
                'metadata': {},
            })

        messages = await mock_bus.drain()
        tc_msgs = [m for m in messages if m['region'] == 'temporal_cortex']
        assert len(tc_msgs) >= 1
        content = tc_msgs[-1]['content']
        # Should have pipe separators like tick-based
        assert ' | ' in content
        assert 'session:' in content

    async def test_includes_escalation_in_mamba_text(self, agent_config, mock_bus):
        """Non-zero escalation should be included in the Mamba input text."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})

        with patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=None):
            await region._on_bus_event({
                'region': 'amygdala',
                'content': 'alert state',
                'escalation_score': 0.7,
                'metadata': {},
            })

        call_text = region._forward.call_args[0][0]
        assert 'escalation' in call_text


@pytest.mark.django_db
class TestTemporalCortexContinuousMaintenanceTick:
    """Tests for the periodic maintenance tick."""

    async def test_applies_decay(self, agent_config, mock_bus):
        """Maintenance tick should apply decay."""
        region = _make_continuous_temporal(agent_config, mock_bus, thresholds={'decay_rate': 0.5})
        region._activity_level = 1.0
        region._transition_score = 1.0
        region._mamba_cache = None

        with patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch('regions.temporal_cortex_continuous.save_json_atomic'), \
             patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=None):
            await region._maintenance_tick()

        assert region._activity_level < 1.0
        assert region._transition_score < 1.0

    async def test_persists_state(self, agent_config, mock_bus):
        """Maintenance tick should persist state with source='decay'."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        region._mamba_cache = None

        with patch.object(region, 'save_state', new_callable=AsyncMock) as save_spy, \
             patch('regions.temporal_cortex_continuous.save_json_atomic'), \
             patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=None):
            await region._maintenance_tick()

        save_spy.assert_called_once()
        state = save_spy.call_args[0][0]
        assert state['source'] == 'decay'

    async def test_checkpoints_mamba_state(self, agent_config, mock_bus):
        """Maintenance tick should checkpoint Mamba hidden state via super()."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        region._mamba_cache = None

        with patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch('regions.temporal_cortex_continuous.save_json_atomic'), \
             patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_checkpoint', new_callable=AsyncMock) as checkpoint_spy:
            await region._maintenance_tick()

        checkpoint_spy.assert_called_once()


@pytest.mark.django_db
class TestTemporalCortexContinuousPersistState:
    """Tests for state persistence."""

    async def test_persist_state_calls_save_state_and_atomic(self, agent_config, mock_bus):
        """_persist_state should call save_state and save_json_atomic."""
        region = _make_continuous_temporal(agent_config, mock_bus)

        with patch.object(region, 'save_state', new_callable=AsyncMock) as save_spy, \
             patch('regions.temporal_cortex_continuous.save_json_atomic') as atomic_spy, \
             patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=None):
            await region._persist_state(source='test')

        save_spy.assert_called_once()
        atomic_spy.assert_called_once()

    async def test_persist_state_handles_oserror(self, agent_config, mock_bus):
        """_persist_state should log but not raise when save_json_atomic fails."""
        region = _make_continuous_temporal(agent_config, mock_bus)

        with patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch('regions.temporal_cortex_continuous.save_json_atomic', side_effect=OSError('disk full')), \
             patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=None):
            # Should not raise
            await region._persist_state(source='test')


@pytest.mark.django_db
class TestTemporalCortexContinuousBuildContext:
    """Tests for the temporal context building logic."""

    async def test_context_contains_all_required_fields(self, agent_config, mock_bus):
        """Context dict should contain all fields from the tick-based temporal cortex."""
        region = _make_continuous_temporal(agent_config, mock_bus)

        with patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=2.5), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=120.0):
            context = await region._build_temporal_context()

        # Core temporal fields from tick-based
        assert 'timestamp' in context
        assert 'local_time' in context
        assert 'hour' in context
        assert 'period' in context
        assert 'day_of_week' in context
        assert 'weekend' in context
        assert 'session_duration_minutes' in context
        assert 'hours_since_last_session' in context
        assert 'operator_pattern_note' in context
        assert 'console_seconds_ago' in context
        # Continuous-specific fields
        assert 'activity_level' in context
        assert 'transition_score' in context
        assert 'continuity_score' in context
        assert 'period_message_count' in context

    async def test_period_change_boosts_transition_score(self, agent_config, mock_bus):
        """A period change should boost the transition score."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        region._last_period = 'morning'
        region._transition_score = 0.0

        with patch('regions.temporal_cortex_continuous.django_tz') as mock_tz, \
             patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=None):
            mock_now = MagicMock()
            mock_now.hour = 14  # afternoon -- different from 'morning'
            mock_now.weekday.return_value = 2
            mock_now.strftime.return_value = '02:00 PM'
            mock_tz.localtime.return_value = mock_now
            await region._build_temporal_context()

        assert region._transition_score >= 0.3

    async def test_period_change_resets_message_count(self, agent_config, mock_bus):
        """A period change should reset the period message count."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        region._last_period = 'morning'
        region._period_message_count = 42

        with patch('regions.temporal_cortex_continuous.django_tz') as mock_tz, \
             patch('regions.temporal_cortex_continuous.get_hours_since_last_session', new_callable=AsyncMock, return_value=None), \
             patch('regions.temporal_cortex_continuous.get_console_recency_seconds', new_callable=AsyncMock, return_value=None):
            mock_now = MagicMock()
            mock_now.hour = 14
            mock_now.weekday.return_value = 2
            mock_now.strftime.return_value = '02:00 PM'
            mock_tz.localtime.return_value = mock_now
            await region._build_temporal_context()

        assert region._period_message_count == 0


class TestTemporalCortexContinuousFormatContent:
    """Tests for content string formatting."""

    def test_basic_format(self, agent_config, mock_bus):
        """Content string should contain day, time, period, and session."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        context = {
            'day_of_week': 'Monday',
            'local_time': '10:00 AM',
            'period': 'morning',
            'session_duration_minutes': 30.0,
            'hours_since_last_session': None,
            'console_seconds_ago': None,
        }
        content = region._format_content(context)
        assert 'Monday 10:00 AM (morning)' in content
        assert 'session: 30min' in content

    def test_includes_last_session_hours(self, agent_config, mock_bus):
        """Should include last session info when available (hours format)."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        context = {
            'day_of_week': 'Tuesday',
            'local_time': '03:00 PM',
            'period': 'afternoon',
            'session_duration_minutes': 10.0,
            'hours_since_last_session': 5.3,
            'console_seconds_ago': None,
        }
        content = region._format_content(context)
        assert 'last session: 5.3h ago' in content

    def test_includes_last_session_minutes(self, agent_config, mock_bus):
        """Should format sub-hour sessions in minutes."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        context = {
            'day_of_week': 'Tuesday',
            'local_time': '03:00 PM',
            'period': 'afternoon',
            'session_duration_minutes': 10.0,
            'hours_since_last_session': 0.5,
            'console_seconds_ago': None,
        }
        content = region._format_content(context)
        assert 'last session: 30min ago' in content

    def test_console_at_console(self, agent_config, mock_bus):
        """Console age < 60s should show 'at console'."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        context = {
            'day_of_week': 'Wednesday',
            'local_time': '08:00 PM',
            'period': 'evening',
            'session_duration_minutes': 5.0,
            'hours_since_last_session': None,
            'console_seconds_ago': 30.0,
        }
        content = region._format_content(context)
        assert 'TestOperator: at console' in content

    def test_console_away(self, agent_config, mock_bus):
        """Console age >= 300s should show 'away from console'."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        context = {
            'day_of_week': 'Thursday',
            'local_time': '11:00 PM',
            'period': 'night',
            'session_duration_minutes': 120.0,
            'hours_since_last_session': None,
            'console_seconds_ago': 600.0,
        }
        content = region._format_content(context)
        assert 'TestOperator: away from console' in content

    def test_console_recent(self, agent_config, mock_bus):
        """Console age 60-300s should show minutes ago."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        context = {
            'day_of_week': 'Friday',
            'local_time': '02:00 AM',
            'period': 'late_night',
            'session_duration_minutes': 60.0,
            'hours_since_last_session': None,
            'console_seconds_ago': 180.0,
        }
        content = region._format_content(context)
        assert 'TestOperator: console 3min ago' in content


class TestTemporalWordLists:
    """Tests to verify temporal word list completeness and consistency."""

    def test_all_dimensions_have_word_lists(self):
        """Every temporal dimension should have at least one word list."""
        for dim in ('activity_level', 'transition', 'continuity'):
            assert dim in TEMPORAL_WORDS, f'Missing temporal word list for {dim}'
            assert len(TEMPORAL_WORDS[dim]) >= 1

    def test_activity_level_has_both_polarities(self):
        """Activity level should have both high and low lists."""
        assert 'high' in TEMPORAL_WORDS['activity_level']
        assert 'low' in TEMPORAL_WORDS['activity_level']

    def test_word_lists_non_empty(self):
        """All word lists should contain at least one word."""
        for dim, polarities in TEMPORAL_WORDS.items():
            for polarity, words in polarities.items():
                assert len(words) > 0, f'Empty word list: {dim}.{polarity}'

    def test_temporal_word_map_populated(self):
        """The precomputed temporal word map should have entries."""
        from regions.temporal_cortex_continuous import _TEMPORAL_WORD_MAP
        assert len(_TEMPORAL_WORD_MAP) > 0


class TestTemporalCortexContinuousSessionDuration:
    """Tests for session duration tracking."""

    def test_session_duration_increases(self, agent_config, mock_bus):
        """Session duration should increase over time."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        region._session_start = time.time() - 600  # 10 minutes ago
        duration = region._get_session_duration_minutes()
        assert abs(duration - 10.0) < 0.5

    def test_session_duration_zero_at_start(self, agent_config, mock_bus):
        """Session duration should be near zero right after init."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        duration = region._get_session_duration_minutes()
        assert duration < 0.1


class TestTemporalCortexContinuousDimensionAccessors:
    """Tests for temporal dimension state accessors."""

    def test_current_temporal_dimensions_returns_all(self, agent_config, mock_bus):
        """_current_temporal_dimensions should return all three dimensions."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        dims = region._current_temporal_dimensions()
        assert 'activity_level' in dims
        assert 'transition_score' in dims
        assert 'continuity_score' in dims

    def test_current_temporal_dimensions_reflects_state(self, agent_config, mock_bus):
        """Returned dimensions should reflect current internal state."""
        region = _make_continuous_temporal(agent_config, mock_bus)
        region._activity_level = 0.77
        region._transition_score = 0.33
        region._continuity_score = 0.88
        dims = region._current_temporal_dimensions()
        assert dims['activity_level'] == 0.77
        assert dims['transition_score'] == 0.33
        assert dims['continuity_score'] == 0.88
