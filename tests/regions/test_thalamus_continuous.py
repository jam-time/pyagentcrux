"""Tests for the continuous thalamus brain region."""
from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from regions.thalamus_continuous import (
    PRIORITY_WORDS,
    ThalamusContinuous,
    _PRIORITY_WORD_MAP,
    extract_priority_from_logits,
)


def _make_continuous_thalamus(
    agent_config: dict[str, Any],
    mock_bus: Any,
    thresholds: dict[str, Any] | None = None,
) -> ThalamusContinuous:
    """Build a ThalamusContinuous instance with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['thalamus'] = thresholds or {}
    return ThalamusContinuous(model=None, gpu_device='cpu', bus=mock_bus, config=config, model_name='state-spaces/mamba-130m-hf', device='cuda:1')


def _msg(
    region: str = 'sensory',
    escalation: float = 0.5,
    content: str = 'test signal',
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a bus message for testing."""
    return {
        'region': region,
        'content': content,
        'timestamp': time.time(),
        'escalation_score': escalation,
        'metadata': metadata or {},
    }


class TestThalamusContinuousInit:
    """Tests for initialization and default values."""

    def test_name_is_thalamus(self, agent_config, mock_bus):
        """Region name should be 'thalamus' for drop-in replacement."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        assert region.name == 'thalamus'

    def test_is_continuous_flag(self, agent_config, mock_bus):
        """is_continuous should be True."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        assert region.is_continuous is True

    def test_requires_model_false(self, agent_config, mock_bus):
        """Continuous regions use Mamba, not Ollama -- requires_model should be False."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        assert region.requires_model is False

    def test_modes_match_tick_based(self, agent_config, mock_bus):
        """Modes should match the tick-based thalamus (full only)."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        assert region.modes == ('full',)

    def test_mamba_model_config(self, agent_config, mock_bus):
        """Should be configured for mamba-130m-hf on cuda:1."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        assert region.model_name == 'state-spaces/mamba-130m-hf'
        assert region.device == 'cuda:1'

    def test_default_thresholds(self, agent_config, mock_bus):
        """Thresholds should use tick-based thalamus defaults when not configured."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        assert region._window_size == 10
        assert region._cooldown == 300.0
        assert region._escalation_threshold == 0.75
        assert region._ema_alpha == 0.3

    def test_custom_thresholds(self, agent_config, mock_bus):
        """Config thresholds should override defaults."""
        thresholds = {
            'window_size': 20,
            'cooldown': 120.0,
            'escalation_threshold': 0.6,
            'ema_alpha': 0.5,
        }
        region = _make_continuous_thalamus(agent_config, mock_bus, thresholds=thresholds)
        assert region._window_size == 20
        assert region._cooldown == 120.0
        assert region._escalation_threshold == 0.6
        assert region._ema_alpha == 0.5

    def test_window_maxlen(self, agent_config, mock_bus):
        """Window deque maxlen should match configured window_size."""
        region = _make_continuous_thalamus(agent_config, mock_bus, thresholds={'window_size': 5})
        assert region._window.maxlen == 5

    def test_initial_mamba_priority(self, agent_config, mock_bus):
        """Initial Mamba priority should be 0.5 (neutral)."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        assert region._mamba_priority == 0.5

    def test_initial_nudge_time(self, agent_config, mock_bus):
        """Initial nudge time should be 0 (no previous escalation)."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        assert region._last_nudge_time == 0.0


class TestExtractPriorityFromLogits:
    """Tests for the heuristic priority extraction from Mamba output tokens."""

    def test_empty_tokens_returns_none(self):
        """No tokens should produce no priority signal."""
        result = extract_priority_from_logits([])
        assert result is None

    def test_high_priority_words(self):
        """High-priority words should produce signal above 0.5."""
        tokens = [
            {'token': 'urgent', 'probability': 0.5},
            {'token': 'critical', 'probability': 0.3},
            {'token': 'alert', 'probability': 0.2},
        ]
        result = extract_priority_from_logits(tokens)
        assert result is not None
        assert result > 0.5

    def test_low_priority_words(self):
        """Low-priority words should produce signal below 0.5."""
        tokens = [
            {'token': 'normal', 'probability': 0.5},
            {'token': 'routine', 'probability': 0.3},
            {'token': 'stable', 'probability': 0.2},
        ]
        result = extract_priority_from_logits(tokens)
        assert result is not None
        assert result < 0.5

    def test_unrecognized_tokens_return_none(self):
        """Tokens not in priority word lists should produce no signal."""
        tokens = [
            {'token': 'the', 'probability': 0.3},
            {'token': 'and', 'probability': 0.2},
        ]
        result = extract_priority_from_logits(tokens)
        assert result is None

    def test_probability_weighting(self):
        """Higher-probability tokens should have more influence."""
        tokens_high_dominant = [
            {'token': 'urgent', 'probability': 0.9},
            {'token': 'calm', 'probability': 0.01},
        ]
        tokens_low_dominant = [
            {'token': 'urgent', 'probability': 0.01},
            {'token': 'calm', 'probability': 0.9},
        ]
        result_high = extract_priority_from_logits(tokens_high_dominant)
        result_low = extract_priority_from_logits(tokens_low_dominant)

        assert result_high is not None
        assert result_low is not None
        assert result_high > result_low

    def test_zero_probability_tokens_ignored(self):
        """Tokens with zero probability should not affect signal."""
        tokens = [{'token': 'urgent', 'probability': 0.0}]
        result = extract_priority_from_logits(tokens)
        assert result is None

    def test_output_bounded_zero_one(self):
        """Output should be within [0, 1]."""
        tokens = [
            {'token': 'urgent', 'probability': 1.0},
            {'token': 'critical', 'probability': 1.0},
            {'token': 'alert', 'probability': 1.0},
        ]
        result = extract_priority_from_logits(tokens)
        assert result is not None
        assert 0.0 <= result <= 1.0

    def test_punctuation_stripped(self):
        """Punctuation around priority words should not prevent matching."""
        tokens = [
            {'token': 'urgent!', 'probability': 0.5},
            {'token': '"critical"', 'probability': 0.3},
        ]
        result = extract_priority_from_logits(tokens)
        assert result is not None
        assert result > 0.5

    def test_all_high_produces_one(self):
        """All high-priority words should produce maximum signal (1.0)."""
        tokens = [{'token': word, 'probability': 0.5} for word in PRIORITY_WORDS['high'][:3]]
        result = extract_priority_from_logits(tokens)
        assert result is not None
        assert result == 1.0

    def test_all_low_produces_zero(self):
        """All low-priority words should produce minimum signal (0.0)."""
        tokens = [{'token': word, 'probability': 0.5} for word in PRIORITY_WORDS['low'][:3]]
        result = extract_priority_from_logits(tokens)
        assert result is not None
        assert result == 0.0


class TestPriorityWordLists:
    """Tests to verify priority word list completeness and consistency."""

    def test_both_polarities_exist(self):
        """Should have both 'high' and 'low' word lists."""
        assert 'high' in PRIORITY_WORDS
        assert 'low' in PRIORITY_WORDS

    def test_word_lists_non_empty(self):
        """Both word lists should contain words."""
        assert len(PRIORITY_WORDS['high']) > 0
        assert len(PRIORITY_WORDS['low']) > 0

    def test_word_map_populated(self):
        """The precomputed word map should have entries."""
        assert len(_PRIORITY_WORD_MAP) > 0

    def test_word_map_signs_correct(self):
        """High words should map to +1.0, low words to -1.0."""
        for word in PRIORITY_WORDS['high']:
            assert _PRIORITY_WORD_MAP[word] == 1.0, f'{word} should map to 1.0'
        for word in PRIORITY_WORDS['low']:
            assert _PRIORITY_WORD_MAP[word] == -1.0, f'{word} should map to -1.0'


class TestThalamusContinuousWeightedScore:
    """Tests for the recency-weighted scoring (must match tick-based thalamus)."""

    def test_empty_window_returns_zero(self, agent_config, mock_bus):
        """Empty window should produce zero score."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        assert region._compute_weighted_score() == 0.0

    def test_single_message(self, agent_config, mock_bus):
        """Single message should return its escalation score."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._window.append(_msg(escalation=0.7))
        score = region._compute_weighted_score()
        assert abs(score - 0.7) < 0.001

    def test_recent_messages_weighted_higher(self, agent_config, mock_bus):
        """More recent messages should have higher weight."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        # Old message: low escalation, new message: high escalation
        region._window.append(_msg(escalation=0.1))
        region._window.append(_msg(escalation=0.9))
        score_recent_high = region._compute_weighted_score()

        region._window.clear()
        # Old message: high escalation, new message: low escalation
        region._window.append(_msg(escalation=0.9))
        region._window.append(_msg(escalation=0.1))
        score_recent_low = region._compute_weighted_score()

        assert score_recent_high > score_recent_low

    def test_window_caps_at_max_size(self, agent_config, mock_bus):
        """Window should not exceed configured size."""
        region = _make_continuous_thalamus(agent_config, mock_bus, thresholds={'window_size': 3})
        for i in range(5):
            region._window.append(_msg(escalation=0.1 * i))
        assert len(region._window) == 3


class TestThalamusContinuousCombinedScore:
    """Tests for the combined window + Mamba score."""

    def test_blends_window_and_mamba(self, agent_config, mock_bus):
        """Combined score should blend 60% window + 40% Mamba."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._mamba_priority = 1.0
        # Window score is 0.0 (empty)
        combined = region._compute_combined_score(0.0)
        assert abs(combined - 0.4) < 0.001  # 0.6 * 0.0 + 0.4 * 1.0

    def test_all_zero(self, agent_config, mock_bus):
        """Both zero should produce zero."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._mamba_priority = 0.0
        assert region._compute_combined_score(0.0) == 0.0

    def test_all_one(self, agent_config, mock_bus):
        """Both 1.0 should produce 1.0."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._mamba_priority = 1.0
        assert abs(region._compute_combined_score(1.0) - 1.0) < 0.001

    def test_window_has_higher_weight(self, agent_config, mock_bus):
        """Window score should have 60% weight (more than Mamba's 40%)."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._mamba_priority = 0.0
        combined = region._compute_combined_score(1.0)
        assert abs(combined - 0.6) < 0.001


@pytest.mark.django_db
class TestThalamusContinuousOnBusEvent:
    """Tests for the event-driven bus message processing."""

    async def test_skips_own_messages(self, agent_config, mock_bus):
        """Messages from the thalamus itself should be ignored."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._forward = AsyncMock()

        await region._on_bus_event(_msg(region='thalamus'))

        region._forward.assert_not_called()

    async def test_skips_heartbeat_messages(self, agent_config, mock_bus):
        """Heartbeat messages should be ignored."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._forward = AsyncMock()

        await region._on_bus_event(_msg(metadata={'heartbeat': True}))

        region._forward.assert_not_called()

    async def test_adds_message_to_window(self, agent_config, mock_bus):
        """Non-self bus messages should be added to the escalation window."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'hidden_norm': 0.0})

        msg = _msg(region='sensory', escalation=0.5)
        await region._on_bus_event(msg)

        assert len(region._window) == 1
        assert region._window[0] is msg

    async def test_forwards_text_through_mamba(self, agent_config, mock_bus):
        """Non-self bus messages should be forwarded through Mamba."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'hidden_norm': 0.0})

        await region._on_bus_event(_msg(region='sensory', content='stimulus detected', escalation=0.3))

        region._forward.assert_called_once()
        call_text = region._forward.call_args[0][0]
        assert 'sensory' in call_text
        assert 'stimulus detected' in call_text

    async def test_includes_escalation_in_mamba_text(self, agent_config, mock_bus):
        """Escalation score > 0 should be included in the Mamba input text."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'hidden_norm': 0.0})

        await region._on_bus_event(_msg(escalation=0.7))

        call_text = region._forward.call_args[0][0]
        assert 'escalation' in call_text
        assert '0.70' in call_text

    async def test_blends_priority_signal_with_ema(self, agent_config, mock_bus):
        """Priority signal from Mamba should be blended via EMA."""
        region = _make_continuous_thalamus(agent_config, mock_bus, thresholds={'ema_alpha': 0.5})
        region._mamba_priority = 0.5
        region._forward = AsyncMock(return_value={
            'top_tokens': [
                {'token': 'urgent', 'probability': 0.8},
                {'token': 'critical', 'probability': 0.6},
            ],
            'hidden_norm': 0.0,
        })

        await region._on_bus_event(_msg())

        # Priority should have moved upward from 0.5
        assert region._mamba_priority > 0.5

    async def test_no_priority_signal_leaves_mamba_priority_unchanged(self, agent_config, mock_bus):
        """If Mamba produces no priority tokens, mamba_priority stays the same."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._mamba_priority = 0.5
        region._forward = AsyncMock(return_value={
            'top_tokens': [
                {'token': 'the', 'probability': 0.5},
            ],
            'hidden_norm': 0.0,
        })

        await region._on_bus_event(_msg())

        assert region._mamba_priority == 0.5

    async def test_triggers_escalation_above_threshold(self, agent_config, mock_bus):
        """Combined score above threshold should trigger escalation."""
        region = _make_continuous_thalamus(
            agent_config, mock_bus,
            thresholds={'escalation_threshold': 0.3},
        )
        region._forward = AsyncMock(return_value={
            'top_tokens': [{'token': 'urgent', 'probability': 0.9}],
            'hidden_norm': 0.0,
        })

        with patch.object(region, 'publish_escalation', new_callable=AsyncMock) as esc_spy:
            await region._on_bus_event(_msg(escalation=0.9))

        esc_spy.assert_called_once()

    async def test_cooldown_suppresses_escalation(self, agent_config, mock_bus):
        """Escalation should be suppressed during cooldown period."""
        region = _make_continuous_thalamus(
            agent_config, mock_bus,
            thresholds={'escalation_threshold': 0.3, 'cooldown': 600.0},
        )
        region._forward = AsyncMock(return_value={
            'top_tokens': [{'token': 'urgent', 'probability': 0.9}],
            'hidden_norm': 0.0,
        })

        with patch.object(region, 'publish_escalation', new_callable=AsyncMock) as esc_spy:
            # First event: triggers escalation
            await region._on_bus_event(_msg(escalation=0.9))
            assert esc_spy.call_count == 1

            # Second event: should be suppressed by cooldown
            await region._on_bus_event(_msg(escalation=0.9))
            assert esc_spy.call_count == 1  # Still 1 -- not called again

    async def test_publishes_to_bus(self, agent_config, mock_bus):
        """After processing, should publish updated state to bus."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'hidden_norm': 0.0})

        await region._on_bus_event(_msg())

        messages = await mock_bus.drain()
        thalamus_msgs = [m for m in messages if m['region'] == 'thalamus']
        assert len(thalamus_msgs) >= 1

    async def test_bus_message_format(self, agent_config, mock_bus):
        """Published bus messages should have expected metadata keys."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'hidden_norm': 0.5})

        await region._on_bus_event(_msg())

        messages = await mock_bus.drain()
        thalamus_msgs = [m for m in messages if m['region'] == 'thalamus']
        assert len(thalamus_msgs) >= 1
        msg = thalamus_msgs[-1]

        assert msg['region'] == 'thalamus'
        assert isinstance(msg['content'], str)
        assert isinstance(msg['escalation_score'], float)
        meta = msg['metadata']
        assert 'window_size' in meta
        assert 'in_cooldown' in meta
        assert 'window_score' in meta
        assert 'mamba_priority' in meta
        assert 'hidden_norm' in meta

    async def test_mamba_priority_clamped(self, agent_config, mock_bus):
        """Mamba priority should stay within [0, 1] after blending."""
        region = _make_continuous_thalamus(agent_config, mock_bus, thresholds={'ema_alpha': 1.0})
        region._mamba_priority = 0.0
        region._forward = AsyncMock(return_value={
            'top_tokens': [{'token': 'urgent', 'probability': 1.0}],
            'hidden_norm': 0.0,
        })

        await region._on_bus_event(_msg())

        assert 0.0 <= region._mamba_priority <= 1.0


@pytest.mark.django_db
class TestThalamusContinuousMaintenanceTick:
    """Tests for the periodic maintenance tick."""

    async def test_persists_state(self, agent_config, mock_bus):
        """Maintenance tick should persist thalamus state."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._mamba_cache = None

        with patch.object(region, 'save_state', new_callable=AsyncMock) as save_spy, \
             patch('regions.thalamus_continuous.save_json_atomic'):
            await region._maintenance_tick()

        save_spy.assert_called_once()
        state = save_spy.call_args[0][0]
        assert 'last_nudge_time' in state
        assert 'mamba_priority' in state
        assert 'window_messages' in state

    async def test_checkpoints_mamba_state(self, agent_config, mock_bus):
        """Maintenance tick should checkpoint Mamba hidden state via super()."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._mamba_cache = None

        with patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch('regions.thalamus_continuous.save_json_atomic'), \
             patch.object(region, '_checkpoint', new_callable=AsyncMock) as checkpoint_spy:
            await region._maintenance_tick()

        checkpoint_spy.assert_called_once()

    async def test_handles_save_json_oserror(self, agent_config, mock_bus):
        """Should log but not raise when save_json_atomic fails."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._mamba_cache = None

        with patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch('regions.thalamus_continuous.save_json_atomic', side_effect=OSError('disk full')), \
             patch.object(region, '_checkpoint', new_callable=AsyncMock):
            # Should not raise
            await region._maintenance_tick()


@pytest.mark.django_db
class TestThalamusContinuousPersistState:
    """Tests for state persistence."""

    async def test_persist_state_includes_window_messages(self, agent_config, mock_bus):
        """Persisted state should include truncated window messages."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._window.append(_msg(region='sensory', content='a' * 300))

        with patch.object(region, 'save_state', new_callable=AsyncMock) as save_spy, \
             patch('regions.thalamus_continuous.save_json_atomic'):
            await region._persist_state()

        state = save_spy.call_args[0][0]
        window_msgs = state['window_messages']
        assert len(window_msgs) == 1
        # Content should be truncated to 200 chars
        assert len(window_msgs[0]['content']) <= 200

    async def test_persist_state_saves_mamba_priority(self, agent_config, mock_bus):
        """Persisted state should include the Mamba priority signal."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._mamba_priority = 0.85

        with patch.object(region, 'save_state', new_callable=AsyncMock) as save_spy, \
             patch('regions.thalamus_continuous.save_json_atomic'):
            await region._persist_state()

        state = save_spy.call_args[0][0]
        assert state['mamba_priority'] == 0.85


@pytest.mark.django_db
class TestThalamusContinuousEscalation:
    """Tests for the escalation trigger logic."""

    async def test_trigger_escalation_creates_record(self, agent_config, mock_bus):
        """_trigger_escalation should call publish_escalation with context."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._window.append(_msg(region='sensory', content='test content'))

        with patch.object(region, 'publish_escalation', new_callable=AsyncMock) as esc_spy:
            await region._trigger_escalation(0.9)

        esc_spy.assert_called_once()
        kwargs = esc_spy.call_args[1]
        assert kwargs['score'] == 0.9
        assert 'sensory' in kwargs['context']
        assert len(kwargs['messages']) == 1

    async def test_trigger_escalation_truncates_content(self, agent_config, mock_bus):
        """Escalation messages should have content truncated to 200 chars."""
        region = _make_continuous_thalamus(agent_config, mock_bus)
        region._window.append(_msg(content='x' * 500))

        with patch.object(region, 'publish_escalation', new_callable=AsyncMock) as esc_spy:
            await region._trigger_escalation(0.9)

        messages = esc_spy.call_args[1]['messages']
        assert len(messages[0]['content']) <= 200
