"""Tests for the continuous amygdala brain region."""
from __future__ import annotations

import json
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from regions.amygdala_continuous import (
    BASELINES,
    DEFAULT_STATE,
    DIMENSION_KEYS,
    EMOTION_WORDS,
    AmygdalaContinuous,
    extract_emotions_from_logits,
)


def _make_continuous_amygdala(
    agent_config: dict[str, Any],
    mock_bus: Any,
    thresholds: dict[str, Any] | None = None,
) -> AmygdalaContinuous:
    """Build an AmygdalaContinuous instance with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['amygdala'] = thresholds or {}
    region = AmygdalaContinuous(model=None, gpu_device='cpu', bus=mock_bus, config=config, model_name='state-spaces/mamba-130m-hf', device='cuda:1')
    return region


class TestAmygdalaContinuousInit:
    """Tests for initialization and default values."""

    def test_name_is_amygdala(self, agent_config, mock_bus):
        """Region name should be 'amygdala' for drop-in replacement."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        assert region.name == 'amygdala'

    def test_is_continuous_flag(self, agent_config, mock_bus):
        """is_continuous should be True."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        assert region.is_continuous is True

    def test_requires_model_false(self, agent_config, mock_bus):
        """Continuous regions use Mamba, not Ollama -- requires_model should be False."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        assert region.requires_model is False

    def test_default_emotional_state(self, agent_config, mock_bus):
        """Initial emotional state should match DEFAULT_STATE from tick-based amygdala."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        assert region._valence == DEFAULT_STATE['valence']
        assert region._arousal == DEFAULT_STATE['arousal']
        assert region._curiosity == DEFAULT_STATE['curiosity']
        assert region._warmth == DEFAULT_STATE['warmth']
        assert region._desire == DEFAULT_STATE['desire']
        assert region._creativity == DEFAULT_STATE['creativity']
        assert region._description == DEFAULT_STATE['description']

    def test_default_thresholds(self, agent_config, mock_bus):
        """Thresholds should use tick-based amygdala defaults when not configured."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        assert region._valence_floor == 0.5
        assert region._arousal_floor == 0.3
        assert region._decay_rate == 0.15
        assert region._override_max_age == 300.0

    def test_custom_thresholds(self, agent_config, mock_bus):
        """Config thresholds should override defaults."""
        thresholds = {
            'valence_floor': 0.3,
            'arousal_floor': 0.1,
            'decay_rate': 0.25,
            'override_max_age': 120.0,
            'ema_alpha': 0.5,
        }
        region = _make_continuous_amygdala(agent_config, mock_bus, thresholds=thresholds)
        assert region._valence_floor == 0.3
        assert region._arousal_floor == 0.1
        assert region._decay_rate == 0.25
        assert region._override_max_age == 120.0
        assert region._ema_alpha == 0.5

    def test_mamba_model_config(self, agent_config, mock_bus):
        """Should be configured for mamba-130m-hf on cuda:1."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        assert region.model_name == 'state-spaces/mamba-130m-hf'
        assert region.device == 'cuda:1'

    def test_modes_match_tick_based(self, agent_config, mock_bus):
        """Modes should match the tick-based amygdala."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        assert region.modes == ('low_op', 'full')


class TestExtractEmotionsFromLogits:
    """Tests for the heuristic emotion extraction from Mamba output tokens."""

    def test_empty_tokens_returns_empty(self):
        """No tokens should produce no emotional signal."""
        result = extract_emotions_from_logits([])
        assert result == {}

    def test_positive_valence_words(self):
        """Positive emotion words should produce high valence signal."""
        tokens = [
            {'token': 'happy', 'probability': 0.5},
            {'token': 'love', 'probability': 0.3},
            {'token': 'good', 'probability': 0.2},
        ]
        result = extract_emotions_from_logits(tokens)
        assert 'valence' in result
        assert result['valence'] > 0.5  # Should be above midpoint (positive)

    def test_negative_valence_words(self):
        """Negative emotion words should produce low valence signal."""
        tokens = [
            {'token': 'sad', 'probability': 0.5},
            {'token': 'angry', 'probability': 0.3},
            {'token': 'frustrated', 'probability': 0.2},
        ]
        result = extract_emotions_from_logits(tokens)
        assert 'valence' in result
        assert result['valence'] < 0.5  # Should be below midpoint (negative)

    def test_high_arousal_words(self):
        """High-arousal words should produce high arousal signal."""
        tokens = [
            {'token': 'urgent', 'probability': 0.6},
            {'token': 'intense', 'probability': 0.4},
        ]
        result = extract_emotions_from_logits(tokens)
        assert 'arousal' in result
        assert result['arousal'] > 0.5

    def test_low_arousal_words(self):
        """Low-arousal words should produce low arousal signal."""
        tokens = [
            {'token': 'calm', 'probability': 0.6},
            {'token': 'peaceful', 'probability': 0.4},
        ]
        result = extract_emotions_from_logits(tokens)
        assert 'arousal' in result
        assert result['arousal'] < 0.5

    def test_curiosity_words(self):
        """Curiosity words should produce curiosity signal."""
        tokens = [
            {'token': 'interesting', 'probability': 0.5},
            {'token': 'wonder', 'probability': 0.3},
        ]
        result = extract_emotions_from_logits(tokens)
        assert 'curiosity' in result
        assert result['curiosity'] > 0.0

    def test_warmth_words(self):
        """Warmth words should produce warmth signal."""
        tokens = [
            {'token': 'tender', 'probability': 0.5},
            {'token': 'comfort', 'probability': 0.3},
        ]
        result = extract_emotions_from_logits(tokens)
        assert 'warmth' in result
        assert result['warmth'] > 0.0

    def test_desire_words(self):
        """Desire words should produce desire signal."""
        tokens = [
            {'token': 'crave', 'probability': 0.5},
            {'token': 'longing', 'probability': 0.3},
        ]
        result = extract_emotions_from_logits(tokens)
        assert 'desire' in result
        assert result['desire'] > 0.0

    def test_creativity_words(self):
        """Creativity words should produce creativity signal."""
        tokens = [
            {'token': 'create', 'probability': 0.5},
            {'token': 'imagine', 'probability': 0.3},
        ]
        result = extract_emotions_from_logits(tokens)
        assert 'creativity' in result
        assert result['creativity'] > 0.0

    def test_unrecognized_tokens_produce_no_signal(self):
        """Tokens not in emotion word lists should produce no signal."""
        tokens = [
            {'token': 'the', 'probability': 0.3},
            {'token': 'and', 'probability': 0.2},
            {'token': 'is', 'probability': 0.1},
        ]
        result = extract_emotions_from_logits(tokens)
        assert result == {}

    def test_probability_weighting(self):
        """Higher-probability tokens should have more influence on the signal."""
        # One strong positive, one weak negative
        tokens_pos_dominant = [
            {'token': 'happy', 'probability': 0.9},
            {'token': 'sad', 'probability': 0.01},
        ]
        tokens_neg_dominant = [
            {'token': 'happy', 'probability': 0.01},
            {'token': 'sad', 'probability': 0.9},
        ]
        result_pos = extract_emotions_from_logits(tokens_pos_dominant)
        result_neg = extract_emotions_from_logits(tokens_neg_dominant)

        assert result_pos['valence'] > result_neg['valence']

    def test_zero_probability_tokens_ignored(self):
        """Tokens with zero probability should not affect signal."""
        tokens = [
            {'token': 'happy', 'probability': 0.0},
        ]
        result = extract_emotions_from_logits(tokens)
        assert result == {}

    def test_output_values_bounded(self):
        """All output values should be within [0, 1]."""
        tokens = [
            {'token': 'happy', 'probability': 1.0},
            {'token': 'love', 'probability': 1.0},
            {'token': 'wonderful', 'probability': 1.0},
            {'token': 'calm', 'probability': 1.0},
            {'token': 'curious', 'probability': 1.0},
            {'token': 'create', 'probability': 1.0},
        ]
        result = extract_emotions_from_logits(tokens)
        for dim, value in result.items():
            assert 0.0 <= value <= 1.0, f'{dim}={value} out of bounds'

    def test_punctuation_stripped_from_tokens(self):
        """Punctuation around emotion words should not prevent matching."""
        tokens = [
            {'token': 'happy!', 'probability': 0.5},
            {'token': '"love"', 'probability': 0.3},
        ]
        result = extract_emotions_from_logits(tokens)
        assert 'valence' in result


@pytest.mark.django_db
class TestAmygdalaContinuousDecay:
    """Tests for emotional decay behavior."""

    def test_decay_moves_toward_baselines(self, agent_config, mock_bus):
        """After _apply_decay, dimensions should move toward baselines."""
        region = _make_continuous_amygdala(agent_config, mock_bus, thresholds={'decay_rate': 0.5})
        region._valence = 1.0
        region._arousal = 1.0
        region._curiosity = 1.0
        region._warmth = 1.0
        region._desire = 1.0
        region._creativity = 1.0

        region._apply_decay()

        for key in DIMENSION_KEYS:
            current = getattr(region, f'_{key}')
            baseline = BASELINES[key]
            expected = 1.0 + (baseline - 1.0) * 0.5
            assert abs(current - expected) < 0.001, f'{key}: expected {expected}, got {current}'

    def test_repeated_decay_converges(self, agent_config, mock_bus):
        """Many decay cycles should converge to baselines."""
        region = _make_continuous_amygdala(agent_config, mock_bus, thresholds={'decay_rate': 0.15})
        region._valence = 1.0
        region._arousal = 1.0

        for _ in range(20):
            region._apply_decay()

        assert abs(region._valence - BASELINES['valence']) < 0.05
        assert abs(region._arousal - BASELINES['arousal']) < 0.05


@pytest.mark.django_db
class TestAmygdalaContinuousConversationBoost:
    """Tests for conversation boost behavior -- must match tick-based amygdala."""

    def test_high_intimacy_boosts_desire_and_warmth(self, agent_config, mock_bus):
        """High intimacy should boost desire and warmth."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._desire = 0.1
        region._warmth = 0.1
        messages = [{
            'region': 'conversation_cortex',
            'content': 'active',
            'metadata': {'conversation_state': 'active', 'intimacy': 0.9, 'operator_valence': 0.0},
        }]
        region._apply_conversation_boost(messages)

        assert region._desire > 0.1
        assert region._warmth > 0.1

    def test_high_operator_valence_boosts_arousal_and_valence(self, agent_config, mock_bus):
        """High operator_valence should boost arousal and valence."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._arousal = 0.3
        region._valence = 0.5
        messages = [{
            'region': 'conversation_cortex',
            'content': 'active',
            'metadata': {'conversation_state': 'active', 'intimacy': 0.0, 'operator_valence': 0.8},
        }]
        region._apply_conversation_boost(messages)

        assert region._arousal > 0.3
        assert region._valence > 0.5

    def test_negative_operator_valence_boosts_arousal_not_valence(self, agent_config, mock_bus):
        """Negative operator_valence boosts arousal (abs value) but not valence."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        initial_arousal = region._arousal
        initial_valence = region._valence
        messages = [{
            'region': 'conversation_cortex',
            'content': 'active',
            'metadata': {'conversation_state': 'active', 'intimacy': 0.0, 'operator_valence': -0.8},
        }]
        region._apply_conversation_boost(messages)

        assert region._arousal > initial_arousal
        assert region._valence == initial_valence

    def test_skips_non_active_conversation(self, agent_config, mock_bus):
        """Should not boost from idle conversation messages."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        initial_desire = region._desire
        messages = [{
            'region': 'conversation_cortex',
            'content': 'idle',
            'metadata': {'conversation_state': 'idle', 'intimacy': 0.9, 'operator_valence': 0.9},
        }]
        region._apply_conversation_boost(messages)

        assert region._desire == initial_desire


@pytest.mark.django_db
class TestAmygdalaContinuousOverride:
    """Tests for override file handling."""

    def test_check_override_no_file(self, agent_config, mock_bus):
        """Returns None when override file does not exist."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        with patch('regions.amygdala_continuous.OVERRIDE_PATH') as mock_path:
            mock_path.exists.return_value = False
            assert region._check_override() is None

    def test_check_override_valid_file(self, agent_config, mock_bus):
        """Returns validated dimensions from override file."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        override_json = json.dumps({'valence': 0.9, 'arousal': 0.8, 'description': 'overridden'})
        with patch('regions.amygdala_continuous.OVERRIDE_PATH') as mock_path:
            mock_path.exists.return_value = True
            mock_path.read_text.return_value = override_json
            result = region._check_override()

        assert result is not None
        assert result['valence'] == 0.9
        assert result['description'] == 'overridden'

    def test_check_override_empty_description_uses_current(self, agent_config, mock_bus):
        """Empty description in override falls back to current description."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._description = 'existing mood'
        override_json = json.dumps({'valence': 0.9, 'arousal': 0.8})
        with patch('regions.amygdala_continuous.OVERRIDE_PATH') as mock_path:
            mock_path.exists.return_value = True
            mock_path.read_text.return_value = override_json
            result = region._check_override()

        assert result is not None
        assert result['description'] == 'existing mood'

    def test_check_override_corrupt_file_returns_none(self, agent_config, mock_bus):
        """Corrupt override file returns None and logs error."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        with patch('regions.amygdala_continuous.OVERRIDE_PATH') as mock_path:
            mock_path.exists.return_value = True
            mock_path.read_text.side_effect = OSError('read error')
            assert region._check_override() is None


@pytest.mark.django_db
class TestAmygdalaContinuousOnBusEvent:
    """Tests for the event-driven bus message processing."""

    async def test_skips_own_messages(self, agent_config, mock_bus):
        """Messages from the amygdala itself should be ignored (no feedback loop)."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._forward = AsyncMock()

        await region._on_bus_event({
            'region': 'amygdala',
            'content': 'warmly present',
            'escalation_score': 0.0,
            'metadata': {},
        })

        region._forward.assert_not_called()

    async def test_skips_heartbeat_messages(self, agent_config, mock_bus):
        """Heartbeat messages should be ignored."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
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
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})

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

    async def test_blends_emotional_signal_with_ema(self, agent_config, mock_bus):
        """Emotional signal from Mamba output should be blended via EMA."""
        region = _make_continuous_amygdala(agent_config, mock_bus, thresholds={'ema_alpha': 0.5})
        region._valence = 0.5
        # Mock forward to return tokens that produce a strong positive valence signal
        region._forward = AsyncMock(return_value={
            'top_tokens': [
                {'token': 'happy', 'probability': 0.8},
                {'token': 'love', 'probability': 0.6},
            ],
            'logits': [],
            'hidden_norm': 0.0,
        })

        await region._on_bus_event({
            'region': 'sensory',
            'content': 'good news',
            'escalation_score': 0.0,
            'metadata': {},
        })

        # Valence should have moved upward from 0.5
        assert region._valence > 0.5

    async def test_applies_conversation_boost_on_active_conv(self, agent_config, mock_bus):
        """Active conversation messages should trigger conversation boost."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._desire = 0.1
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})

        with patch.object(region, '_apply_conversation_boost', wraps=region._apply_conversation_boost) as boost_spy:
            await region._on_bus_event({
                'region': 'conversation_cortex',
                'content': 'active conversation',
                'escalation_score': 0.3,
                'metadata': {'conversation_state': 'active', 'intimacy': 0.8, 'operator_valence': 0.6},
            })

        boost_spy.assert_called_once()

    async def test_does_not_boost_on_non_conversation(self, agent_config, mock_bus):
        """Non-conversation messages should not trigger conversation boost."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})

        with patch.object(region, '_apply_conversation_boost') as boost_spy:
            await region._on_bus_event({
                'region': 'sensory',
                'content': 'stimulus',
                'escalation_score': 0.0,
                'metadata': {},
            })

        boost_spy.assert_not_called()

    async def test_publishes_updated_state_to_bus(self, agent_config, mock_bus):
        """After processing, should publish updated emotional state to bus."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})

        await region._on_bus_event({
            'region': 'sensory',
            'content': 'test stimulus',
            'escalation_score': 0.0,
            'metadata': {},
        })

        # Check that bus.publish was called with amygdala state
        messages = await mock_bus.drain()
        amygdala_msgs = [m for m in messages if m['region'] == 'amygdala']
        assert len(amygdala_msgs) >= 1
        meta = amygdala_msgs[-1]['metadata']
        for key in DIMENSION_KEYS:
            assert key in meta, f'Missing dimension in bus message: {key}'

    async def test_enforces_floors_after_ema_blend(self, agent_config, mock_bus):
        """After EMA blending, valence/arousal floors should still be enforced."""
        region = _make_continuous_amygdala(agent_config, mock_bus, thresholds={'ema_alpha': 1.0})
        region._valence = 0.5
        # Mock forward to return tokens that would push valence very low
        region._forward = AsyncMock(return_value={
            'top_tokens': [
                {'token': 'sad', 'probability': 1.0},
                {'token': 'angry', 'probability': 1.0},
                {'token': 'frustrated', 'probability': 1.0},
            ],
            'logits': [],
            'hidden_norm': 0.0,
        })

        await region._on_bus_event({
            'region': 'sensory',
            'content': 'bad stuff',
            'escalation_score': 0.0,
            'metadata': {},
        })

        assert region._valence >= region._valence_floor
        assert region._arousal >= region._arousal_floor

    async def test_bus_message_format_matches_tick_based(self, agent_config, mock_bus):
        """Published bus messages should have the same structure as tick-based amygdala."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})

        await region._on_bus_event({
            'region': 'sensory',
            'content': 'test',
            'escalation_score': 0.0,
            'metadata': {},
        })

        messages = await mock_bus.drain()
        amygdala_msgs = [m for m in messages if m['region'] == 'amygdala']
        assert len(amygdala_msgs) >= 1
        msg = amygdala_msgs[-1]

        # Must have same keys as tick-based amygdala output
        assert msg['region'] == 'amygdala'
        assert isinstance(msg['content'], str)
        assert isinstance(msg['escalation_score'], float)
        assert isinstance(msg['metadata'], dict)
        assert 'description' in msg['metadata']


@pytest.mark.django_db
class TestAmygdalaContinuousMaintenanceTick:
    """Tests for the periodic maintenance tick."""

    async def test_applies_decay_when_no_override(self, agent_config, mock_bus):
        """Maintenance tick should apply decay when no override file exists."""
        region = _make_continuous_amygdala(agent_config, mock_bus, thresholds={'decay_rate': 0.5})
        region._valence = 1.0
        region._arousal = 1.0
        region._mamba_cache = None  # No cache to checkpoint

        with patch.object(region, '_check_override', return_value=None), \
             patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch('regions.amygdala_continuous.save_json_atomic'):
            await region._maintenance_tick()

        # Decay should have moved values toward baselines
        assert region._valence < 1.0
        assert region._arousal < 1.0

    async def test_applies_override_when_present(self, agent_config, mock_bus):
        """Maintenance tick should apply override and skip decay."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._mamba_cache = None

        override = {
            'valence': -0.5, 'arousal': 0.9,
            'description': 'overridden mood',
        }
        with patch.object(region, '_check_override', return_value=dict(override)), \
             patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch('regions.amygdala_continuous.save_json_atomic'):
            await region._maintenance_tick()

        assert region._valence == -0.5
        assert region._arousal == 0.9
        assert region._description == 'overridden mood'

    async def test_persists_state_on_decay(self, agent_config, mock_bus):
        """State should be persisted after decay."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._mamba_cache = None

        with patch.object(region, '_check_override', return_value=None), \
             patch.object(region, 'save_state', new_callable=AsyncMock) as save_spy, \
             patch('regions.amygdala_continuous.save_json_atomic'):
            await region._maintenance_tick()

        save_spy.assert_called_once()
        state = save_spy.call_args[0][0]
        assert state['source'] == 'decay'

    async def test_persists_state_on_override(self, agent_config, mock_bus):
        """State should be persisted with source='override' when override is active."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._mamba_cache = None

        override = {'valence': 0.9, 'description': 'override'}
        with patch.object(region, '_check_override', return_value=dict(override)), \
             patch.object(region, 'save_state', new_callable=AsyncMock) as save_spy, \
             patch('regions.amygdala_continuous.save_json_atomic'):
            await region._maintenance_tick()

        save_spy.assert_called_once()
        state = save_spy.call_args[0][0]
        assert state['source'] == 'override'

    async def test_checkpoints_mamba_state(self, agent_config, mock_bus):
        """Maintenance tick should checkpoint Mamba hidden state via super()."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._mamba_cache = None  # No cache, so checkpoint is a no-op

        with patch.object(region, '_check_override', return_value=None), \
             patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch('regions.amygdala_continuous.save_json_atomic'), \
             patch.object(region, '_checkpoint', new_callable=AsyncMock) as checkpoint_spy:
            await region._maintenance_tick()

        checkpoint_spy.assert_called_once()


@pytest.mark.django_db
class TestAmygdalaContinuousPersistState:
    """Tests for state persistence."""

    async def test_persist_state_calls_save_state_and_atomic(self, agent_config, mock_bus):
        """_persist_state should call save_state and save_json_atomic."""
        region = _make_continuous_amygdala(agent_config, mock_bus)

        with patch.object(region, 'save_state', new_callable=AsyncMock) as save_spy, \
             patch('regions.amygdala_continuous.save_json_atomic') as atomic_spy:
            await region._persist_state(source='test')

        save_spy.assert_called_once()
        atomic_spy.assert_called_once()

    async def test_persist_state_handles_oserror(self, agent_config, mock_bus):
        """_persist_state should log but not raise when save_json_atomic fails."""
        region = _make_continuous_amygdala(agent_config, mock_bus)

        with patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch('regions.amygdala_continuous.save_json_atomic', side_effect=OSError('disk full')):
            # Should not raise
            await region._persist_state(source='test')


@pytest.mark.django_db
class TestAmygdalaContinuousApplyDimensions:
    """Tests for _apply_dimensions -- must match tick-based behavior exactly."""

    def test_enforce_floors_clamps_values(self, agent_config, mock_bus):
        """With enforce_floors=True, valence/arousal are clamped to floors."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._apply_dimensions({'valence': 0.1, 'arousal': 0.05}, enforce_floors=True)

        assert region._valence == region._valence_floor
        assert region._arousal == region._arousal_floor

    def test_no_floors_allows_negative_valence(self, agent_config, mock_bus):
        """With enforce_floors=False, negative valence is allowed."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._apply_dimensions({'valence': -0.8, 'arousal': 0.0}, enforce_floors=False)

        assert region._valence == -0.8
        assert region._arousal == 0.0

    def test_dimensions_clamped_to_unit_interval(self, agent_config, mock_bus):
        """Curiosity, warmth, desire, creativity are clamped to [0, 1]."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        region._apply_dimensions({
            'curiosity': 1.5, 'warmth': -0.3,
            'desire': 2.0, 'creativity': -1.0,
        })

        assert region._curiosity == 1.0
        assert region._warmth == 0.0
        assert region._desire == 1.0
        assert region._creativity == 0.0


class TestAmygdalaContinuousDescription:
    """Tests for the heuristic description generator."""

    def test_default_description_when_near_baselines(self, agent_config, mock_bus):
        """Near-baseline state should produce 'warmly present'."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        # Set all dimensions to baselines
        for key in DIMENSION_KEYS:
            setattr(region, f'_{key}', BASELINES[key])

        desc = region._generate_description()
        assert desc == 'warmly present'

    def test_description_reflects_high_curiosity(self, agent_config, mock_bus):
        """High curiosity deviation should produce a description containing 'curious'."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        for key in DIMENSION_KEYS:
            setattr(region, f'_{key}', BASELINES[key])
        region._curiosity = 1.0  # Well above baseline

        desc = region._generate_description()
        assert 'curious' in desc

    def test_description_reflects_high_warmth(self, agent_config, mock_bus):
        """High warmth deviation should produce a description containing 'warm'."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        for key in DIMENSION_KEYS:
            setattr(region, f'_{key}', BASELINES[key])
        region._warmth = 1.0

        desc = region._generate_description()
        assert 'warm' in desc

    def test_description_combines_two_dimensions(self, agent_config, mock_bus):
        """Two strong deviations should produce a two-word description."""
        region = _make_continuous_amygdala(agent_config, mock_bus)
        for key in DIMENSION_KEYS:
            setattr(region, f'_{key}', BASELINES[key])
        region._curiosity = 1.0
        region._warmth = 1.0

        desc = region._generate_description()
        # Should be two words (secondary + primary)
        assert len(desc.split()) >= 2


class TestEmotionWordLists:
    """Tests to verify emotion word list completeness and consistency."""

    def test_all_dimensions_have_word_lists(self):
        """Every dimension should have at least one word list."""
        for dim in DIMENSION_KEYS:
            assert dim in EMOTION_WORDS, f'Missing emotion word list for {dim}'
            assert len(EMOTION_WORDS[dim]) >= 1

    def test_bipolar_dimensions_have_both_polarities(self):
        """Valence and arousal should have both positive/negative or high/low lists."""
        assert 'positive' in EMOTION_WORDS['valence']
        assert 'negative' in EMOTION_WORDS['valence']
        assert 'high' in EMOTION_WORDS['arousal']
        assert 'low' in EMOTION_WORDS['arousal']

    def test_word_lists_non_empty(self):
        """All word lists should contain at least one word."""
        for dim, polarities in EMOTION_WORDS.items():
            for polarity, words in polarities.items():
                assert len(words) > 0, f'Empty word list: {dim}.{polarity}'

    def test_word_map_populated(self):
        """The precomputed word map should have entries."""
        from regions.amygdala_continuous import _WORD_MAP
        assert len(_WORD_MAP) > 0
