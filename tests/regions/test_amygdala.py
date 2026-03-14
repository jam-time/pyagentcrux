"""Tests for the Amygdala brain region."""
from __future__ import annotations

import json
import time
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from regions.amygdala import BASELINES, DEFAULT_STATE, DIMENSION_KEYS, Amygdala, validate_override


def _make_amygdala(
    agent_config: dict[str, Any],
    mock_bus: Any,
    mock_inference: AsyncMock,
    thresholds: dict[str, Any] | None = None,
) -> Amygdala:
    """Build an Amygdala instance with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['amygdala'] = thresholds or {}
    return Amygdala(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)


@pytest.mark.django_db
class TestAmygdala:

    async def test_tick_produces_emotional_vector(self, agent_config, mock_bus, mock_inference):
        """_process should return a dict with region, content, escalation_score, and metadata containing all 6 dimensions."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = json.dumps({
            'valence': 0.8, 'arousal': 0.6, 'curiosity': 0.7,
            'warmth': 0.5, 'desire': 0.2, 'creativity': 0.4,
            'description': 'warmly curious',
        })

        result = await region._process([])

        assert result is not None
        assert result['region'] == 'amygdala'
        assert 'content' in result
        meta = result['metadata']
        for key in DIMENSION_KEYS:
            assert key in meta, f'Missing dimension: {key}'

    def test_decay_rate_applied(self, agent_config, mock_bus, mock_inference):
        """After _apply_decay, dimensions should move toward baselines."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference, thresholds={'decay_rate': 0.5})
        # Set dimensions away from baselines
        region._valence = 1.0
        region._arousal = 1.0
        region._curiosity = 1.0
        region._warmth = 1.0
        region._desire = 1.0
        region._creativity = 1.0

        region._apply_decay()

        # After decay with rate 0.5, each dim should be halfway between current and baseline
        for key in DIMENSION_KEYS:
            current = getattr(region, f'_{key}')
            baseline = BASELINES[key]
            expected = 1.0 + (baseline - 1.0) * 0.5
            assert abs(current - expected) < 0.001, f'{key}: expected {expected}, got {current}'

    def test_self_anchoring_prevention(self, agent_config, mock_bus, mock_inference):
        """Repeated decay should keep moving toward baselines, not freeze."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference, thresholds={'decay_rate': 0.15})
        region._valence = 1.0
        region._arousal = 1.0

        for _ in range(20):
            region._apply_decay()

        # After many decay cycles, values should be very close to baselines
        assert abs(region._valence - BASELINES['valence']) < 0.05
        assert abs(region._arousal - BASELINES['arousal']) < 0.05

    def test_threshold_config_loading(self, agent_config, mock_bus, mock_inference):
        """Thresholds from config should override defaults."""
        thresholds = {
            'valence_floor': 0.3,
            'arousal_floor': 0.1,
            'decay_rate': 0.25,
            'override_max_age': 120.0,
        }
        region = _make_amygdala(agent_config, mock_bus, mock_inference, thresholds=thresholds)

        assert region._valence_floor == 0.3
        assert region._arousal_floor == 0.1
        assert region._decay_rate == 0.25
        assert region._override_max_age == 120.0

    async def test_inference_failure_returns_safe_defaults(self, agent_config, mock_bus, mock_inference):
        """When inference raises, _process should still return a result (not crash)."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        mock_inference.generate.side_effect = RuntimeError('inference down')

        result = await region._process([])

        assert result is not None
        assert result['region'] == 'amygdala'
        meta = result['metadata']
        # All 6 dimensions should be present even after inference failure
        for key in DIMENSION_KEYS:
            assert key in meta

    async def test_on_start_loads_persisted_state(self, agent_config, mock_bus, mock_inference):
        """on_start should restore dimensions from saved state with floor enforcement."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        saved = {
            'valence': 0.9, 'arousal': 0.7, 'curiosity': 0.8,
            'warmth': 0.6, 'desire': 0.4, 'creativity': 0.3,
            'description': 'restored state',
        }
        with patch.object(region, 'load_state', new_callable=AsyncMock, return_value=saved):
            await region.on_start()

        assert region._valence == 0.9
        assert region._arousal == 0.7
        assert region._curiosity == 0.8
        assert region._warmth == 0.6
        assert region._desire == 0.4
        assert region._creativity == 0.3
        assert region._description == 'restored state'

    async def test_on_start_enforces_floors(self, agent_config, mock_bus, mock_inference):
        """on_start should clamp valence/arousal to configured floors."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        saved = {'valence': 0.1, 'arousal': 0.05}
        with patch.object(region, 'load_state', new_callable=AsyncMock, return_value=saved):
            await region.on_start()

        assert region._valence == region._valence_floor
        assert region._arousal == region._arousal_floor

    async def test_on_start_empty_state_keeps_defaults(self, agent_config, mock_bus, mock_inference):
        """on_start with no saved state keeps DEFAULT_STATE values."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        with patch.object(region, 'load_state', new_callable=AsyncMock, return_value={}):
            await region.on_start()

        assert region._valence == DEFAULT_STATE['valence']
        assert region._description == DEFAULT_STATE['description']

    async def test_process_override_active(self, agent_config, mock_bus, mock_inference):
        """When an override file is active, _process should apply it and skip inference."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        override_data = {
            'valence': -0.5, 'arousal': 0.9, 'curiosity': 0.1,
            'warmth': 0.2, 'desire': 0.8, 'creativity': 0.3,
            'description': 'overridden mood',
        }
        with patch.object(region, '_check_override', return_value=dict(override_data)), \
             patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch('regions.amygdala.save_json_atomic'):

            result = await region._process([])

        assert result is not None
        assert result['content'] == 'overridden mood'
        # Override bypasses floors (enforce_floors=False), so negative valence is allowed
        assert region._valence == -0.5
        assert region._arousal == 0.9
        # Inference should NOT have been called
        mock_inference.generate.assert_not_called()

    async def test_process_conversation_active_applies_boost(self, agent_config, mock_bus, mock_inference):
        """When conversation_cortex signals active, _apply_conversation_boost runs instead of decay."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = json.dumps({
            'valence': 0.7, 'arousal': 0.5, 'curiosity': 0.6,
            'warmth': 0.4, 'desire': 0.3, 'creativity': 0.5,
            'description': 'engaged',
        })
        messages = [{
            'region': 'conversation_cortex',
            'content': 'Active conversation',
            'escalation_score': 0.3,
            'metadata': {'conversation_state': 'active', 'intimacy': 0.8, 'operator_valence': 0.6},
        }]

        with patch.object(region, '_apply_conversation_boost', wraps=region._apply_conversation_boost) as boost_spy, \
             patch.object(region, '_apply_decay') as decay_spy:
            result = await region._process(messages)

        boost_spy.assert_called_once()
        decay_spy.assert_not_called()
        assert result is not None

    async def test_process_no_conversation_applies_decay(self, agent_config, mock_bus, mock_inference):
        """Without active conversation signals, _apply_decay runs."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = json.dumps({
            'valence': 0.7, 'arousal': 0.5, 'description': 'calm',
        })
        messages = [{'region': 'sensory', 'content': 'quiet', 'escalation_score': 0.0, 'metadata': {}}]

        with patch.object(region, '_apply_decay') as decay_spy, \
             patch.object(region, '_apply_conversation_boost') as boost_spy:
            result = await region._process(messages)

        decay_spy.assert_called_once()
        boost_spy.assert_not_called()

    async def test_process_successful_inference_updates_state(self, agent_config, mock_bus, mock_inference):
        """Successful inference should update dimensions and persist state."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = json.dumps({
            'valence': 0.85, 'arousal': 0.7, 'curiosity': 0.9,
            'warmth': 0.6, 'desire': 0.4, 'creativity': 0.8,
            'description': 'creatively engaged',
        })

        with patch.object(region, 'save_state', new_callable=AsyncMock) as save_spy, \
             patch('regions.amygdala.save_json_atomic'):
            result = await region._process([])

        assert region._description == 'creatively engaged'
        assert region._valence == 0.85
        save_spy.assert_called_once()
        state_arg = save_spy.call_args[0][0]
        assert state_arg['source'] == 'inference'

    async def test_process_inference_returns_none_keeps_previous(self, agent_config, mock_bus, mock_inference):
        """When inference returns None, dimensions stay unchanged."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        region._valence = 0.75
        region._description = 'prior mood'
        mock_inference.generate.return_value = None

        result = await region._process([])

        assert result is not None
        assert region._description == 'prior mood'

    async def test_persist_state_writes_json_file(self, agent_config, mock_bus, mock_inference):
        """_persist_state should call save_state and save_json_atomic."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)

        with patch.object(region, 'save_state', new_callable=AsyncMock) as save_spy, \
             patch('regions.amygdala.save_json_atomic') as atomic_spy:
            await region._persist_state(source='test')

        save_spy.assert_called_once()
        atomic_spy.assert_called_once()

    async def test_persist_state_handles_oserror(self, agent_config, mock_bus, mock_inference):
        """_persist_state should log but not raise when save_json_atomic fails."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)

        with patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch('regions.amygdala.save_json_atomic', side_effect=OSError('disk full')):
            # Should not raise
            await region._persist_state(source='test')

    def test_check_override_no_file(self, agent_config, mock_bus, mock_inference):
        """_check_override returns None when override file does not exist."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        with patch('regions.amygdala.OVERRIDE_PATH') as mock_path:
            mock_path.exists.return_value = False
            assert region._check_override() is None

    def test_check_override_valid_file(self, agent_config, mock_bus, mock_inference):
        """_check_override returns validated dimensions from override file."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        override_json = json.dumps({'valence': 0.9, 'arousal': 0.8, 'description': 'overridden'})
        with patch('regions.amygdala.OVERRIDE_PATH') as mock_path:
            mock_path.exists.return_value = True
            mock_path.read_text.return_value = override_json
            result = region._check_override()

        assert result is not None
        assert result['valence'] == 0.9
        assert result['description'] == 'overridden'

    def test_check_override_empty_description_uses_current(self, agent_config, mock_bus, mock_inference):
        """_check_override fills in current description when override has empty description."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        region._description = 'existing mood'
        override_json = json.dumps({'valence': 0.9, 'arousal': 0.8})
        with patch('regions.amygdala.OVERRIDE_PATH') as mock_path:
            mock_path.exists.return_value = True
            mock_path.read_text.return_value = override_json
            result = region._check_override()

        assert result is not None
        assert result['description'] == 'existing mood'

    def test_check_override_corrupt_file_returns_none(self, agent_config, mock_bus, mock_inference):
        """_check_override returns None and logs when file is corrupt."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        with patch('regions.amygdala.OVERRIDE_PATH') as mock_path:
            mock_path.exists.return_value = True
            mock_path.read_text.side_effect = OSError('read error')
            assert region._check_override() is None

    def test_apply_dimensions_enforce_floors(self, agent_config, mock_bus, mock_inference):
        """_apply_dimensions with enforce_floors=True clamps valence/arousal to floors."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        region._apply_dimensions({'valence': 0.1, 'arousal': 0.05}, enforce_floors=True)

        assert region._valence == region._valence_floor
        assert region._arousal == region._arousal_floor

    def test_apply_dimensions_no_floors(self, agent_config, mock_bus, mock_inference):
        """_apply_dimensions with enforce_floors=False allows negative valence."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        region._apply_dimensions({'valence': -0.8, 'arousal': 0.0}, enforce_floors=False)

        assert region._valence == -0.8
        assert region._arousal == 0.0

    def test_conversation_boost_high_intimacy(self, agent_config, mock_bus, mock_inference):
        """_apply_conversation_boost with high intimacy raises desire and warmth."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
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

    def test_conversation_boost_high_operator_valence(self, agent_config, mock_bus, mock_inference):
        """_apply_conversation_boost with high operator_valence boosts arousal and valence."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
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

    def test_conversation_boost_negative_operator_valence(self, agent_config, mock_bus, mock_inference):
        """Negative operator_valence should still boost arousal (abs value) but not valence."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        initial_arousal = region._arousal
        initial_valence = region._valence
        messages = [{
            'region': 'conversation_cortex',
            'content': 'active',
            'metadata': {'conversation_state': 'active', 'intimacy': 0.0, 'operator_valence': -0.8},
        }]
        region._apply_conversation_boost(messages)

        assert region._arousal > initial_arousal  # abs(-0.8) > 0.3 triggers boost
        assert region._valence == initial_valence  # -0.8 is not > 0.3

    def test_conversation_boost_skips_non_active(self, agent_config, mock_bus, mock_inference):
        """_apply_conversation_boost ignores messages without active conversation_state."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        initial_desire = region._desire
        messages = [{
            'region': 'conversation_cortex',
            'content': 'idle',
            'metadata': {'conversation_state': 'idle', 'intimacy': 0.9, 'operator_valence': 0.9},
        }]
        region._apply_conversation_boost(messages)

        assert region._desire == initial_desire

    def test_build_activity_summary_empty(self, agent_config, mock_bus, mock_inference):
        """Empty messages produces quiet-state summary."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        assert 'No recent activity' in region._build_activity_summary([])

    def test_build_activity_summary_with_pfc_and_conv(self, agent_config, mock_bus, mock_inference):
        """Summary includes PFC and conversation sections when present."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        messages = [
            {'region': 'prefrontal_cortex', 'content': 'thinking about topology', 'escalation_score': 0.1, 'metadata': {}},
            {'region': 'conversation_cortex', 'content': 'chatting about math', 'escalation_score': 0.3, 'metadata': {}},
            {'region': 'sensory', 'content': 'quiet environment', 'escalation_score': 0.0, 'metadata': {}},
        ]
        summary = region._build_activity_summary(messages)

        assert 'PFC thoughts' in summary
        assert 'topology' in summary
        assert 'CONVERSATION' in summary
        assert 'chatting about math' in summary
        assert 'Environment signals' in summary

    def test_build_activity_summary_only_other_messages(self, agent_config, mock_bus, mock_inference):
        """Summary with only non-PFC/non-conversation messages still works."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        messages = [
            {'region': 'sensory', 'content': 'stimulus detected', 'escalation_score': 0.2, 'metadata': {}},
        ]
        summary = region._build_activity_summary(messages)

        assert 'Environment signals' in summary
        assert 'stimulus detected' in summary

    async def test_process_result_includes_description_in_metadata(self, agent_config, mock_bus, mock_inference):
        """After a successful _process, the result's metadata dict should contain a 'description' key with a non-empty string."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = json.dumps({
            'valence': 0.8, 'arousal': 0.6, 'curiosity': 0.7,
            'warmth': 0.5, 'desire': 0.2, 'creativity': 0.4,
            'description': 'warmly curious',
        })

        result = await region._process([])

        assert result is not None
        meta = result['metadata']
        assert 'description' in meta, 'metadata must contain description for dashboard timeline'
        assert isinstance(meta['description'], str)
        assert len(meta['description']) > 0

    def test_parse_response_missing_valence(self, agent_config, mock_bus, mock_inference):
        """_parse_response returns None when valence is missing."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        with patch('regions.amygdala.parse_json_response', return_value={'arousal': 0.5}):
            assert region._parse_response('{}') is None

    def test_parse_response_missing_arousal(self, agent_config, mock_bus, mock_inference):
        """_parse_response returns None when arousal is missing."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        with patch('regions.amygdala.parse_json_response', return_value={'valence': 0.5}):
            assert region._parse_response('{}') is None

    def test_parse_response_unparseable(self, agent_config, mock_bus, mock_inference):
        """_parse_response returns None when parse_json_response returns None."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        with patch('regions.amygdala.parse_json_response', return_value=None):
            assert region._parse_response('not json') is None

    def test_parse_response_bad_values(self, agent_config, mock_bus, mock_inference):
        """_parse_response returns None when dimension values can't be coerced to float."""
        region = _make_amygdala(agent_config, mock_bus, mock_inference)
        with patch('regions.amygdala.parse_json_response', return_value={'valence': 'abc', 'arousal': 0.5}):
            assert region._parse_response('{}') is None


class TestValidateOverride:
    """Tests for the pure validate_override function."""

    def test_valid_override_all_dimensions(self):
        """Override with all 6 dimensions and a fresh timestamp returns all dims + description."""
        now = time.time()
        data = {
            'timestamp': now - 10,
            'valence': 0.9,
            'arousal': 0.8,
            'curiosity': 0.7,
            'warmth': 0.6,
            'desire': 0.5,
            'creativity': 0.4,
            'description': 'intensely focused',
        }

        result = validate_override(data, now=now, max_age=300.0)

        assert result is not None
        for key in DIMENSION_KEYS:
            assert key in result
            assert result[key] == data[key]
        assert result['description'] == 'intensely focused'

    def test_expired_override_timestamp_too_old_returns_none(self):
        """Override whose timestamp exceeds max_age returns None."""
        now = time.time()
        data = {
            'timestamp': now - 600,
            'valence': 0.9,
            'arousal': 0.8,
        }

        result = validate_override(data, now=now, max_age=300.0)

        assert result is None

    def test_expired_override_expires_in_past_returns_none(self):
        """Override with an 'expires' field in the past returns None."""
        now = time.time()
        data = {
            'expires': now - 1,
            'valence': 0.9,
            'arousal': 0.8,
        }

        result = validate_override(data, now=now, max_age=300.0)

        assert result is None

    def test_override_with_partial_dimensions(self):
        """Override with only some dimensions returns only those dims."""
        now = time.time()
        data = {
            'timestamp': now - 5,
            'valence': 0.9,
            'warmth': 0.8,
        }

        result = validate_override(data, now=now, max_age=300.0)

        assert result is not None
        assert result['valence'] == 0.9
        assert result['warmth'] == 0.8
        assert 'arousal' not in result
        assert 'curiosity' not in result

    def test_override_with_no_dimensions_returns_none(self):
        """Override with no recognized dimension keys returns None."""
        now = time.time()
        data = {
            'timestamp': now - 5,
            'description': 'nothing here',
        }

        result = validate_override(data, now=now, max_age=300.0)

        assert result is None

    def test_description_included_when_present(self):
        """Description from data is included in the result."""
        now = time.time()
        data = {
            'valence': 0.5,
            'description': 'calm and centered',
        }

        result = validate_override(data, now=now, max_age=300.0)

        assert result is not None
        assert result['description'] == 'calm and centered'

    def test_description_defaults_to_empty_string(self):
        """Missing description defaults to empty string."""
        now = time.time()
        data = {'valence': 0.5}

        result = validate_override(data, now=now, max_age=300.0)

        assert result is not None
        assert result['description'] == ''

    def test_no_timestamp_no_expires_still_valid(self):
        """Override without timestamp or expires is always fresh."""
        now = time.time()
        data = {
            'valence': 0.7,
            'arousal': 0.3,
        }

        result = validate_override(data, now=now, max_age=300.0)

        assert result is not None
        assert result['valence'] == 0.7
