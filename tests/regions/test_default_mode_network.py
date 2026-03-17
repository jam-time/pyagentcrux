"""Tests for the Default Mode Network brain region."""
from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from regions.default_mode_network import (
    DefaultModeNetwork,
    IDLE_THRESHOLD_S,
    SEED_WORDS,
)


def _make_dmn(
    agent_config: dict[str, Any],
    mock_bus: Any,
    mock_inference: AsyncMock,
) -> DefaultModeNetwork:
    """Build a DefaultModeNetwork instance with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('models', {})['dmn'] = 'test-dmn-model'
    return DefaultModeNetwork(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)


def _msg(
    region: str,
    content: str = '',
    escalation_score: float = 0.0,
    metadata: dict[str, Any] | None = None,
    timestamp: float | None = None,
) -> dict[str, Any]:
    """Build a bus message dict for test inputs."""
    return {
        'region': region,
        'content': content,
        'timestamp': timestamp if timestamp is not None else time.time(),
        'escalation_score': escalation_score,
        'metadata': metadata or {},
    }


@pytest.mark.django_db
class TestDefaultModeNetwork:
    """Tests for DMN _process behavior."""

    async def test_suppressed_when_conversation_recent(self, agent_config, mock_bus, mock_inference):
        """Should return heartbeat when conversation_cortex published recently."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        messages = [_msg('conversation_cortex', 'hello', timestamp=time.time() - 10)]

        result = await dmn._process(messages)

        assert result is not None
        assert result['content'] == 'idle-suppressed'
        assert result['escalation_score'] == 0.0
        assert result['metadata']['type'] == 'heartbeat'
        assert result['metadata']['reason'] == 'active_conversation'
        mock_inference.generate.assert_not_called()

    async def test_suppressed_when_social_cortex_high_escalation(self, agent_config, mock_bus, mock_inference):
        """Should return heartbeat when social_cortex has escalation > 0.5."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        # conversation_cortex is old enough to not suppress
        messages = [
            _msg('conversation_cortex', 'old', timestamp=time.time() - IDLE_THRESHOLD_S - 100),
            _msg('social_cortex', 'active social', escalation_score=0.8),
        ]

        result = await dmn._process(messages)

        assert result is not None
        assert result['content'] == 'idle-suppressed'
        assert result['metadata']['type'] == 'heartbeat'
        assert result['metadata']['reason'] == 'social_active'
        mock_inference.generate.assert_not_called()

    async def test_social_cortex_low_escalation_does_not_suppress(self, agent_config, mock_bus, mock_inference):
        """Social cortex with escalation <= 0.5 should not suppress DMN."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'A wandering thought about patterns.'
        messages = [
            _msg('conversation_cortex', 'old', timestamp=time.time() - IDLE_THRESHOLD_S - 100),
            _msg('social_cortex', 'quiet social', escalation_score=0.3),
        ]

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['mirror', 'spiral']
            result = await dmn._process(messages)

        assert result is not None
        assert result['content'] != 'idle-suppressed'
        assert result['metadata']['type'] == 'mind_wandering'

    async def test_generates_thought_when_truly_idle(self, agent_config, mock_bus, mock_inference):
        """Should call inference and return a thought when no recent conversation."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'What if fractals dream in spirals?'
        messages = [
            _msg('conversation_cortex', 'old convo', timestamp=time.time() - IDLE_THRESHOLD_S - 60),
        ]

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['fractal', 'spiral']
            result = await dmn._process(messages)

        assert result is not None
        assert result['region'] == 'default_mode_network'
        assert result['content'] == 'What if fractals dream in spirals?'
        assert result['metadata']['type'] == 'mind_wandering'
        mock_inference.generate.assert_called_once()

    async def test_generates_thought_with_no_messages(self, agent_config, mock_bus, mock_inference):
        """Should generate thought when message list is empty (no conversation_cortex at all)."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'Silence has a texture.'

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['echo', 'liminal']
            result = await dmn._process([])

        assert result is not None
        assert result['content'] == 'Silence has a texture.'
        assert result['metadata']['type'] == 'mind_wandering'

    async def test_seed_words_included_in_prompt(self, agent_config, mock_bus, mock_inference):
        """The inference prompt should contain the randomly selected seed words."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'A thought.'

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['phosphorescence', 'lattice']
            await dmn._process([])

        call_args = mock_inference.generate.call_args
        prompt = call_args.kwargs.get('prompt', call_args[1].get('prompt', ''))
        assert 'phosphorescence' in prompt
        assert 'lattice' in prompt

    async def test_seed_words_in_metadata(self, agent_config, mock_bus, mock_inference):
        """Result metadata should include the seed words used."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'A thought.'

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['entropy', 'chrysalis']
            result = await dmn._process([])

        assert result is not None
        assert result['metadata']['seed_words'] == ['entropy', 'chrysalis']

    async def test_emotional_context_from_amygdala(self, agent_config, mock_bus, mock_inference):
        """Amygdala message metadata should be used as emotional context in prompt."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'A melancholic reflection.'
        messages = [
            _msg('amygdala', 'emotional state', metadata={
                'description': 'wistful',
                'valence': 'low',
                'arousal': 'medium',
            }),
        ]

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['echo', 'drift']
            result = await dmn._process(messages)

        assert result is not None
        assert result['metadata']['emotional_context'] == 'wistful low medium'

        call_args = mock_inference.generate.call_args
        prompt = call_args.kwargs.get('prompt', call_args[1].get('prompt', ''))
        assert 'wistful low medium' in prompt

    async def test_emotional_context_defaults_to_neutral(self, agent_config, mock_bus, mock_inference):
        """Without amygdala message, emotional context should be 'neutral'."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'A neutral thought.'

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['mirror', 'tangent']
            result = await dmn._process([])

        assert result is not None
        assert result['metadata']['emotional_context'] == 'neutral'

    async def test_cross_domain_escalation_boost(self, agent_config, mock_bus, mock_inference):
        """Thoughts containing connection keywords should get 0.3 escalation."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'This reminds me of how fractals connect to music.'

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['fractal', 'cadence']
            result = await dmn._process([])

        assert result is not None
        assert result['escalation_score'] == 0.3

    @pytest.mark.parametrize('keyword', ['connect', 'remind', 'like how', 'similar to', 'between', 'merge', 'overlap'])
    async def test_cross_domain_keywords_all_trigger_boost(self, agent_config, mock_bus, mock_inference, keyword: str):
        """Each cross-domain hint keyword should trigger the 0.3 escalation boost."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = f'Something that {keyword} things.'

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['echo', 'drift']
            result = await dmn._process([])

        assert result is not None
        assert result['escalation_score'] == 0.3

    async def test_normal_escalation_for_regular_thought(self, agent_config, mock_bus, mock_inference):
        """Thoughts without connection keywords should get 0.05 escalation."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'The sky is a peculiar shade of indigo today.'

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['iridescent', 'penumbra']
            result = await dmn._process([])

        assert result is not None
        assert result['escalation_score'] == 0.05

    async def test_inference_failure_returns_none(self, agent_config, mock_bus, mock_inference):
        """When inference raises an exception, _process should return None gracefully."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.side_effect = RuntimeError('model unavailable')

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['echo', 'drift']
            result = await dmn._process([])

        assert result is None

    async def test_inference_returns_none_result_is_none(self, agent_config, mock_bus, mock_inference):
        """When inference returns None, _process should return None."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = None

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['echo', 'drift']
            result = await dmn._process([])

        assert result is None

    async def test_inference_returns_whitespace_produces_empty_thought(self, agent_config, mock_bus, mock_inference):
        """When inference returns whitespace, the thought is stripped to empty string but still returned."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = '   '

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['echo', 'drift']
            result = await dmn._process([])

        # Whitespace response passes the `not response` check (truthy string),
        # so a message is returned with empty stripped content
        assert result is not None
        assert result['content'] == ''

    async def test_output_metadata_structure(self, agent_config, mock_bus, mock_inference):
        """Result metadata should contain type, seed_words, idle_duration_s, and emotional_context."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'A structured thought.'
        messages = [
            _msg('conversation_cortex', 'old', timestamp=time.time() - IDLE_THRESHOLD_S - 120),
        ]

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['osmosis', 'parallax']
            result = await dmn._process(messages)

        assert result is not None
        meta = result['metadata']
        assert meta['type'] == 'mind_wandering'
        assert meta['seed_words'] == ['osmosis', 'parallax']
        assert isinstance(meta['idle_duration_s'], int)
        assert meta['idle_duration_s'] >= IDLE_THRESHOLD_S + 120 - 2  # allow 2s tolerance
        assert 'emotional_context' in meta

    async def test_idle_duration_calculated_from_last_conversation(self, agent_config, mock_bus, mock_inference):
        """idle_duration_s should reflect time since last conversation_cortex message."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'Idle thought.'
        idle_offset = 600  # 10 minutes idle
        messages = [
            _msg('conversation_cortex', 'old', timestamp=time.time() - idle_offset),
        ]

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['drift', 'cadence']
            result = await dmn._process(messages)

        assert result is not None
        # Should be approximately idle_offset seconds
        assert abs(result['metadata']['idle_duration_s'] - idle_offset) < 5

    async def test_thought_truncated_to_500_chars(self, agent_config, mock_bus, mock_inference):
        """Long inference responses should be truncated to 500 characters."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        long_response = 'x' * 1000
        mock_inference.generate.return_value = long_response

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['echo', 'drift']
            result = await dmn._process([])

        assert result is not None
        assert len(result['content']) == 500

    async def test_hippocampus_themes_included_in_prompt(self, agent_config, mock_bus, mock_inference):
        """Hippocampus message content should appear in the inference prompt."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'A themed thought.'
        messages = [
            _msg('hippocampus', 'topology, recursion, jazz'),
        ]

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['fractal', 'echo']
            await dmn._process(messages)

        call_args = mock_inference.generate.call_args
        prompt = call_args.kwargs.get('prompt', call_args[1].get('prompt', ''))
        assert 'topology, recursion, jazz' in prompt

    async def test_temporal_context_included_in_prompt(self, agent_config, mock_bus, mock_inference):
        """Temporal cortex message should appear in the inference prompt."""
        dmn = _make_dmn(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'A timed thought.'
        messages = [
            _msg('temporal_cortex', 'late evening, winding down'),
        ]

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['liminal', 'penumbra']
            await dmn._process(messages)

        call_args = mock_inference.generate.call_args
        prompt = call_args.kwargs.get('prompt', call_args[1].get('prompt', ''))
        assert 'late evening, winding down' in prompt

    async def test_uses_configured_model(self, agent_config, mock_bus, mock_inference):
        """Should use the 'dmn' model from config, or fall back to default."""
        config = {**agent_config, 'models': {'dmn': 'custom-dmn:7b'}}
        dmn = DefaultModeNetwork(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)
        mock_inference.generate.return_value = 'A thought.'

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['echo', 'drift']
            await dmn._process([])

        call_args = mock_inference.generate.call_args
        model_arg = call_args.kwargs.get('model', call_args[1].get('model', ''))
        assert model_arg == 'custom-dmn:7b'

    async def test_falls_back_to_default_model(self, agent_config, mock_bus, mock_inference):
        """Without 'dmn' in models config, should use qwen2.5:3b default."""
        config = {**agent_config, 'models': {}}
        dmn = DefaultModeNetwork(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)
        mock_inference.generate.return_value = 'A thought.'

        with patch('regions.default_mode_network.random') as mock_random:
            mock_random.sample.return_value = ['echo', 'drift']
            await dmn._process([])

        call_args = mock_inference.generate.call_args
        model_arg = call_args.kwargs.get('model', call_args[1].get('model', ''))
        assert model_arg == 'qwen2.5:3b'

    def test_class_attributes(self):
        """DMN should have correct class-level configuration."""
        assert DefaultModeNetwork.name == 'default_mode_network'
        assert DefaultModeNetwork.default_tick_interval == 300.0
        assert DefaultModeNetwork.requires_model is True
        assert DefaultModeNetwork.modes == ('full',)

    def test_seed_words_are_nonempty(self):
        """SEED_WORDS should contain a reasonable number of entries."""
        assert len(SEED_WORDS) >= 10
        assert all(isinstance(w, str) and len(w) > 0 for w in SEED_WORDS)
