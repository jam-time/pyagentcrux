"""Tests for the PrefrontalCortex brain region."""
from __future__ import annotations

import json
import time
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from apps.brain.parsing import jaccard_word_similarity
from regions.prefrontal_cortex import PrefrontalCortex, _is_repetitive, _read_journal_tail, _read_hippocampus_context


def _make_pfc(
    agent_config: dict[str, Any],
    mock_bus: Any,
    mock_inference: AsyncMock,
    thresholds: dict[str, Any] | None = None,
) -> PrefrontalCortex:
    """Build a PrefrontalCortex with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['prefrontal_cortex'] = thresholds or {}
    return PrefrontalCortex(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)


@pytest.mark.django_db
class TestPrefrontalCortex:

    async def test_thought_generation(self, agent_config, mock_bus, mock_inference):
        """_process should generate a thought and publish it to the bus."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = json.dumps({
            'thought_type': 'curiosity',
            'thought': 'I wonder about the topology of knot invariants',
            'intensity': 0.7,
        })

        with patch('regions.prefrontal_cortex._read_hippocampus_context', return_value=''), \
             patch('regions.prefrontal_cortex._read_journal_tail', return_value=''), \
             patch.object(region, '_write_thought_state', new_callable=AsyncMock), \
             patch.object(region, 'save_state', new_callable=AsyncMock):

            result = await region._process([])

        assert result is not None
        assert result['region'] == 'prefrontal_cortex'
        assert 'knot invariants' in result['content']
        assert result['metadata']['thought_type'] == 'curiosity'
        assert result['metadata']['intensity'] == 0.7

    def test_repetition_detection(self, agent_config, mock_bus, mock_inference):
        """_is_repetitive should catch exact matches, substrings, and word overlap."""
        recent = ['I wonder about the topology of knot invariants']

        # Exact match
        assert _is_repetitive('I wonder about the topology of knot invariants', recent) is True

        # Substring
        assert _is_repetitive('the topology of knot invariants', recent) is True

        # High word overlap (same words, slightly different)
        assert _is_repetitive('I wonder about the topology of knot invariants today', recent) is True

        # Completely different
        assert _is_repetitive('The weather is nice today', recent) is False

    def test_similarity_threshold(self, agent_config, mock_bus, mock_inference):
        """jaccard_word_similarity should return correct Jaccard coefficient."""
        assert jaccard_word_similarity('hello world', 'hello world') == 1.0
        assert jaccard_word_similarity('hello world', 'goodbye moon') == 0.0
        assert jaccard_word_similarity('', 'hello') == 0.0

        sim = jaccard_word_similarity('the quick brown fox', 'the slow brown fox')
        assert 0.5 < sim < 1.0

    def test_threshold_config_loading(self, agent_config, mock_bus, mock_inference):
        """Thresholds from config should override defaults."""
        thresholds = {
            'recent_thought_window': 20,
            'similarity_threshold': 0.9,
        }
        region = _make_pfc(agent_config, mock_bus, mock_inference, thresholds=thresholds)

        assert region._thought_window == 20
        assert region._similarity_threshold == 0.9

    async def test_inference_failure_returns_safe_defaults(self, agent_config, mock_bus, mock_inference):
        """When inference raises, _process should return an error result."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        mock_inference.generate.side_effect = RuntimeError('model offline')

        with patch('regions.prefrontal_cortex._read_hippocampus_context', return_value=''), \
             patch('regions.prefrontal_cortex._read_journal_tail', return_value=''):

            result = await region._process([])

        assert result is not None
        assert result['region'] == 'prefrontal_cortex'
        assert result['metadata'].get('error') is True
        assert result['escalation_score'] == 0.0

    async def test_inference_returns_none_gives_error_result(self, agent_config, mock_bus, mock_inference):
        """When _call_inference returns None, _process returns an error result."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = None

        with patch('regions.prefrontal_cortex._read_hippocampus_context', return_value=''), \
             patch('regions.prefrontal_cortex._read_journal_tail', return_value=''):
            result = await region._process([])

        assert result is not None
        assert result['metadata'].get('error') is True

    async def test_parse_failure_returns_parse_error(self, agent_config, mock_bus, mock_inference):
        """When response can't be parsed, _process returns a parse_error result."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'not valid json at all'

        with patch('regions.prefrontal_cortex._read_hippocampus_context', return_value=''), \
             patch('regions.prefrontal_cortex._read_journal_tail', return_value=''), \
             patch('regions.prefrontal_cortex.parse_json_response', return_value=None):
            result = await region._process([])

        assert result is not None
        assert result['metadata'].get('parse_error') is True

    async def test_repetitive_thought_suppressed(self, agent_config, mock_bus, mock_inference):
        """A thought matching a recent thought should be suppressed."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        region._recent_thoughts = ['I wonder about knot invariants']
        mock_inference.generate.return_value = json.dumps({
            'thought_type': 'curiosity',
            'thought': 'I wonder about knot invariants',
            'intensity': 0.5,
        })

        with patch('regions.prefrontal_cortex._read_hippocampus_context', return_value=''), \
             patch('regions.prefrontal_cortex._read_journal_tail', return_value=''):
            result = await region._process([])

        assert result is not None
        assert result['metadata'].get('repetitive') is True

    async def test_successful_thought_increments_count(self, agent_config, mock_bus, mock_inference):
        """A novel thought should increment thought_count and appear in recent_thoughts."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        assert region._thought_count == 0
        mock_inference.generate.return_value = json.dumps({
            'thought_type': 'reflection',
            'thought': 'The topology of manifolds reminds me of braids',
            'intensity': 0.6,
        })

        with patch('regions.prefrontal_cortex._read_hippocampus_context', return_value=''), \
             patch('regions.prefrontal_cortex._read_journal_tail', return_value=''), \
             patch.object(region, '_write_thought_state', new_callable=AsyncMock), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            result = await region._process([])

        assert region._thought_count == 1
        assert 'manifolds' in region._recent_thoughts[-1]
        assert result['metadata']['thought_type'] == 'reflection'
        assert result['metadata']['thought_count'] == 1

    async def test_thought_window_trimming(self, agent_config, mock_bus, mock_inference):
        """Recent thoughts list should be trimmed to thought_window size."""
        region = _make_pfc(agent_config, mock_bus, mock_inference, thresholds={'recent_thought_window': 3})
        region._recent_thoughts = ['thought1', 'thought2', 'thought3']
        mock_inference.generate.return_value = json.dumps({
            'thought_type': 'curiosity',
            'thought': 'A completely new thought about category theory',
            'intensity': 0.5,
        })

        with patch('regions.prefrontal_cortex._read_hippocampus_context', return_value=''), \
             patch('regions.prefrontal_cortex._read_journal_tail', return_value=''), \
             patch.object(region, '_write_thought_state', new_callable=AsyncMock), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            result = await region._process([])

        assert len(region._recent_thoughts) == 3
        assert region._recent_thoughts[0] == 'thought2'  # oldest trimmed

    async def test_escalation_score_calculation(self, agent_config, mock_bus, mock_inference):
        """Escalation score should follow ESCALATION_MAP for the thought_type."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = json.dumps({
            'thought_type': 'social_impulse',
            'thought': 'I should tell operator about this interesting math proof',
            'intensity': 1.0,
        })

        with patch('regions.prefrontal_cortex._read_hippocampus_context', return_value=''), \
             patch('regions.prefrontal_cortex._read_journal_tail', return_value=''), \
             patch.object(region, '_write_thought_state', new_callable=AsyncMock), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            result = await region._process([])

        # social_impulse: base=0.4, scale=0.3, intensity=1.0 -> 0.4 + 1.0*0.3 = 0.7
        assert abs(result['escalation_score'] - 0.7) < 0.001

    async def test_on_start_restores_state(self, agent_config, mock_bus, mock_inference):
        """on_start should restore recent_thoughts and thought_count from saved state."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        saved = {
            'recent_thoughts': ['thought_a', 'thought_b'],
            'thought_count': 42,
        }
        with patch.object(region, 'load_state', new_callable=AsyncMock, return_value=saved):
            await region.on_start()

        assert region._recent_thoughts == ['thought_a', 'thought_b']
        assert region._thought_count == 42

    async def test_on_start_migrates_last_thought(self, agent_config, mock_bus, mock_inference):
        """on_start should migrate legacy single last_thought to list."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        saved = {'last_thought': 'legacy thought', 'thought_count': 5}
        with patch.object(region, 'load_state', new_callable=AsyncMock, return_value=saved):
            await region.on_start()

        assert region._recent_thoughts == ['legacy thought']
        assert region._thought_count == 5

    async def test_on_start_empty_state(self, agent_config, mock_bus, mock_inference):
        """on_start with no saved state keeps defaults."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        with patch.object(region, 'load_state', new_callable=AsyncMock, return_value={}):
            await region.on_start()

        assert region._recent_thoughts == []
        assert region._thought_count == 0

    async def test_on_stop_persists_state(self, agent_config, mock_bus, mock_inference):
        """on_stop should persist current state."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        region._thought_count = 10
        region._recent_thoughts = ['thought1']

        with patch.object(region, 'save_state', new_callable=AsyncMock) as save_spy:
            await region.on_stop()

        save_spy.assert_called_once()
        state_arg = save_spy.call_args[0][0]
        assert state_arg['recent_thoughts'] == ['thought1']
        assert state_arg['thought_count'] == 10

    def test_build_prompt_with_all_context(self, agent_config, mock_bus, mock_inference):
        """_build_prompt includes all provided context sections."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        region._recent_thoughts = ['previous thought about math']
        bus_context = {
            'amygdala': 'valence=0.80, arousal=0.60 -- "warmly curious"',
            'conversation': 'chatting about topology',
            'temporal': 'evening, quiet',
            'social': None,
        }
        prompt = region._build_prompt(
            bus_context,
            hippocampus_context='memory about knot theory',
            journal_context='wrote about braids today',
        )

        assert 'warmly curious' in prompt
        assert 'chatting about topology' in prompt
        assert 'evening, quiet' in prompt
        assert 'memory about knot theory' in prompt
        assert 'wrote about braids today' in prompt
        assert 'previous thought about math' in prompt
        assert 'DO NOT repeat' in prompt

    def test_build_prompt_no_conversation(self, agent_config, mock_bus, mock_inference):
        """_build_prompt indicates alone when no conversation context."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        bus_context = {'amygdala': None, 'conversation': None, 'temporal': None, 'social': None}
        prompt = region._build_prompt(bus_context)

        assert 'alone with thoughts' in prompt
        assert 'emotional state: unknown' in prompt

    def test_build_prompt_no_recent_thoughts(self, agent_config, mock_bus, mock_inference):
        """_build_prompt without recent thoughts omits the dedup section."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        region._recent_thoughts = []
        bus_context = {'amygdala': 'neutral', 'conversation': None, 'temporal': None, 'social': None}
        prompt = region._build_prompt(bus_context)

        assert 'DO NOT repeat' not in prompt

    def test_parse_response_valid(self, agent_config, mock_bus, mock_inference):
        """_parse_response extracts thought_type, thought, and intensity."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        raw = json.dumps({'thought_type': 'curiosity', 'thought': 'interesting idea', 'intensity': 0.7})
        result = region._parse_response(raw)

        assert result is not None
        assert result['thought_type'] == 'curiosity'
        assert result['thought'] == 'interesting idea'
        assert result['intensity'] == 0.7

    def test_parse_response_invalid_thought_type_defaults(self, agent_config, mock_bus, mock_inference):
        """_parse_response should default invalid thought_type to reflection."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        raw = json.dumps({'thought_type': 'invalid_type', 'thought': 'something', 'intensity': 0.5})
        result = region._parse_response(raw)

        assert result is not None
        assert result['thought_type'] == 'reflection'

    def test_parse_response_missing_thought_returns_none(self, agent_config, mock_bus, mock_inference):
        """_parse_response returns None when thought field is missing."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        with patch('regions.prefrontal_cortex.parse_json_response', return_value={'thought_type': 'reflection'}):
            assert region._parse_response('{}') is None

    def test_parse_response_unparseable_returns_none(self, agent_config, mock_bus, mock_inference):
        """_parse_response returns None when JSON can't be parsed."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        with patch('regions.prefrontal_cortex.parse_json_response', return_value=None):
            assert region._parse_response('garbage') is None

    def test_parse_response_clamps_intensity(self, agent_config, mock_bus, mock_inference):
        """_parse_response clamps intensity to [0.0, 1.0]."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        raw = json.dumps({'thought_type': 'reflection', 'thought': 'test', 'intensity': 5.0})
        result = region._parse_response(raw)
        assert result['intensity'] == 1.0

        raw = json.dumps({'thought_type': 'reflection', 'thought': 'test', 'intensity': -2.0})
        result = region._parse_response(raw)
        assert result['intensity'] == 0.0

    def test_parse_response_bad_intensity_returns_none(self, agent_config, mock_bus, mock_inference):
        """_parse_response returns None when intensity can't be coerced to float."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        with patch('regions.prefrontal_cortex.parse_json_response',
                   return_value={'thought_type': 'reflection', 'thought': 'test', 'intensity': 'not_a_number'}):
            assert region._parse_response('{}') is None

    def test_extract_bus_context(self, agent_config, mock_bus, mock_inference):
        """_extract_bus_context extracts latest message per region type."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        messages = [
            {'region': 'amygdala', 'content': 'neutral', 'metadata': {'valence': 0.6, 'arousal': 0.4}},
            {'region': 'conversation_cortex', 'content': 'talking about math', 'metadata': {}},
            {'region': 'temporal_cortex', 'content': 'late evening', 'metadata': {}},
            {'region': 'social_cortex', 'content': 'no contacts', 'metadata': {}},
        ]
        ctx = region._extract_bus_context(messages)

        assert ctx['amygdala'] is not None
        assert 'valence=0.60' in ctx['amygdala']
        assert ctx['conversation'] == 'talking about math'
        assert ctx['temporal'] == 'late evening'
        assert ctx['social'] == 'no contacts'

    def test_extract_bus_context_empty(self, agent_config, mock_bus, mock_inference):
        """_extract_bus_context returns all None for empty messages."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        ctx = region._extract_bus_context([])

        assert all(v is None for v in ctx.values())

    def test_build_system_prompt_includes_operator_name(self, agent_config, mock_bus, mock_inference):
        """_build_system_prompt should include the operator name from config."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        prompt = region._build_system_prompt()

        assert 'TestOperator' in prompt
        assert 'social_impulse' in prompt

    async def test_write_thought_state_handles_oserror(self, agent_config, mock_bus, mock_inference):
        """_write_thought_state should log but not raise on OSError."""
        region = _make_pfc(agent_config, mock_bus, mock_inference)
        with patch('regions.prefrontal_cortex.save_json_atomic', side_effect=OSError('disk full')):
            # Should not raise
            await region._write_thought_state('reflection', 'test thought', 0.5)


class TestReadJournalTail:
    """Tests for the _read_journal_tail module-level function."""

    def test_returns_empty_when_file_missing(self):
        """Should return empty string when journal summary does not exist."""
        with patch('regions.prefrontal_cortex.JOURNAL_SUMMARY_PATH') as mock_path:
            mock_path.exists.return_value = False
            assert _read_journal_tail() == ''

    def test_returns_tail_lines(self):
        """Should return the last N lines of the journal summary."""
        content = '\n'.join(f'line {i}' for i in range(50))
        with patch('regions.prefrontal_cortex.JOURNAL_SUMMARY_PATH') as mock_path:
            mock_path.exists.return_value = True
            mock_path.read_text.return_value = content
            result = _read_journal_tail(n_lines=5)

        lines = result.strip().splitlines()
        assert len(lines) == 5
        assert lines[-1] == 'line 49'

    def test_handles_oserror(self):
        """Should return empty string and not raise on OSError."""
        with patch('regions.prefrontal_cortex.JOURNAL_SUMMARY_PATH') as mock_path:
            mock_path.exists.return_value = True
            mock_path.read_text.side_effect = OSError('permission denied')
            assert _read_journal_tail() == ''


@pytest.mark.django_db
class TestReadHippocampusContext:
    """Tests for the _read_hippocampus_context module-level function."""

    def test_returns_empty_when_no_region_state(self):
        """Should return empty string when hippocampus RegionState doesn't exist."""
        assert _read_hippocampus_context() == ''

    def test_returns_empty_when_no_memories(self):
        """Should return empty string when state has no memories list."""
        from apps.brain.models import RegionState
        RegionState.objects.create(region='hippocampus', state={'memories': []})
        assert _read_hippocampus_context() == ''

    def test_returns_joined_memories(self):
        """Should return pipe-separated memories truncated to max chars."""
        from apps.brain.models import RegionState
        RegionState.objects.create(region='hippocampus', state={
            'memories': ['memory about knot theory', 'memory about braids', 'memory about topology'],
        })
        result = _read_hippocampus_context()

        assert 'knot theory' in result
        assert '|' in result
