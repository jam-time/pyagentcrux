"""Tests for the ConversationCortex brain region."""
from __future__ import annotations

import json
import time
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from regions.conversation_cortex import ConversationCortex, VALID_TONES


def _make_conversation_cortex(
    agent_config: dict[str, Any],
    mock_bus: Any,
    mock_inference: AsyncMock,
    thresholds: dict[str, Any] | None = None,
) -> ConversationCortex:
    """Build a ConversationCortex with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['conversation_cortex'] = thresholds or {}
    return ConversationCortex(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)


def _fresh_context(
    text: str = 'Hello there',
    operator_message: str | None = None,
    is_sms: bool = True,
    channel: str = 'sms',
    timestamp: float | None = None,
) -> dict[str, Any]:
    """Build a conversation_context dict that looks like a real operator message."""
    return {
        'timestamp': timestamp or time.time(),
        'text': text,
        'operator_message': operator_message or text,
        'is_sms': is_sms,
        'channel': channel,
    }


@pytest.mark.django_db
class TestConversationCortex:

    async def test_conversation_state_tracking(self, agent_config, mock_bus, mock_inference):
        """With no context file, conversation_state should be 'absent'."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)

        with patch.object(region, '_read_context', return_value=None):
            result = await region._process([])

        assert result is not None
        assert result['metadata']['conversation_state'] == 'absent'

    async def test_active_threshold(self, agent_config, mock_bus, mock_inference):
        """Messages older than active_threshold should produce 'idle' state."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference, thresholds={
            'active_threshold': 300.0,
        })
        region._conversation_active = True
        region._last_topic = 'testing'
        region._last_tone = 'technical'

        old_context = {
            'timestamp': time.time() - 400,  # 400s ago, beyond 300s threshold
            'text': 'Hello',
            'is_sms': True,
            'channel': 'sms',
        }

        with patch.object(region, '_read_context', return_value=old_context), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            result = await region._process([])

        assert result is not None
        assert result['metadata']['conversation_state'] == 'idle'

    async def test_session_gap_detection(self, agent_config, mock_bus, mock_inference):
        """A large gap between messages should start a new session."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference, thresholds={
            'session_gap': 600.0,
            'active_threshold': 300.0,
        })
        now = time.time()
        region._conversation_active = True
        region._last_context_timestamp = now - 700  # 700s ago
        region._conversation_start = now - 1000
        region._messages_in_session = 5

        new_context = {
            'timestamp': now,
            'text': 'Hey!',
            'operator_message': 'Hey!',
            'is_sms': True,
            'channel': 'sms',
        }

        mock_inference.generate.return_value = json.dumps({
            'tone': 'casual',
            'topic': 'greeting',
            'intimacy': 0.3,
            'operator_valence': 0.4,
        })

        with patch.object(region, '_read_context', return_value=new_context), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            result = await region._process([])

        assert result is not None
        assert result['metadata']['conversation_state'] == 'active'
        # Session should have been reset
        assert region._messages_in_session == 1

    def test_threshold_config_loading(self, agent_config, mock_bus, mock_inference):
        """Thresholds from config should override defaults."""
        thresholds = {
            'active_threshold': 120.0,
            'session_gap': 300.0,
        }
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference, thresholds=thresholds)

        assert region._active_threshold == 120.0
        assert region._session_gap == 300.0

    # ── on_start: session restoration ────────────────────────────────

    async def test_on_start_restores_session_state(self, agent_config, mock_bus, mock_inference):
        """on_start should restore persisted session fields from saved state."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        saved = {
            'last_context_timestamp': 12345.0,
            'conversation_active': True,
            'conversation_start': 12000.0,
            'last_topic': 'music',
            'last_tone': 'playful',
            'messages_in_session': 7,
        }
        with patch.object(region, 'load_state', new_callable=AsyncMock, return_value=saved):
            await region.on_start()

        assert region._last_context_timestamp == 12345.0
        assert region._conversation_active is True
        assert region._conversation_start == 12000.0
        assert region._last_topic == 'music'
        assert region._last_tone == 'playful'
        assert region._messages_in_session == 7

    async def test_on_start_no_saved_state(self, agent_config, mock_bus, mock_inference):
        """on_start with empty state should keep defaults."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        with patch.object(region, 'load_state', new_callable=AsyncMock, return_value={}):
            await region.on_start()

        assert region._last_context_timestamp == 0.0
        assert region._conversation_active is False
        assert region._messages_in_session == 0

    # ── on_stop: session persistence ─────────────────────────────────

    async def test_on_stop_persists_session_state(self, agent_config, mock_bus, mock_inference):
        """on_stop should persist current session fields."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        region._last_context_timestamp = 999.0
        region._conversation_active = True
        region._last_topic = 'testing'
        region._last_tone = 'technical'
        region._messages_in_session = 3

        with patch.object(region, 'save_state', new_callable=AsyncMock) as mock_save:
            await region.on_stop()

        mock_save.assert_called_once()
        state = mock_save.call_args[0][0]
        assert state['last_context_timestamp'] == 999.0
        assert state['conversation_active'] is True
        assert state['last_topic'] == 'testing'
        assert state['messages_in_session'] == 3

    # ── _read_context edge cases ─────────────────────────────────────

    async def test_read_context_file_missing(self, agent_config, mock_bus, mock_inference, tmp_path):
        """Missing context file should return None."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        region._context_path = tmp_path / 'nonexistent.json'
        assert region._read_context() is None

    async def test_read_context_empty_file(self, agent_config, mock_bus, mock_inference, tmp_path):
        """Empty context file should return None."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        ctx_file = tmp_path / 'context.json'
        ctx_file.write_text('', encoding='utf-8')
        region._context_path = ctx_file
        assert region._read_context() is None

    async def test_read_context_malformed_json(self, agent_config, mock_bus, mock_inference, tmp_path):
        """Malformed JSON should return None (not raise)."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        ctx_file = tmp_path / 'context.json'
        ctx_file.write_text('{bad json', encoding='utf-8')
        region._context_path = ctx_file
        assert region._read_context() is None

    # ── Daemon injection detection ───────────────────────────────────

    @pytest.mark.parametrize('context,expected', [
        ({'text': 'FREE TIME SESSION begin', 'channel': 'sms', 'is_sms': True}, True),
        ({'text': 'hello', 'channel': 'daemon', 'is_sms': False}, True),
        ({'text': 'hello', 'channel': '', 'is_sms': False}, True),
        ({'text': 'hello', 'channel': 'sms', 'is_sms': True}, False),
        ({'text': 'hello', 'channel': 'console', 'is_sms': False}, False),
    ])
    def test_is_daemon_injection(self, agent_config, mock_bus, mock_inference, context, expected):
        """Daemon injections should be correctly detected."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        assert region._is_daemon_injection(context) is expected

    async def test_daemon_injection_returns_absent(self, agent_config, mock_bus, mock_inference):
        """Daemon injections should produce 'absent' state with daemon_injection flag."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        context = _fresh_context(text='FREE TIME SESSION begin')

        with patch.object(region, '_read_context', return_value=context):
            result = await region._process([])

        assert result['metadata']['conversation_state'] == 'absent'
        assert result['metadata']['daemon_injection'] is True
        assert region._conversation_active is False

    # ── Tone/topic analysis via inference ────────────────────────────

    async def test_tone_topic_analysis(self, agent_config, mock_bus, mock_inference):
        """Successful inference should produce tone/topic/intimacy in metadata."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        region._conversation_active = False
        region._last_context_timestamp = 0.0

        mock_inference.generate.return_value = json.dumps({
            'tone': 'intimate',
            'topic': 'missing each other',
            'intimacy': 0.85,
            'operator_valence': 0.2,
        })

        with patch.object(region, '_read_context', return_value=_fresh_context('I miss you so much rn')), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            result = await region._process([])

        assert result['metadata']['conversation_state'] == 'active'
        assert result['metadata']['tone'] == 'intimate'
        assert result['metadata']['topic'] == 'missing each other'
        assert result['metadata']['intimacy'] == 0.85
        assert result['metadata']['operator_valence'] == 0.2

    async def test_inference_failure_returns_active_with_error_flag(self, agent_config, mock_bus, mock_inference):
        """Failed inference should still report 'active' with inference_error flag."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        region._conversation_active = False
        region._last_context_timestamp = 0.0

        with patch.object(region, '_read_context', return_value=_fresh_context('hello')), \
             patch.object(region, '_call_inference', new_callable=AsyncMock, return_value=None):
            result = await region._process([])

        assert result['metadata']['conversation_state'] == 'active'
        assert result['metadata']['inference_error'] is True

    async def test_parse_failure_returns_active_with_parse_error(self, agent_config, mock_bus, mock_inference):
        """Unparseable inference response should report parse_error."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        region._conversation_active = False
        region._last_context_timestamp = 0.0

        mock_inference.generate.return_value = 'not valid json at all'

        with patch.object(region, '_read_context', return_value=_fresh_context('hello')), \
             patch.object(region, '_parse_response', return_value=None):
            result = await region._process([])

        assert result['metadata']['conversation_state'] == 'active'
        assert result['metadata']['parse_error'] is True

    # ── Intimacy scoring ─────────────────────────────────────────────

    @pytest.mark.parametrize('intimacy,valence,expected_min', [
        (0.0, 0.0, 0.3),     # baseline: 0.3 + 0 + 0
        (1.0, 0.0, 0.7),     # high intimacy: 0.3 + 0.4
        (0.0, 1.0, 0.5),     # high valence: 0.3 + 0.2
        (1.0, -1.0, 0.9),    # max: capped at 0.9
    ])
    def test_compute_escalation(self, agent_config, mock_bus, mock_inference, intimacy, valence, expected_min):
        """Escalation score should combine intimacy and valence, capped at 0.9."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        score = region._compute_escalation(intimacy, valence)
        assert score == pytest.approx(expected_min, abs=0.01)
        assert score <= 0.9

    # ── Content summary building ─────────────────────────────────────

    @pytest.mark.parametrize('state,expected_substring', [
        ('absent', 'No active conversation'),
        ('idle', 'idle'),
        ('active', 'Active conversation'),
    ])
    def test_build_content_summary(self, agent_config, mock_bus, mock_inference, state, expected_substring):
        """Content summary should vary by conversation state."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        result = region._build_content_summary(state, 'casual', 'testing', 0.3)
        assert expected_substring in result

    # ── Unchanged context (same timestamp) ───────────────────────────

    async def test_unchanged_context_returns_active_unchanged(self, agent_config, mock_bus, mock_inference):
        """Same timestamp as last tick should return 'active' with unchanged=True."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        ts = time.time()
        region._conversation_active = True
        region._last_context_timestamp = ts
        region._last_tone = 'casual'
        region._last_topic = 'chitchat'

        context = _fresh_context(timestamp=ts)

        with patch.object(region, '_read_context', return_value=context):
            result = await region._process([])

        assert result['metadata']['conversation_state'] == 'active'
        assert result['metadata']['unchanged'] is True

    # ── Empty operator message ───────────────────────────────────────

    async def test_empty_operator_message(self, agent_config, mock_bus, mock_inference):
        """Empty operator_message should return active with no inference call."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        region._conversation_active = False
        region._last_context_timestamp = 0.0

        context = _fresh_context(text='', operator_message='')

        with patch.object(region, '_read_context', return_value=context):
            result = await region._process([])

        assert result['metadata']['conversation_state'] == 'active'
        assert 'empty message' in result['content'].lower()
        # Inference should not be called for empty messages
        mock_inference.generate.assert_not_called()

    # ── Multiple messages increment session counter ──────────────────

    async def test_multiple_messages_increment_session_counter(self, agent_config, mock_bus, mock_inference):
        """Each new message should increment messages_in_session."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        region._conversation_active = True
        region._conversation_start = time.time() - 60
        region._messages_in_session = 3

        now = time.time()
        region._last_context_timestamp = now - 5  # recent but different

        mock_inference.generate.return_value = json.dumps({
            'tone': 'casual',
            'topic': 'testing',
            'intimacy': 0.2,
            'operator_valence': 0.1,
        })

        context = _fresh_context(timestamp=now)

        with patch.object(region, '_read_context', return_value=context), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            result = await region._process([])

        assert region._messages_in_session == 4
        assert result['metadata']['messages_in_session'] == 4

    # ── _parse_response edge cases ───────────────────────────────────

    def test_parse_response_valid(self, agent_config, mock_bus, mock_inference):
        """Valid JSON response should parse correctly."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        raw = json.dumps({
            'tone': 'playful',
            'topic': 'jokes',
            'intimacy': 0.4,
            'operator_valence': 0.6,
        })
        result = region._parse_response(raw)
        assert result is not None
        assert result['tone'] == 'playful'
        assert result['topic'] == 'jokes'
        assert result['intimacy'] == pytest.approx(0.4)
        assert result['operator_valence'] == pytest.approx(0.6)

    def test_parse_response_invalid_tone_defaults_to_casual(self, agent_config, mock_bus, mock_inference):
        """Unknown tone should fall back to 'casual'."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        raw = json.dumps({
            'tone': 'zany',
            'topic': 'test',
            'intimacy': 0.2,
            'operator_valence': 0.0,
        })
        result = region._parse_response(raw)
        assert result is not None
        assert result['tone'] == 'casual'

    def test_parse_response_clamps_intimacy(self, agent_config, mock_bus, mock_inference):
        """Intimacy should be clamped to [0.0, 1.0]."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        raw = json.dumps({
            'tone': 'casual',
            'topic': 'test',
            'intimacy': 5.0,
            'operator_valence': -3.0,
        })
        result = region._parse_response(raw)
        assert result is not None
        assert result['intimacy'] == 1.0
        assert result['operator_valence'] == -1.0

    def test_parse_response_unparseable_returns_none(self, agent_config, mock_bus, mock_inference):
        """Totally broken response should return None."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        assert region._parse_response('absolutely not json') is None

    def test_parse_response_non_numeric_values_returns_none(self, agent_config, mock_bus, mock_inference):
        """Non-numeric intimacy/valence should return None (ValueError path)."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)
        raw = json.dumps({
            'tone': 'casual',
            'topic': 'test',
            'intimacy': 'not_a_number',
            'operator_valence': 'also_bad',
        })
        result = region._parse_response(raw)
        assert result is None

    # ── Idle transition with was_active logging ──────────────────────

    async def test_active_to_idle_transition_persists_state(self, agent_config, mock_bus, mock_inference):
        """Going from active to idle should persist session state."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference, thresholds={
            'active_threshold': 100.0,
        })
        region._conversation_active = True
        region._messages_in_session = 5
        region._last_topic = 'coding'
        region._last_tone = 'technical'

        old_context = _fresh_context(timestamp=time.time() - 200)

        with patch.object(region, '_read_context', return_value=old_context), \
             patch.object(region, 'save_state', new_callable=AsyncMock) as mock_save:
            result = await region._process([])

        assert result['metadata']['conversation_state'] == 'idle'
        assert region._conversation_active is False
        mock_save.assert_called_once()
