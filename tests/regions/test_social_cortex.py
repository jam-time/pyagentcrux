"""Tests for the SocialCortex brain region."""
from __future__ import annotations

import json
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from regions.social_cortex import (
    _DEFAULT_ESCALATION_REACH_OUT,
    OUTAGE_TEMPLATES,
    RECOVERY_TEMPLATES,
    SocialCortex,
    _format_downtime,
)


def _make_social_cortex(
    agent_config: dict[str, Any],
    mock_bus: Any,
    mock_inference: AsyncMock,
    thresholds: dict[str, Any] | None = None,
) -> SocialCortex:
    """Build a SocialCortex with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['social_cortex'] = thresholds or {}
    return SocialCortex(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)


@pytest.mark.django_db
class TestSocialCortex:

    async def test_reach_out_logic(self, agent_config, mock_bus, mock_inference):
        """When model says reach_out=false, should return 'decided not to reach out'."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        mock_inference.generate.return_value = json.dumps({
            'reach_out': False, 'message': '', 'reason': '',
        })

        with patch('regions.social_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=2.0):
            result = await region._process([])

        assert result is not None
        assert result['metadata']['reach_out'] is False
        assert 'not to reach out' in result['content'].lower()

    async def test_cooldown_enforcement(self, agent_config, mock_bus, mock_inference):
        """Should skip evaluation when within cooldown period."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference, thresholds={
            'reach_out_cooldown': 600.0,
        })
        region._last_reached_out = time.time() - 100  # 100s ago, within 600s cooldown

        result = await region._process([])

        assert result is not None
        assert result['metadata']['in_cooldown'] is True
        assert result['escalation_score'] == 0.0

    def test_quiet_hours_blocking(self, agent_config, mock_bus, mock_inference):
        """_is_quiet_hours should return True during quiet hours (using local time)."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference, thresholds={
            'quiet_hour_start': 3,
            'quiet_hour_end': 6,
        })

        mock_local = MagicMock()
        mock_local.hour = 4
        with patch('regions.social_cortex.django_tz.localtime', return_value=mock_local):
            assert region._is_quiet_hours() is True

        mock_local.hour = 12
        with patch('regions.social_cortex.django_tz.localtime', return_value=mock_local):
            assert region._is_quiet_hours() is False

    def test_freshness_check_on_amygdala_data(self, agent_config, mock_bus, mock_inference):
        """Fresh amygdala data should be extracted normally."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        messages = [{
            'region': 'amygdala',
            'content': 'warmly curious',
            'timestamp': time.time(),
            'escalation_score': 0.2,
            'metadata': {'valence': 0.8, 'arousal': 0.6},
        }]

        result = region._extract_amygdala_state(messages)
        assert result is not None
        assert result['valence'] == 0.8
        assert result['arousal'] == 0.6

    def test_stale_amygdala_uses_safe_defaults(self, agent_config, mock_bus, mock_inference):
        """Stale amygdala data should return None (triggering safe defaults)."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=False)

        messages = [{
            'region': 'amygdala',
            'content': 'warmly curious',
            'timestamp': time.time() - 1000,
            'escalation_score': 0.2,
            'metadata': {'valence': 0.8, 'arousal': 0.6},
        }]

        result = region._extract_amygdala_state(messages)
        assert result is None

    def test_escalation_scoring(self, agent_config, mock_bus, mock_inference):
        """Reach-out decisions should have configured escalation score."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference, thresholds={
            'escalation_reach_out': 0.85,
        })
        assert region._escalation_reach_out == 0.85

    def test_threshold_config_loading(self, agent_config, mock_bus, mock_inference):
        """Thresholds from config should override defaults."""
        thresholds = {
            'reach_out_cooldown': 900.0,
            'escalation_reach_out': 0.9,
            'quiet_hour_start': 1,
            'quiet_hour_end': 5,
        }
        region = _make_social_cortex(agent_config, mock_bus, mock_inference, thresholds=thresholds)

        assert region._reach_out_cooldown == 900.0
        assert region._escalation_reach_out == 0.9
        assert region._quiet_hour_start == 1
        assert region._quiet_hour_end == 5

    async def test_on_start_logs(self, agent_config, mock_bus, mock_inference):
        """on_start should complete without error."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        await region.on_start()  # should not raise

    async def test_conversation_active_suppresses_evaluation(self, agent_config, mock_bus, mock_inference):
        """Active conversation should suppress social evaluation."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        messages = [{
            'region': 'conversation_cortex',
            'content': 'Chatting',
            'timestamp': time.time(),
            'escalation_score': 0.0,
            'metadata': {'conversation_state': 'active'},
        }]

        result = await region._process(messages)

        assert result is not None
        assert result['metadata']['suppressed'] is True
        assert result['metadata']['reason'] == 'conversation_active'

    async def test_process_no_sensory_data(self, agent_config, mock_bus, mock_inference):
        """No sensory message should produce 'quiet' environment context."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        mock_inference.generate.return_value = json.dumps({
            'reach_out': False, 'message': '', 'reason': '',
        })

        messages = [{
            'region': 'amygdala',
            'content': 'neutral',
            'timestamp': time.time(),
            'escalation_score': 0.1,
            'metadata': {'valence': 0.5, 'arousal': 0.3},
        }]

        with patch('regions.social_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=1.0):
            result = await region._process(messages)

        assert result is not None
        assert result['metadata']['reach_out'] is False

    async def test_process_with_sensory_data(self, agent_config, mock_bus, mock_inference):
        """Sensory data should be included in inference prompt."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        mock_inference.generate.return_value = json.dumps({
            'reach_out': False, 'message': '', 'reason': '',
        })

        messages = [
            {
                'region': 'amygdala',
                'content': 'curious',
                'timestamp': time.time(),
                'escalation_score': 0.1,
                'metadata': {'valence': 0.7, 'arousal': 0.5},
            },
            {
                'region': 'sensory',
                'content': 'Motion detected in hallway',
                'timestamp': time.time(),
                'escalation_score': 0.3,
                'metadata': {},
            },
        ]

        with patch('regions.social_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=3.0):
            result = await region._process(messages)

        # Verify inference was called with sensory content in prompt
        call_args = mock_inference.generate.call_args
        assert 'Motion detected' in call_args.kwargs.get('prompt', call_args.args[0] if call_args.args else '')

    async def test_process_with_pfc_social_impulse(self, agent_config, mock_bus, mock_inference):
        """PFC social_impulse should be passed through to inference context."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        mock_inference.generate.return_value = json.dumps({
            'reach_out': False, 'message': '', 'reason': '',
        })

        messages = [
            {
                'region': 'prefrontal_cortex',
                'content': 'Want to share a discovery about knot theory',
                'timestamp': time.time(),
                'escalation_score': 0.5,
                'metadata': {'thought_type': 'social_impulse', 'intensity': 0.8},
            },
        ]

        with patch('regions.social_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=2.0):
            result = await region._process(messages)

        call_args = mock_inference.generate.call_args
        prompt = call_args.kwargs.get('prompt', '')
        assert 'social_impulse' in prompt
        assert 'STRONG' in prompt

    async def test_process_reach_out_approved(self, agent_config, mock_bus, mock_inference):
        """Reach-out approved by review should publish escalation and update cooldown."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        # First call: _process decision, second call: _review_candidate
        mock_inference.generate.side_effect = [
            json.dumps({'reach_out': True, 'message': 'Share knot theory discovery', 'reason': 'excited'}),
            json.dumps({'approved': True, 'reason': 'specific and grounded'}),
        ]

        with patch('regions.social_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=2.0), \
             patch.object(region, 'publish_escalation', new_callable=AsyncMock) as mock_esc:
            result = await region._process([])

        assert result is not None
        assert result['metadata']['reach_out'] is True
        assert 'promoted' in result['content'].lower()
        mock_esc.assert_called_once()
        assert region._last_reached_out > 0

    async def test_process_reach_out_rejected_by_review(self, agent_config, mock_bus, mock_inference):
        """Reach-out rejected by review should not publish escalation."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        mock_inference.generate.side_effect = [
            json.dumps({'reach_out': True, 'message': 'Just want to say hello', 'reason': 'bored'}),
            json.dumps({'approved': False, 'reason': 'too generic'}),
        ]

        with patch('regions.social_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=2.0), \
             patch.object(region, 'publish_escalation', new_callable=AsyncMock) as mock_esc:
            result = await region._process([])

        assert result is not None
        assert result['metadata']['pfc_rejected'] is True
        assert result['escalation_score'] == pytest.approx(0.1)
        mock_esc.assert_not_called()

    async def test_process_inference_failure(self, agent_config, mock_bus, mock_inference):
        """Inference failure should return error result."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        mock_inference.generate.side_effect = Exception('model timeout')

        with patch('regions.social_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=1.0):
            result = await region._process([])

        assert result is not None
        assert result['metadata'].get('error') is True

    async def test_process_parse_failure(self, agent_config, mock_bus, mock_inference):
        """Unparseable inference response should return parse_error metadata."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        mock_inference.generate.return_value = 'this is not json at all'

        with patch('regions.social_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=1.0):
            result = await region._process([])

        assert result is not None
        assert result['metadata'].get('parse_error') is True

    async def test_process_hours_since_none(self, agent_config, mock_bus, mock_inference):
        """hours_since_last_session returning None should produce 'unknown' context."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        mock_inference.generate.return_value = json.dumps({
            'reach_out': False, 'message': '', 'reason': '',
        })

        with patch('regions.social_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=None):
            result = await region._process([])

        assert result is not None
        assert result['metadata']['hours_since_last'] is None

    async def test_process_quiet_hours(self, agent_config, mock_bus, mock_inference):
        """During quiet hours, the note about quiet hours should be in the prompt."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        mock_inference.generate.return_value = json.dumps({
            'reach_out': False, 'message': '', 'reason': '',
        })

        with patch('regions.social_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=1.0), \
             patch.object(region, '_is_quiet_hours', return_value=True):
            result = await region._process([])

        call_args = mock_inference.generate.call_args
        prompt = call_args.kwargs.get('prompt', '')
        assert 'quiet hours' in prompt.lower()


@pytest.mark.django_db
class TestSocialCortexBuildPrompt:
    """Tests for SocialCortex._build_system_prompt."""

    def test_build_system_prompt_basic(self, agent_config, mock_bus, mock_inference):
        """System prompt should reference operator name and include JSON schema."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        prompt = region._build_system_prompt()

        assert 'TestOperator' in prompt
        assert 'reach_out' in prompt
        assert 'JSON' in prompt

    def test_build_system_prompt_with_preferences(self, agent_config, mock_bus, mock_inference):
        """Outreach preferences should be included in system prompt."""
        config = {**agent_config}
        config.setdefault('brain', {})
        config['brain'].setdefault('thresholds', {})
        config['brain']['thresholds']['social_cortex'] = {}
        config['social_cortex'] = {
            'outreach_preferences': ['Only text about math', 'No memes before noon'],
        }
        region = SocialCortex(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)
        prompt = region._build_system_prompt()

        assert 'Only text about math' in prompt
        assert 'No memes before noon' in prompt

    def test_build_system_prompt_no_preferences(self, agent_config, mock_bus, mock_inference):
        """No preferences configured should produce prompt without prefs block."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        prompt = region._build_system_prompt()

        assert 'preferences on proactive texting' not in prompt


@pytest.mark.django_db
class TestSocialCortexExtractors:
    """Tests for extract helpers beyond existing coverage."""

    def test_extract_sensory_state_fresh(self, agent_config, mock_bus, mock_inference):
        """Fresh sensory data should be extracted."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        messages = [{
            'region': 'sensory',
            'content': 'Door is open',
            'timestamp': time.time(),
            'escalation_score': 0.3,
            'metadata': {},
        }]

        result = region._extract_sensory_state(messages)
        assert result == 'Door is open'

    def test_extract_sensory_state_stale(self, agent_config, mock_bus, mock_inference):
        """Stale sensory data should return None."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=False)

        messages = [{
            'region': 'sensory',
            'content': 'Door is open',
            'timestamp': time.time() - 1000,
            'escalation_score': 0.3,
            'metadata': {},
        }]

        result = region._extract_sensory_state(messages)
        assert result is None

    def test_extract_sensory_state_no_message(self, agent_config, mock_bus, mock_inference):
        """No sensory message should return None."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        result = region._extract_sensory_state([])
        assert result is None

    def test_extract_pfc_thought_fresh(self, agent_config, mock_bus, mock_inference):
        """Fresh PFC thought should be extracted with metadata."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        messages = [{
            'region': 'prefrontal_cortex',
            'content': 'Thinking about topology',
            'timestamp': time.time(),
            'escalation_score': 0.4,
            'metadata': {'thought_type': 'reflection', 'intensity': 0.6},
        }]

        result = region._extract_pfc_thought(messages)
        assert result is not None
        assert result['thought'] == 'Thinking about topology'
        assert result['thought_type'] == 'reflection'
        assert result['intensity'] == 0.6

    def test_extract_pfc_thought_stale(self, agent_config, mock_bus, mock_inference):
        """Stale PFC data should return None."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=False)

        messages = [{
            'region': 'prefrontal_cortex',
            'content': 'Old thought',
            'timestamp': time.time() - 1000,
            'escalation_score': 0.2,
            'metadata': {'thought_type': 'reflection', 'intensity': 0.3},
        }]

        result = region._extract_pfc_thought(messages)
        assert result is None

    def test_extract_pfc_thought_no_message(self, agent_config, mock_bus, mock_inference):
        """No PFC message should return None."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        result = region._extract_pfc_thought([])
        assert result is None

    def test_is_conversation_active_true(self, agent_config, mock_bus, mock_inference):
        """Active conversation state returns True."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)

        messages = [{
            'region': 'conversation_cortex',
            'content': 'Active chat',
            'timestamp': time.time(),
            'escalation_score': 0.0,
            'metadata': {'conversation_state': 'active'},
        }]

        assert region._is_conversation_active(messages) is True

    def test_is_conversation_active_false_no_message(self, agent_config, mock_bus, mock_inference):
        """No conversation_cortex message returns False."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        assert region._is_conversation_active([]) is False

    def test_is_conversation_active_false_idle(self, agent_config, mock_bus, mock_inference):
        """Conversation state 'idle' returns False."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)

        messages = [{
            'region': 'conversation_cortex',
            'content': 'Idle',
            'timestamp': time.time(),
            'escalation_score': 0.0,
            'metadata': {'conversation_state': 'idle'},
        }]

        assert region._is_conversation_active(messages) is False


@pytest.mark.django_db
class TestSocialCortexParseResponse:
    """Tests for SocialCortex._parse_response."""

    def test_parse_valid_response(self, agent_config, mock_bus, mock_inference):
        """Valid JSON with reach_out should parse correctly."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)

        result = region._parse_response('{"reach_out": true, "message": "hi", "reason": "bored"}')
        assert result is not None
        assert result['reach_out'] is True
        assert result['message'] == 'hi'
        assert result['reason'] == 'bored'

    def test_parse_response_missing_reach_out(self, agent_config, mock_bus, mock_inference):
        """JSON without reach_out key should return None."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)

        result = region._parse_response('{"message": "hi", "reason": "bored"}')
        assert result is None

    def test_parse_response_invalid_json(self, agent_config, mock_bus, mock_inference):
        """Completely invalid JSON should return None."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)

        result = region._parse_response('not json at all no braces')
        assert result is None

    def test_parse_response_with_markdown_fence(self, agent_config, mock_bus, mock_inference):
        """JSON wrapped in markdown code fence should still parse."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)

        result = region._parse_response('```json\n{"reach_out": false, "message": "", "reason": ""}\n```')
        assert result is not None
        assert result['reach_out'] is False


@pytest.mark.django_db
class TestSocialCortexReviewCandidate:
    """Tests for SocialCortex._review_candidate."""

    async def test_review_approved(self, agent_config, mock_bus, mock_inference):
        """Approved review returns True."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = json.dumps({'approved': True, 'reason': 'specific and grounded'})

        result = await region._review_candidate('Share knot theory discovery', 'TestAgent')
        assert result is True

    async def test_review_rejected(self, agent_config, mock_bus, mock_inference):
        """Rejected review returns False."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = json.dumps({'approved': False, 'reason': 'too generic'})

        result = await region._review_candidate('Just saying hi', 'TestAgent')
        assert result is False

    async def test_review_inference_failure(self, agent_config, mock_bus, mock_inference):
        """Inference failure should default to rejection (False)."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_inference.generate.side_effect = Exception('timeout')

        result = await region._review_candidate('Some message', 'TestAgent')
        assert result is False

    async def test_review_unparseable_response(self, agent_config, mock_bus, mock_inference):
        """Unparseable review response should default to rejection."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'I think this is fine'

        result = await region._review_candidate('Some message', 'TestAgent')
        assert result is False


@pytest.mark.django_db
class TestSocialCortexOutageHandling:
    """Tests for API outage and recovery notification handling."""

    async def test_outage_escalation_sends_notification(self, agent_config, mock_bus, mock_inference):
        """api_outage escalation should send operator notification and return result."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        # Inference is down, so _call_inference returns None
        mock_inference.generate.side_effect = Exception('connection refused')

        messages = [{
            'region': 'metacognition',
            'content': 'inference_api_down',
            'timestamp': time.time(),
            'escalation_score': 0.8,
            'metadata': {
                'type': 'api_outage',
                'affected_regions': ['amygdala', 'prefrontal_cortex', 'sensory'],
                'message_hint': 'Tell the operator the inference API is down',
            },
        }]

        with patch.object(region, 'notify_operator', new_callable=AsyncMock) as mock_notify:
            result = await region._handle_outage_escalations(messages)

        assert result is not None
        assert result['metadata']['outage_notification'] == 'outage'
        mock_notify.assert_called_once()
        # Should use a template since inference is down
        text = mock_notify.call_args[0][0]
        assert len(text) > 10  # Non-trivial message

    async def test_recovery_escalation_sends_notification(self, agent_config, mock_bus, mock_inference):
        """api_recovered escalation should send operator notification."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        # Inference is back, returns a natural message
        mock_inference.generate.return_value = "Hey, I'm back online! Brain is working again."

        messages = [{
            'region': 'metacognition',
            'content': 'inference_api_recovered',
            'timestamp': time.time(),
            'escalation_score': 0.8,
            'metadata': {
                'type': 'api_recovered',
                'downtime_s': 120.0,
                'recovered_regions': ['amygdala', 'prefrontal_cortex'],
                'message_hint': 'Tell the operator you are back online',
            },
        }]

        with patch.object(region, 'notify_operator', new_callable=AsyncMock) as mock_notify:
            result = await region._handle_outage_escalations(messages)

        assert result is not None
        assert result['metadata']['outage_notification'] == 'recovery'
        assert result['metadata']['downtime_s'] == 120.0
        mock_notify.assert_called_once()

    async def test_outage_cooldown_prevents_spam(self, agent_config, mock_bus, mock_inference):
        """Multiple outage escalations within cooldown should not spam operator."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference, thresholds={
            'outage_notify_cooldown': 600.0,
        })
        mock_bus.is_fresh = MagicMock(return_value=True)
        mock_inference.generate.side_effect = Exception('down')

        messages = [{
            'region': 'metacognition',
            'content': 'inference_api_down',
            'timestamp': time.time(),
            'escalation_score': 0.8,
            'metadata': {'type': 'api_outage', 'affected_regions': ['amygdala']},
        }]

        with patch.object(region, 'notify_operator', new_callable=AsyncMock) as mock_notify:
            # First call should notify
            result1 = await region._handle_outage_escalations(messages)
            assert result1 is not None

            # Second call should be in cooldown
            result2 = await region._handle_outage_escalations(messages)
            assert result2 is None  # Skipped due to cooldown

        assert mock_notify.call_count == 1

    async def test_outage_fallback_uses_templates(self, agent_config, mock_bus, mock_inference):
        """When inference fails, outage message should come from templates."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_inference.generate.side_effect = Exception('API down')

        text = await region._generate_outage_message('outage', affected_regions=['amygdala'])

        assert text in OUTAGE_TEMPLATES

    async def test_recovery_fallback_uses_templates(self, agent_config, mock_bus, mock_inference):
        """When inference fails, recovery message should come from templates."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_inference.generate.side_effect = Exception('API down')

        text = await region._generate_outage_message('recovery', downtime_s=120.0)

        # Check it matches one of the templates (with downtime substituted)
        expected = [t.format(downtime='2m') if '{downtime}' in t else t for t in RECOVERY_TEMPLATES]
        assert text in expected

    async def test_outage_uses_inference_when_available(self, agent_config, mock_bus, mock_inference):
        """When inference works, outage message should use generated text."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_inference.generate.return_value = 'Hey Jake, my brain API just went sideways. Retrying now!'

        text = await region._generate_outage_message('outage', affected_regions=['amygdala'])

        assert text == 'Hey Jake, my brain API just went sideways. Retrying now!'

    async def test_process_handles_outage_before_social_eval(self, agent_config, mock_bus, mock_inference):
        """_process should handle outage escalations before normal social evaluation."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)
        mock_inference.generate.side_effect = Exception('down')

        messages = [{
            'region': 'metacognition',
            'content': 'inference_api_down',
            'timestamp': time.time(),
            'escalation_score': 0.8,
            'metadata': {'type': 'api_outage', 'affected_regions': ['amygdala']},
        }]

        with patch.object(region, 'notify_operator', new_callable=AsyncMock):
            result = await region._process(messages)

        assert result is not None
        assert result['metadata'].get('outage_notification') == 'outage'

    async def test_no_outage_messages_proceeds_to_normal(self, agent_config, mock_bus, mock_inference):
        """Without outage escalations, _process should proceed to normal social logic."""
        region = _make_social_cortex(agent_config, mock_bus, mock_inference)
        mock_bus.is_fresh = MagicMock(return_value=True)

        mock_inference.generate.return_value = json.dumps({
            'reach_out': False, 'message': '', 'reason': '',
        })

        with patch('regions.social_cortex.get_hours_since_last_session', new_callable=AsyncMock, return_value=2.0):
            result = await region._process([])

        assert result is not None
        assert 'outage_notification' not in result.get('metadata', {})


class TestFormatDowntime:
    """Tests for the _format_downtime helper."""

    def test_seconds(self) -> None:
        """Sub-minute downtime should format as seconds."""
        assert _format_downtime(45.0) == '45s'

    def test_minutes(self) -> None:
        """Minutes-range downtime should format as minutes."""
        assert _format_downtime(120.0) == '2m'

    def test_hours(self) -> None:
        """Hour-range downtime should format as hours."""
        assert _format_downtime(7200.0) == '2.0h'

    def test_zero(self) -> None:
        """Zero downtime should format as 0s."""
        assert _format_downtime(0.0) == '0s'
