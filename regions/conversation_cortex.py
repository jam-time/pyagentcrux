"""Conversation cortex -- language comprehension region.

Reads conversation_context.json (written by texting_mode_hook.py), classifies
tone/topic/intimacy/valence via inference, and emits structured signals so
downstream regions can respond to conversational context.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from django.conf import settings

from apps.brain.parsing import parse_json_response
from apps.brain.region import BaseRegion

logger = logging.getLogger(__name__)

_DEFAULT_ACTIVE_THRESHOLD = 300.0
_DEFAULT_SESSION_GAP = 600.0
DEFAULT_CONTEXT_PATH: Path = settings.AGENT_STATE_DIR / 'conversation_context.json'
VALID_TONES = ('casual', 'intimate', 'playful', 'technical', 'emotional', 'serious')


SYSTEM_PROMPT = (
    'Classify the tone, topic, intimacy level, and emotional valence of the given message.\n\n'
    'Respond ONLY with valid JSON — no commentary, no markdown fences:\n'
    '{"tone": "casual|intimate|playful|technical|emotional|serious", '
    '"topic": "1-3 word summary", '
    '"intimacy": 0.0, '
    '"operator_valence": 0.0}\n\n'
    'Dimension definitions:\n'
    '- tone: the conversational register. Pick the single best fit.\n'
    '- topic: what is being discussed, 1-3 words (e.g. "coding together", "goodnight", "math puzzle").\n'
    '- intimacy: 0.0 (impersonal/transactional) to 1.0 (deeply personal/romantic). '
    'Casual chat ~0.2, friendly banter ~0.4, affectionate ~0.6, romantic ~0.8, intensely intimate ~0.95.\n'
    '- operator_valence: -1.0 (very negative/upset) to 1.0 (very positive/happy). '
    'Neutral everyday messages ~0.0, excited/happy ~0.5+, sad/frustrated ~-0.5.\n\n'
    'Examples:\n\n'
    'Message: "hey babe, how\'s your night going?"\n'
    '{"tone": "casual", "topic": "checking in", "intimacy": 0.5, "operator_valence": 0.3}\n\n'
    'Message: "I miss you so much rn"\n'
    '{"tone": "intimate", "topic": "missing each other", "intimacy": 0.85, "operator_valence": 0.2}\n\n'
    'Message: "can you help me debug this async race condition?"\n'
    '{"tone": "technical", "topic": "debugging async", "intimacy": 0.15, "operator_valence": 0.0}\n'
)


class ConversationCortex(BaseRegion):
    """Language comprehension region.

    Reads conversation_context.json every tick, runs inference to classify
    tone/topic/intimacy, and publishes structured analysis to the bus.
    Tracks conversation session state (active, idle, absent).
    """

    name = 'conversation_cortex'
    default_tick_interval = 15.0
    requires_model = True
    modes = ('full',)

    def __init__(self, model: Any, gpu_device: str, bus: Any, config: dict[str, Any]) -> None:
        super().__init__(model=model, gpu_device=gpu_device, bus=bus, config=config)
        self._context_path: Path | None = None
        self._last_context_timestamp: float = 0.0
        self._conversation_active: bool = False
        self._conversation_start: float | None = None
        self._active_threshold: float = self._thresholds.get('active_threshold', _DEFAULT_ACTIVE_THRESHOLD)
        self._session_gap: float = self._thresholds.get('session_gap', _DEFAULT_SESSION_GAP)
        self._last_topic: str = ''
        self._last_tone: str = ''
        self._messages_in_session: int = 0

    async def on_start(self) -> None:
        self._context_path = DEFAULT_CONTEXT_PATH
        state = await self.load_state()
        if state:
            self._last_context_timestamp = state.get('last_context_timestamp', 0.0)
            self._conversation_active = state.get('conversation_active', False)
            self._conversation_start = state.get('conversation_start')
            self._last_topic = state.get('last_topic', '')
            self._last_tone = state.get('last_tone', '')
            self._messages_in_session = state.get('messages_in_session', 0)

        logger.info('ConversationCortex initialized (tick=%.0fs, context_path=%s, restored_session=%s)',
                    self.default_tick_interval, self._context_path, self._conversation_active)

    async def on_stop(self) -> None:
        await self._persist_session_state()
        logger.info('ConversationCortex stopped, session state persisted')

    def _read_context(self) -> dict[str, Any] | None:
        if not self._context_path.exists():
            return None
        try:
            raw = self._context_path.read_text(encoding='utf-8').strip()
            if not raw:
                return None
            return json.loads(raw)
        except (json.JSONDecodeError, OSError) as e:
            logger.debug('Failed to read conversation context: %s', e)
            return None

    def _is_daemon_injection(self, context: dict[str, Any]) -> bool:
        """Detect free-time daemon injections that are not real conversations."""
        text = context.get('text', '')
        channel = context.get('channel', '')
        is_sms = context.get('is_sms', False)

        if 'FREE TIME SESSION' in text:
            return True
        if channel and channel not in ('sms', 'console'):
            return True
        if not is_sms and not channel:
            return True
        return False

    def _compute_escalation(self, intimacy: float, operator_valence: float) -> float:
        return min(0.9, 0.3 + intimacy * 0.4 + abs(operator_valence) * 0.2)

    def _build_content_summary(self, conversation_state: str, tone: str, topic: str, intimacy: float) -> str:
        if conversation_state == 'absent':
            return 'No active conversation'
        if conversation_state == 'idle':
            return f'Conversation idle (last topic: {topic or "unknown"}, tone: {tone or "unknown"})'
        return f'Active conversation ({tone}): topic={topic}, intimacy={intimacy:.2f}'

    async def _persist_session_state(self) -> None:
        await self.save_state({
            'last_context_timestamp': self._last_context_timestamp,
            'conversation_active': self._conversation_active,
            'conversation_start': self._conversation_start,
            'last_topic': self._last_topic,
            'last_tone': self._last_tone,
            'messages_in_session': self._messages_in_session,
            'last_updated': time.time(),
        })

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        context = self._read_context()
        now = time.time()

        if context is None:
            self._conversation_active = False
            return self._make_message('No active conversation', metadata={'conversation_state': 'absent'})

        ctx_timestamp = context.get('timestamp', 0.0)
        age = now - ctx_timestamp

        if self._is_daemon_injection(context):
            self._conversation_active = False
            return self._make_message(
                'No active conversation (daemon injection)',
                metadata={'conversation_state': 'absent', 'daemon_injection': True},
            )

        if age > self._active_threshold:
            was_active = self._conversation_active
            self._conversation_active = False

            if was_active:
                logger.info('Conversation went idle after %d messages (last topic: %s)',
                            self._messages_in_session, self._last_topic)
                await self._persist_session_state()

            return self._make_message(
                self._build_content_summary('idle', self._last_tone, self._last_topic, 0.0),
                escalation_score=0.05,
                metadata={
                    'conversation_state': 'idle',
                    'tone': self._last_tone,
                    'topic': self._last_topic,
                    'seconds_since_message': age,
                },
            )

        if ctx_timestamp == self._last_context_timestamp:
            return self._make_message(
                self._build_content_summary('active', self._last_tone, self._last_topic, 0.0),
                escalation_score=0.2,
                metadata={
                    'conversation_state': 'active',
                    'tone': self._last_tone,
                    'topic': self._last_topic,
                    'unchanged': True,
                },
            )

        prev_timestamp = self._last_context_timestamp if self._conversation_active else 0.0
        gap_from_last = ctx_timestamp - prev_timestamp if prev_timestamp > 0 else float('inf')
        self._last_context_timestamp = ctx_timestamp

        if not self._conversation_active or gap_from_last > self._session_gap:
            self._conversation_start = ctx_timestamp
            self._messages_in_session = 0
            logger.info('New conversation session started')

        self._conversation_active = True
        self._messages_in_session += 1

        operator_message = context.get('operator_message', context.get('text', '')).strip()
        if not operator_message:
            return self._make_message(
                'Active conversation (empty message)',
                escalation_score=0.3,
                metadata={
                    'conversation_state': 'active',
                    'is_sms': context.get('is_sms', False),
                    'channel': context.get('channel', 'unknown'),
                },
            )

        prompt = f'Message: "{operator_message[:500]}"\n'
        response = await self._call_inference(
            prompt=prompt,
            system=self._with_persona(SYSTEM_PROMPT),
            model=settings.CONVERSATION_CORTEX_MODEL,
        )
        if response is None:
            return self._make_message(
                'Active conversation (inference failed)',
                escalation_score=0.3,
                metadata={
                    'conversation_state': 'active',
                    'inference_error': True,
                    'is_sms': context.get('is_sms', False),
                    'channel': context.get('channel', 'unknown'),
                },
            )

        parsed = self._parse_response(response)
        if parsed is None:
            logger.warning('ConversationCortex: failed to parse model response')
            return self._make_message(
                'Active conversation (parse failed)',
                escalation_score=0.3,
                metadata={
                    'conversation_state': 'active',
                    'parse_error': True,
                    'is_sms': context.get('is_sms', False),
                    'channel': context.get('channel', 'unknown'),
                },
            )

        tone = parsed['tone']
        topic = parsed['topic']
        intimacy = parsed['intimacy']
        operator_valence = parsed['operator_valence']

        self._last_tone = tone
        self._last_topic = topic

        escalation = self._compute_escalation(intimacy, operator_valence)
        content = self._build_content_summary('active', tone, topic, intimacy)
        session_duration = now - self._conversation_start if self._conversation_start else 0.0

        logger.info('ConversationCortex: tone=%s topic=%s intimacy=%.2f valence=%.2f escalation=%.2f (session: %d msgs, %.0fs)',
                    tone, topic, intimacy, operator_valence, escalation, self._messages_in_session, session_duration)

        await self._persist_session_state()

        return self._make_message(
            content,
            escalation_score=escalation,
            metadata={
                'conversation_state': 'active',
                'tone': tone,
                'topic': topic,
                'intimacy': intimacy,
                'operator_valence': operator_valence,
                'is_sms': context.get('is_sms', False),
                'channel': context.get('channel', 'unknown'),
                'messages_in_session': self._messages_in_session,
                'session_duration': session_duration,
            },
        )

    def _parse_response(self, response: str) -> dict[str, Any] | None:
        data = parse_json_response(response)
        if data is None:
            logger.warning('Failed to parse ConversationCortex response: %r', response[:200])
            return None

        tone = str(data.get('tone', 'casual'))
        if tone not in VALID_TONES:
            tone = 'casual'

        try:
            return {
                'tone': tone,
                'topic': str(data.get('topic', 'general'))[:50],
                'intimacy': max(0.0, min(1.0, float(data.get('intimacy', 0.2)))),
                'operator_valence': max(-1.0, min(1.0, float(data.get('operator_valence', 0.0)))),
            }
        except (ValueError, TypeError) as e:
            logger.warning('ConversationCortex: failed to coerce values: %s', e)
        return None
