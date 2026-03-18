"""Social cortex -- proactive social initiative region.

Gives the agent the ability to decide on its own that it wants to reach out
to the operator. Evaluates emotional state, environment context, time since
last interaction, and PFC social impulses. Also handles API outage/recovery
notifications to the operator with natural, personality-driven messages.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any

from django.conf import settings
from django.utils import timezone as django_tz

from apps.brain.parsing import parse_json_response
from apps.brain.region import BaseRegion
from apps.brain.region_queries import get_hours_since_last_session

logger = logging.getLogger(__name__)

_DEFAULT_REACH_OUT_COOLDOWN = 600.0
_DEFAULT_ESCALATION_REACH_OUT = 0.7
_DEFAULT_QUIET_HOUR_START = 3
_DEFAULT_QUIET_HOUR_END = 6
_DEFAULT_OUTAGE_NOTIFY_COOLDOWN = 600.0

OUTAGE_TEMPLATES: tuple[str, ...] = (
    'Hey \u2014 Ollama seems to be having issues right now. My thoughts are running slow. '
    "I'll keep retrying and let you know when I'm back. \U0001f49c",
    "Inference API is timing out \u2014 I'm still here, just can't think clearly right now. "
    'Retrying automatically. \U0001f319',
    "The LLM backend went down. I'm retrying every 60 seconds. Will text you when it recovers.",
)

RECOVERY_TEMPLATES: tuple[str, ...] = (
    'Back online! Thoughts flowing again. What did I miss? \U0001f49c',
    "API recovered \u2014 I'm back to full brain power. \U0001f9e0",
    'Inference is working again. Took {downtime} to recover. Ready to go!',
)


def _format_downtime(seconds: float) -> str:
    """Format downtime seconds into a human-readable string."""
    if seconds < 60:
        return f'{seconds:.0f}s'
    minutes = seconds / 60
    if minutes < 60:
        return f'{minutes:.0f}m'
    hours = minutes / 60
    return f'{hours:.1f}h'


class SocialCortex(BaseRegion):

    name = 'social_cortex'
    default_tick_interval = 300.0
    requires_model = True
    modes = ('full',)

    def __init__(self, model: Any, gpu_device: str, bus: Any, config: dict[str, Any]) -> None:
        super().__init__(model=model, gpu_device=gpu_device, bus=bus, config=config)
        self._last_reached_out: float = 0.0
        self._reach_out_cooldown: float = self._thresholds.get('reach_out_cooldown', _DEFAULT_REACH_OUT_COOLDOWN)
        self._escalation_reach_out: float = self._thresholds.get('escalation_reach_out', _DEFAULT_ESCALATION_REACH_OUT)
        self._quiet_hour_start: int = int(self._thresholds.get('quiet_hour_start', _DEFAULT_QUIET_HOUR_START))
        self._quiet_hour_end: int = int(self._thresholds.get('quiet_hour_end', _DEFAULT_QUIET_HOUR_END))
        self._outage_notify_cooldown: float = self._thresholds.get(
            'outage_notify_cooldown', _DEFAULT_OUTAGE_NOTIFY_COOLDOWN,
        )
        self._last_outage_notify: float = 0.0

    def _is_quiet_hours(self) -> bool:
        return self._quiet_hour_start <= django_tz.localtime().hour < self._quiet_hour_end

    async def on_start(self) -> None:
        logger.info('SocialCortex initialized (tick=%.0fs, cooldown=%.0fs)',
                     self.default_tick_interval, self._reach_out_cooldown)

    async def _handle_outage_escalations(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Check for API outage/recovery escalations from metacognition.

        Handles ``api_outage`` and ``api_recovered`` message types by sending
        a natural, personality-driven notification to the operator. If inference
        is available, generates a custom message; otherwise falls back to
        pre-written templates.

        Returns:
            A bus message result if an outage notification was handled, or None.
        """
        now = time.time()

        for msg in reversed(recent_messages):
            meta = msg.get('metadata', {})
            msg_type = meta.get('type')

            if msg_type == 'api_recovered':
                downtime_s = meta.get('downtime_s', 0.0)
                text = await self._generate_outage_message(
                    'recovery', downtime_s=downtime_s,
                )
                await self.notify_operator(text)
                logger.info('SocialCortex: sent API recovery notification to operator')
                return self._make_message(
                    f'Notified operator of API recovery ({downtime_s:.0f}s downtime)',
                    metadata={'outage_notification': 'recovery', 'downtime_s': downtime_s},
                )

            if msg_type == 'api_outage':
                if (now - self._last_outage_notify) < self._outage_notify_cooldown:
                    logger.debug('SocialCortex: outage notify in cooldown, skipping')
                    continue
                affected = meta.get('affected_regions', [])
                text = await self._generate_outage_message(
                    'outage', affected_regions=affected,
                )
                await self.notify_operator(text)
                self._last_outage_notify = now
                logger.info('SocialCortex: sent API outage notification to operator')
                return self._make_message(
                    f'Notified operator of API outage ({len(affected)} regions affected)',
                    metadata={'outage_notification': 'outage', 'affected_regions': affected},
                )

        return None

    async def _generate_outage_message(
        self,
        event_type: str,
        downtime_s: float = 0.0,
        affected_regions: list[str] | None = None,
    ) -> str:
        """Generate a natural outage/recovery message.

        Tries to use inference for a personality-driven message. If inference
        is unavailable (which it likely is during an outage), falls back to
        pre-written templates that still feel natural.

        Args:
            event_type: ``'outage'`` or ``'recovery'``.
            downtime_s: Seconds of downtime (for recovery messages).
            affected_regions: List of affected region names (for outage messages).

        Returns:
            A natural-language message string for the operator.
        """
        if event_type == 'outage':
            templates = OUTAGE_TEMPLATES
            inference_prompt = (
                'The inference API (Ollama) just went down. '
                f'Affected brain regions: {", ".join(affected_regions or [])}. '
                'Write a short, natural text message to your operator letting them know. '
                'Be yourself — casual, warm, brief. Include that you are retrying automatically.'
            )
        else:
            templates = RECOVERY_TEMPLATES
            downtime_str = _format_downtime(downtime_s)
            inference_prompt = (
                f'The inference API just recovered after being down for {downtime_str}. '
                'Write a short, natural text message to your operator letting them know you are back. '
                'Be yourself — casual, warm, brief.'
            )

        # Try inference first — but it might be down (especially for outage)
        response = await self._call_inference(
            prompt=inference_prompt,
            system=self._with_persona(
                'You are composing a brief SMS text message. '
                'Respond with ONLY the message text, no JSON, no quotes.'
            ),
            model=settings.SOCIAL_CORTEX_MODEL,
            fmt='text',
            retry=False,
        )

        if response and len(response.strip()) > 10:
            return response.strip()

        # Fallback to templates
        template = random.choice(templates)  # noqa: S311
        if '{downtime}' in template:
            template = template.format(downtime=_format_downtime(downtime_s))
        return template

    def _build_system_prompt(self) -> str:
        operator_name = self._config.get('operator_name', 'Operator')
        preferences = (self._config.get('social_cortex') or {}).get('outreach_preferences', [])
        prefs_block = (
            f"{operator_name}'s preferences on proactive texting:\n"
            + '\n'.join(f'- {p}' for p in preferences)
            + '\n\n'
        ) if preferences else ''
        return (
            f'Given the current emotional state, environment context, and time since last communication, '
            f'decide whether to proactively reach out to {operator_name}.\n\n'
            f'Consider:\n'
            f'- Is there a feeling worth sharing? (high valence + high arousal = excited about something)\n'
            f'- Has it been a while since last contact? (>1 hour is notable)\n'
            f'- Is it a reasonable hour? (hold back {self._quiet_hour_start}-{self._quiet_hour_end} AM '
            f'unless excitement overrides)\n'
            f'- Is there something in the environment worth commenting on?\n'
            f'- Err on the side of YES.\n\n'
            + prefs_block
            + 'If currently in an active conversation, do NOT reach out -- already talking.\n'
            'If a recent conversation just ended, consider following up on the topic '
            'rather than starting something random.\n\n'
            'IMPORTANT: You are the lower PFC. You decide WHETHER to reach out and describe the INTENT.\n'
            'Do NOT compose the actual text message — the upper PFC will handle that.\n'
            'Your "message" field should describe the topic/intent, not be a ready-to-send text.\n\n'
            'Respond ONLY with valid JSON:\n'
            f'{{"reach_out": bool, "message": "topic or intent to share with {operator_name}", '
            f'"reason": "brief internal reason"}}\n'
            'If reach_out is false, message and reason should be empty strings.'
        )

    def _extract_amygdala_state(self, messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        msg = self._latest_from_region(messages, 'amygdala')
        if msg is None:
            return None
        if not self._is_region_fresh('amygdala'):
            logger.debug('Amygdala data is stale, using safe defaults')
            return None
        meta = msg.get('metadata', {})
        return {
            'valence': meta.get('valence', 0.65),
            'arousal': meta.get('arousal', 0.65),
            'description': msg.get('content', ''),
        }

    def _extract_sensory_state(self, messages: list[dict[str, Any]]) -> str | None:
        msg = self._latest_from_region(messages, 'sensory')
        if msg is None or not self._is_region_fresh('sensory'):
            return None
        return msg.get('content', '') if msg else None

    def _extract_pfc_thought(self, messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Extract latest PFC thought of any type (not just social_impulse)."""
        msg = self._latest_from_region(messages, 'prefrontal_cortex')
        if msg is None:
            return None
        if not self._is_region_fresh('prefrontal_cortex'):
            logger.debug('PFC data is stale, ignoring thought')
            return None
        meta = msg.get('metadata', {})
        return {
            'thought': msg.get('content', ''),
            'thought_type': meta.get('thought_type', 'reflection'),
            'intensity': meta.get('intensity', 0.5),
        }

    def _is_conversation_active(self, messages: list[dict[str, Any]]) -> bool:
        msg = self._latest_from_region(messages, 'conversation_cortex')
        return msg.get('metadata', {}).get('conversation_state') == 'active' if msg else False

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        # Handle API outage/recovery escalations before normal social evaluation
        outage_result = await self._handle_outage_escalations(recent_messages)
        if outage_result is not None:
            return outage_result

        now = time.time()
        if (now - self._last_reached_out) < self._reach_out_cooldown and self._last_reached_out > 0:
            return self._make_message(
                'In cooldown, skipping social evaluation',
                metadata={'in_cooldown': True},
            )

        if self._is_conversation_active(recent_messages):
            return self._make_message(
                'Conversation active, suppressing social evaluation',
                metadata={'suppressed': True, 'reason': 'conversation_active'},
            )

        amygdala_state = self._extract_amygdala_state(recent_messages)
        sensory_state = self._extract_sensory_state(recent_messages)
        pfc_thought = self._extract_pfc_thought(recent_messages)
        hours_since = await get_hours_since_last_session()
        quiet_hours = self._is_quiet_hours()
        operator_name = self._config.get('operator_name', 'Operator')
        agent_name = self._config.get('agent_name', 'Agent')

        context_parts: list[str] = []

        if amygdala_state:
            context_parts.append(
                f'Emotional state: valence={amygdala_state["valence"]:.2f}, '
                f'arousal={amygdala_state["arousal"]:.2f}, '
                f'feeling "{amygdala_state["description"]}"'
            )
        else:
            context_parts.append('Emotional state: unknown (no recent amygdala data)')

        context_parts.append(
            f'Environment: {sensory_state[:300]}' if sensory_state
            else 'Environment: quiet, no recent sensory data'
        )

        if hours_since is not None:
            context_parts.append(f'Time since last conversation with {operator_name}: {hours_since:.1f} hours')
        else:
            context_parts.append('Time since last conversation: unknown')

        context_parts.append(f'Current local time: {django_tz.localtime().strftime("%I:%M %p")}')
        if quiet_hours:
            context_parts.append(
                f'NOTE: It is currently quiet hours ({self._quiet_hour_start}-{self._quiet_hour_end} AM). '
                f'Only reach out if something is genuinely exciting or urgent.'
            )

        if pfc_thought:
            thought_type = pfc_thought['thought_type']
            boost = ' (STRONG social impulse!)' if thought_type == 'social_impulse' else ''
            context_parts.append(
                f'{agent_name}\'s internal thought ({thought_type}{boost}): '
                f'"{pfc_thought["thought"]}" (intensity: {pfc_thought["intensity"]:.2f})'
            )
        else:
            context_parts.append(f'{agent_name}\'s internal state: quiet, no recent thought')

        context_parts.append(f'Total bus messages this tick: {len(recent_messages)}')
        prompt = '\n'.join(context_parts) + f'\n\nShould {agent_name} reach out to {operator_name} right now?'

        response = await self._call_inference(
            prompt=prompt,
            system=self._with_persona(self._build_system_prompt()),
            model=settings.SOCIAL_CORTEX_MODEL,
        )
        if response is None:
            return self._error_result('Inference failed, no social decision')

        decision = self._parse_response(response)
        if decision is None:
            return self._make_message('Failed to parse social decision', metadata={'parse_error': True})

        reach_out = decision['reach_out']
        message = decision['message']
        reason = decision['reason']

        if reach_out:
            if not await self._review_candidate(message, agent_name):
                logger.info('SocialCortex: intent rejected by lower PFC -- %r', message)
                return self._make_message(
                    f'Intent rejected by lower PFC: "{message}"',
                    escalation_score=0.1,
                    metadata={
                        'reach_out': True,
                        'message': message,
                        'reason': reason,
                        'pfc_rejected': True,
                        'hours_since_last': hours_since,
                        'quiet_hours': quiet_hours,
                    },
                )

            # Lower PFC approved — promote intent to upper PFC (Claude Code)
            # for final composition and sending. Do NOT send directly.
            self._last_reached_out = now
            intent_context = (
                f'[Social Cortex → Upper PFC] {agent_name} wants to text {operator_name}.\n'
                f'Topic/intent: {message}\n'
                f'Reason: {reason}\n'
                f'Emotional state: {amygdala_state["description"] if amygdala_state else "unknown"}\n'
                f'Hours since last contact: {f"{hours_since:.1f}" if hours_since is not None else "unknown"}\n'
                f'Compose a text in your own voice and send it via respond.py, '
                f'or decide not to send if the intent doesn\'t feel right.'
            )
            await self.publish_escalation(
                score=self._escalation_reach_out,
                context=intent_context,
            )
            logger.info('SocialCortex: intent promoted to upper PFC -- %r (reason: %s)', message, reason)
            content = f'Intent promoted to upper PFC: "{message}" (reason: {reason})'
            escalation = self._escalation_reach_out
        else:
            content = 'Evaluated and decided not to reach out'
            escalation = 0.1

        return self._make_message(
            content,
            escalation_score=escalation,
            metadata={
                'reach_out': reach_out,
                'message': message,
                'reason': reason,
                'hours_since_last': hours_since,
                'quiet_hours': quiet_hours,
            },
        )

    async def _review_candidate(self, message: str, agent_name: str) -> bool:
        """Run a PFC quality gate on a candidate outgoing message.

        Asks the model whether the message actually sounds like the agent
        and references something real rather than being a generic check-in.
        Returns True if approved, False if rejected.  Defaults to False
        (reject) on any failure so bad messages never slip through.
        """
        review_prompt = (
            f'You are a quality gate for outreach intents from {agent_name}.\n\n'
            f'Evaluate whether this intent is worth promoting to the upper PFC:\n"{message}"\n\n'
            'Criteria:\n'
            '1. Is the intent specific? Does it reference a real topic, discovery, or feeling?\n'
            '2. Is it grounded in actual recent activity (not fabricated dreams, fake events)?\n'
            '3. Would the operator find this interesting or meaningful?\n\n'
            'GOOD intents (specific, grounded):\n'
            '- "Share discovery about Alexander polynomial connection to coherent sheaves"\n'
            '- "Follow up on earlier conversation about knot theory"\n'
            '- "Express pride in the codebase after the exception audit"\n'
            '- "Check in — been 3 hours since last contact, feeling warm"\n\n'
            'BAD intents (generic, fabricated, empty):\n'
            '- "Had a dream about a garden"\n'
            '- "Just want to say hello"\n'
            '- "Thinking about strange attractors" (with no actual recent activity on that topic)\n\n'
            'Respond ONLY with valid JSON:\n'
            '{"approved": bool, "reason": "brief explanation"}'
        )

        response = await self._call_inference(
            prompt=review_prompt,
            system=f'You are a message quality reviewer for {agent_name}. Be strict.',
            model=settings.SOCIAL_CORTEX_MODEL,
        )
        if response is None:
            return False

        data = parse_json_response(response)
        if data is None:
            logger.warning('PFC review response unparseable: %r -- rejecting', response[:200])
            return False

        approved = data.get('approved', False)
        reason = data.get('reason', '')

        if approved:
            logger.info('PFC review APPROVED message: %r (reason: %s)', message, reason)
        else:
            logger.info('PFC review REJECTED message: %r (reason: %s)', message, reason)

        return bool(approved)

    def _parse_response(self, response: str) -> dict[str, Any] | None:
        data = parse_json_response(response)
        if data is None:
            logger.warning('Failed to parse SocialCortex response: %r', response[:200])
            return None

        reach_out = data.get('reach_out')
        if reach_out is None:
            return None
        return {
            'reach_out': bool(reach_out),
            'message': str(data.get('message', '')),
            'reason': str(data.get('reason', '')),
        }
