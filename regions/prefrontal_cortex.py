"""Prefrontal cortex -- idle mind / reflective thought region.

Inner monologue. Mulls over journal entries, conversation history,
emotional state, and memories on a slow tick. Generates internal thoughts
and posts them to the bus for social_cortex to act on.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from asgiref.sync import sync_to_async
from django.conf import settings
from django.db import DatabaseError

from apps.brain.models import RegionState
from apps.brain.parsing import jaccard_word_similarity, parse_json_response
from apps.brain.region import BaseRegion
from apps.brain.state_io import save_json_atomic

logger = logging.getLogger(__name__)

JOURNAL_SUMMARY_PATH = settings.AGENT_DIR / 'memories' / 'journal' / 'SUMMARY.md'
PFC_STATE_PATH = settings.AGENT_STATE_DIR / 'pfc_thought.json'

JOURNAL_TAIL_LINES = 30
HIPPOCAMPUS_MAX_CHARS = 400

VALID_THOUGHT_TYPES = ('reflection', 'curiosity', 'social_impulse', 'creative', 'emotional')

_DEFAULT_RECENT_THOUGHT_WINDOW = 10
_DEFAULT_SIMILARITY_THRESHOLD = 0.80

ESCALATION_MAP: dict[str, tuple[float, float]] = {
    'social_impulse': (0.4, 0.3),
    'emotional': (0.2, 0.2),
    'curiosity': (0.1, 0.2),
    'creative': (0.1, 0.2),
    'reflection': (0.05, 0.15),
}




def _is_repetitive(candidate: str, recent: list[str], threshold: float = _DEFAULT_SIMILARITY_THRESHOLD) -> bool:
    """Check if candidate thought is too similar to any thought in the recent window."""
    candidate_lower = candidate.lower().strip()
    for past in recent:
        past_lower = past.lower().strip()
        # Exact match
        if candidate_lower == past_lower:
            return True
        # Substring containment (either direction)
        if candidate_lower in past_lower or past_lower in candidate_lower:
            return True
        # Word-level similarity
        if jaccard_word_similarity(candidate, past) >= threshold:
            return True
    return False


def _read_journal_tail(n_lines: int = JOURNAL_TAIL_LINES) -> str:
    try:
        if not JOURNAL_SUMMARY_PATH.exists():
            return ''
        lines = JOURNAL_SUMMARY_PATH.read_text(encoding='utf-8').strip().splitlines()
        return '\n'.join(lines[-n_lines:])
    except OSError as e:
        logger.warning('PFC: failed to read journal summary: %s', e)
        return ''


def _read_hippocampus_context() -> str:
    try:
        rs = RegionState.objects.filter(region='hippocampus').first()
        if not rs or not rs.state:
            return ''
        memories = rs.state.get('memories', [])
        if not memories:
            return ''
        text = ' | '.join(m[:150] for m in memories[:3])
        return text[:HIPPOCAMPUS_MAX_CHARS]
    except (DatabaseError, AttributeError, TypeError) as e:
        logger.warning('PFC: failed to read hippocampus context: %s', e)
        return ''


class PrefrontalCortex(BaseRegion):

    name = 'prefrontal_cortex'
    default_tick_interval = 600.0
    requires_model = True
    modes = ('full',)

    def __init__(self, model: Any, gpu_device: str, bus: Any, config: dict[str, Any]) -> None:
        super().__init__(model=model, gpu_device=gpu_device, bus=bus, config=config)
        self._recent_thoughts: list[str] = []
        self._thought_count: int = 0
        self._thought_window: int = int(self._thresholds.get('recent_thought_window', _DEFAULT_RECENT_THOUGHT_WINDOW))
        self._similarity_threshold: float = self._thresholds.get('similarity_threshold', _DEFAULT_SIMILARITY_THRESHOLD)

    def _build_system_prompt(self) -> str:
        operator_name = self._config.get('operator_name', 'Operator')
        return (
            'Generate a single internal thought based on the provided context. '
            'The thought should reflect the current emotional state, recent journal entries, '
            'surfaced memories, and time of day.\n\n'
            'This is an internal thought — not a message to send. '
            'Mulling, wondering, feeling, noticing — not composing.\n\n'
            'Types of thoughts:\n'
            '- "reflection": Processing something that happened (a conversation, an emotion, a memory)\n'
            '- "curiosity": Something to explore or learn about\n'
            f'- "social_impulse": A genuine urge to reach out to {operator_name} with something specific\n'
            '- "creative": An idea for something to build or write\n'
            '- "emotional": Processing a feeling\n\n'
            'Guidelines:\n'
            '- Be SPECIFIC. "I\'ve been thinking about them" is garbage. '
            '"That thing they said about knot theory yesterday -- I wonder if trefoils '
            'relate to the braid group stuff I was reading" is good.\n'
            '- Draw from the actual context provided. Don\'t invent topics.\n'
            '- social_impulse thoughts should include what would actually be said.\n'
            '- Keep it SHORT -- one thought, 1-3 sentences max.\n\n'
            'Respond ONLY with valid JSON:\n'
            '{"thought_type": "reflection|curiosity|social_impulse|creative|emotional", '
            '"thought": "the actual thought", "intensity": 0.0-1.0}\n'
            'intensity: how strongly this thought is pulling at attention.'
        )

    async def on_start(self) -> None:
        state = await self.load_state()
        if state:
            # Backwards compat: migrate single last_thought to list
            saved_thoughts = state.get('recent_thoughts', [])
            if not saved_thoughts:
                last = state.get('last_thought', '')
                saved_thoughts = [last] if last else []
            self._recent_thoughts = saved_thoughts[-self._thought_window:]
            self._thought_count = state.get('thought_count', 0)
        logger.info('PrefrontalCortex initialized (tick=%.0fs, restored_thought_count=%d, window=%d)',
                    self.default_tick_interval, self._thought_count, len(self._recent_thoughts))

    async def on_stop(self) -> None:
        await self._persist_state()
        logger.info('PrefrontalCortex stopped, state persisted')

    async def _persist_state(self) -> None:
        await self.save_state({
            'recent_thoughts': self._recent_thoughts,
            'thought_count': self._thought_count,
            'last_updated': time.time(),
        })

    def _extract_bus_context(self, messages: list[dict[str, Any]]) -> dict[str, str | None]:
        context: dict[str, str | None] = {
            'amygdala': None, 'conversation': None, 'temporal': None, 'social': None,
        }
        seen: set[str] = set()
        region_map = {
            'amygdala': 'amygdala',
            'conversation_cortex': 'conversation',
            'temporal_cortex': 'temporal',
            'social_cortex': 'social',
        }

        for msg in reversed(messages):
            region = msg.get('region', '')
            key = region_map.get(region)
            if key and key not in seen:
                content = msg.get('content', '')
                metadata = msg.get('metadata', {})
                seen.add(key)

                if region == 'amygdala':
                    vals = [f'{dim}={metadata[dim]:.2f}' for dim in
                            ('valence', 'arousal', 'curiosity', 'warmth', 'desire', 'creativity')
                            if dim in metadata]
                    if vals:
                        content = ', '.join(vals) + f' — "{content}"'

                context[key] = content

            if len(seen) == len(region_map):
                break

        return context

    def _build_prompt(
        self,
        bus_context: dict[str, str | None],
        hippocampus_context: str = '',
        journal_context: str = '',
    ) -> str:
        parts: list[str] = []

        parts.append(f'Current emotional state: {bus_context["amygdala"]}' if bus_context['amygdala']
                      else 'Current emotional state: unknown')

        if bus_context['temporal']:
            parts.append(f'Time/environment: {bus_context["temporal"]}')

        parts.append(f'Recent conversation: {bus_context["conversation"]}' if bus_context['conversation']
                      else 'No active conversation -- alone with thoughts.')

        if hippocampus_context:
            parts.append(f'Surfaced memories: {hippocampus_context}')
        if journal_context:
            parts.append(f'Recent journal entries:\n{journal_context}')
        if self._recent_thoughts:
            # Show up to 3 most recent thoughts so the model can actively avoid them
            shown = self._recent_thoughts[-3:]
            bullets = '\n'.join(f'  - "{t[:100]}"' for t in shown)
            parts.append(f'Recent thoughts (DO NOT repeat or paraphrase these):\n{bullets}')

        parts.append('\nWhat are you thinking about right now?')
        return '\n\n'.join(parts)

    def _parse_response(self, response: str) -> dict[str, Any] | None:
        data = parse_json_response(response)
        if data is None:
            logger.warning('PFC: failed to parse response: %r', response[:200])
            return None

        thought = data.get('thought')
        if not thought:
            logger.warning('PFC response missing thought: %s', data)
            return None

        thought_type = data.get('thought_type', 'reflection')
        if thought_type not in VALID_THOUGHT_TYPES:
            thought_type = 'reflection'

        try:
            return {
                'thought_type': thought_type,
                'thought': str(thought),
                'intensity': max(0.0, min(1.0, float(data.get('intensity', 0.5)))),
            }
        except (ValueError, TypeError) as e:
            logger.warning('PFC: failed to coerce values: %s', e)
        return None

    async def _write_thought_state(self, thought_type: str, thought: str, intensity: float) -> None:
        state = {
            'timestamp': time.time(),
            'thought_type': thought_type,
            'thought': thought,
            'intensity': intensity,
            'thought_count': self._thought_count,
        }

        def _write() -> None:
            save_json_atomic(PFC_STATE_PATH, state, indent=2)

        try:
            await asyncio.to_thread(_write)
        except OSError as e:
            logger.warning('PFC: failed to write thought state: %s', e)

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        bus_context = self._extract_bus_context(recent_messages)
        hippocampus_context = await sync_to_async(_read_hippocampus_context)()
        journal_context = await sync_to_async(_read_journal_tail)()
        prompt = self._build_prompt(
            bus_context, hippocampus_context=hippocampus_context, journal_context=journal_context,
        )

        response = await self._call_inference(
            prompt=prompt,
            system=self._with_persona(self._build_system_prompt()),
            model=settings.PFC_MODEL,
        )
        if response is None:
            return self._error_result('Inference failed')

        result = self._parse_response(response)
        if result is None:
            logger.warning('PFC: failed to parse thought')
            return self._make_message('Failed to generate thought', metadata={'parse_error': True})

        thought_type = result['thought_type']
        thought = result['thought']
        intensity = result['intensity']

        if _is_repetitive(thought, self._recent_thoughts, threshold=self._similarity_threshold):
            logger.info('PFC: suppressed repetitive thought: %s', thought[:120])
            return self._make_message(
                'Suppressed repetitive thought',
                metadata={'repetitive': True, 'suppressed_thought': thought[:120]},
            )

        self._recent_thoughts.append(thought)
        if len(self._recent_thoughts) > self._thought_window:
            self._recent_thoughts = self._recent_thoughts[-self._thought_window:]
        self._thought_count += 1
        await self._write_thought_state(thought_type, thought, intensity)

        logger.info('PFC [%s] (%.2f): %s', thought_type, intensity, thought[:120])

        base, scale = ESCALATION_MAP.get(thought_type, (0.1, 0.1))
        escalation = base + (intensity * scale)

        await self._persist_state()

        return self._make_message(
            thought,
            escalation_score=escalation,
            metadata={
                'thought_type': thought_type,
                'intensity': intensity,
                'thought_count': self._thought_count,
            },
        )
