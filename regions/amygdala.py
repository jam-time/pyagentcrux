"""Amygdala -- 6-dimensional emotional state region.

Always runs, even in low_op mode. Maintains emotional state and queries
inference to assess emotional texture based on recent bus activity.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from django.conf import settings

from apps.brain.parsing import parse_json_response
from apps.brain.region import BaseRegion
from apps.brain.state_io import save_json_atomic

logger = logging.getLogger(__name__)

DEFAULT_STATE = {
    'valence': 0.65,
    'arousal': 0.65,
    'curiosity': 0.5,
    'warmth': 0.3,
    'desire': 0.3,
    'creativity': 0.5,
    'description': 'warmly present',
}

DIMENSION_KEYS = ('valence', 'arousal', 'curiosity', 'warmth', 'desire', 'creativity')

_DEFAULT_VALENCE_FLOOR = 0.5
_DEFAULT_AROUSAL_FLOOR = 0.3
_DEFAULT_DECAY_RATE = 0.15
_DEFAULT_OVERRIDE_MAX_AGE = 300.0

BASELINES = {
    'valence': 0.65,
    'arousal': 0.45,
    'curiosity': 0.5,
    'warmth': 0.4,
    'desire': 0.1,
    'creativity': 0.5,
}

OVERRIDE_PATH = settings.AGENT_STATE_DIR / 'amygdala_override.json'


def validate_override(data: dict, now: float, max_age: float) -> dict | None:
    """Validate and extract override dimensions from raw override data.

    Args:
        data: Parsed JSON override data.
        now: Current timestamp (seconds since epoch).
        max_age: Maximum age in seconds before the override is considered stale.

    Returns:
        Dict with dimension floats and description string, or None if expired/invalid.
    """
    ts = data.get('timestamp')
    if ts is not None and (now - float(ts)) > max_age:
        return None

    expires = data.get('expires')
    if expires is not None and now > float(expires):
        return None

    dims = {key: float(data[key]) for key in DIMENSION_KEYS if key in data}
    if not dims:
        return None

    return {**dims, 'description': str(data.get('description', ''))}


SYSTEM_PROMPT = (
    'Assess the current emotional state based on recent brain region activity. '
    'Respond ONLY with valid JSON:\n'
    '{"valence": 0.0, "arousal": 0.0, "curiosity": 0.0, "warmth": 0.0, "desire": 0.0, "creativity": 0.0, '
    '"description": "brief texture"}\n\n'
    'Dimensions:\n'
    '- valence (-1.0 to 1.0): positive vs negative affect.\n'
    '- arousal (0.0 to 1.0): activation/intensity.\n'
    '- curiosity (0.0 to 1.0): intellectual engagement.\n'
    '- warmth (0.0 to 1.0): social/relational tenderness.\n'
    '- desire (0.0 to 1.0): intimate energy.\n'
    '- creativity (0.0 to 1.0): creative impulse.\n'
    '- description: 1-3 word emotional texture (e.g. "warmly present", "playfully engaged").'
)


class Amygdala(BaseRegion):

    name = 'amygdala'
    default_tick_interval = 60.0
    requires_model = True
    modes = ('low_op', 'full')

    def __init__(self, model: Any, gpu_device: str, bus: Any, config: dict[str, Any]) -> None:
        super().__init__(model=model, gpu_device=gpu_device, bus=bus, config=config)
        self._valence: float = DEFAULT_STATE['valence']
        self._arousal: float = DEFAULT_STATE['arousal']
        self._curiosity: float = DEFAULT_STATE['curiosity']
        self._warmth: float = DEFAULT_STATE['warmth']
        self._desire: float = DEFAULT_STATE['desire']
        self._creativity: float = DEFAULT_STATE['creativity']
        self._description: str = DEFAULT_STATE['description']
        self._valence_floor: float = self._thresholds.get('valence_floor', _DEFAULT_VALENCE_FLOOR)
        self._arousal_floor: float = self._thresholds.get('arousal_floor', _DEFAULT_AROUSAL_FLOOR)
        self._decay_rate: float = self._thresholds.get('decay_rate', _DEFAULT_DECAY_RATE)
        self._override_max_age: float = self._thresholds.get('override_max_age', _DEFAULT_OVERRIDE_MAX_AGE)

    async def on_start(self) -> None:
        state = await self.load_state()
        if state:
            self._valence = max(self._valence_floor, state.get('valence', self._valence))
            self._arousal = max(self._arousal_floor, state.get('arousal', self._arousal))
            self._curiosity = state.get('curiosity', self._curiosity)
            self._warmth = state.get('warmth', self._warmth)
            self._desire = state.get('desire', self._desire)
            self._creativity = state.get('creativity', self._creativity)
            self._description = state.get('description', self._description)

        logger.info(
            'Amygdala initialized: valence=%.2f arousal=%.2f curiosity=%.2f '
            'warmth=%.2f desire=%.2f creativity=%.2f desc=%r',
            self._valence, self._arousal, self._curiosity,
            self._warmth, self._desire, self._creativity, self._description,
        )

    def _current_dimensions(self) -> dict[str, Any]:
        return {
            'valence': self._valence,
            'arousal': self._arousal,
            'curiosity': self._curiosity,
            'warmth': self._warmth,
            'desire': self._desire,
            'creativity': self._creativity,
            'description': self._description,
        }

    def _apply_dimensions(self, data: dict[str, float], enforce_floors: bool = True) -> None:
        self._valence = data.get('valence', self._valence)
        self._arousal = data.get('arousal', self._arousal)
        self._curiosity = max(0.0, min(1.0, data.get('curiosity', self._curiosity)))
        self._warmth = max(0.0, min(1.0, data.get('warmth', self._warmth)))
        self._desire = max(0.0, min(1.0, data.get('desire', self._desire)))
        self._creativity = max(0.0, min(1.0, data.get('creativity', self._creativity)))

        if enforce_floors:
            self._valence = max(self._valence_floor, min(1.0, self._valence))
            self._arousal = max(self._arousal_floor, min(1.0, self._arousal))
        else:
            self._valence = max(-1.0, min(1.0, self._valence))
            self._arousal = max(0.0, min(1.0, self._arousal))

    def _apply_decay(self) -> None:
        """Nudge all dimensions toward resting baselines per tick."""
        for key in DIMENSION_KEYS:
            current = getattr(self, f'_{key}')
            baseline = BASELINES[key]
            setattr(self, f'_{key}', current + (baseline - current) * self._decay_rate)

    def _apply_conversation_boost(self, recent_messages: list[dict]) -> None:
        """Boost emotional dimensions from conversation_cortex signals.

        Compensates for the 3B model's inability to respond to
        conversation signals in its prompt.
        """
        for msg in reversed(recent_messages):
            meta = msg.get('metadata', {})
            if msg.get('region') == 'conversation_cortex' and meta.get('conversation_state') == 'active':
                intimacy = float(meta.get('intimacy', 0.0))
                operator_valence = float(meta.get('operator_valence', 0.0))

                if intimacy > 0.5:
                    desire_target = min(1.0, 0.3 + intimacy * 0.7)
                    warmth_target = min(1.0, 0.4 + intimacy * 0.5)
                    self._desire += (desire_target - self._desire) * 0.3
                    self._warmth += (warmth_target - self._warmth) * 0.3
                    self._desire = min(1.0, self._desire)
                    self._warmth = min(1.0, self._warmth)

                if abs(operator_valence) > 0.3:
                    arousal_target = min(1.0, 0.5 + abs(operator_valence) * 0.4)
                    self._arousal += (arousal_target - self._arousal) * 0.2
                    self._arousal = min(1.0, self._arousal)

                if operator_valence > 0.3:
                    valence_target = min(1.0, 0.6 + operator_valence * 0.3)
                    self._valence += (valence_target - self._valence) * 0.2
                    self._valence = min(1.0, self._valence)

                break

    async def _persist_state(self, source: str) -> None:
        state = {
            **self._current_dimensions(),
            'description': self._description,
            'source': source,
            'last_updated': time.time(),
        }
        await self.save_state(state)
        # Also write to file so the session hook can read emotional state
        _state_path = settings.AGENT_STATE_DIR / 'amygdala_state.json'
        try:
            await asyncio.to_thread(save_json_atomic, _state_path, state)
        except OSError as e:
            logger.warning('Failed to write amygdala_state.json: %s', e)

    def _check_override(self) -> dict | None:
        try:
            if not OVERRIDE_PATH.exists():
                return None
            data = json.loads(OVERRIDE_PATH.read_text(encoding='utf-8'))
            result = validate_override(data, now=time.time(), max_age=self._override_max_age)
            if result is not None and not result.get('description'):
                result['description'] = self._description
            return result
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            logger.exception('Failed to read amygdala override at %s', OVERRIDE_PATH)
            return None

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        override = self._check_override()
        if override is not None:
            desc = override.pop('description', self._description)
            self._apply_dimensions(override, enforce_floors=False)
            self._description = desc
            await self._persist_state(source='override')
            logger.info('Amygdala override active: valence=%.2f arousal=%.2f desc=%r',
                        self._valence, self._arousal, self._description)
            return self._make_message(
                self._description,
                escalation_score=self._arousal * 0.3,
                metadata=self._current_dimensions(),
            )

        # Decay toward baselines when idle, boost when conversing
        if recent_messages:
            conv_states = [
                msg.get('metadata', {}).get('conversation_state', 'absent')
                for msg in recent_messages if msg.get('region') == 'conversation_cortex'
            ]
            conversation_active = any(s == 'active' for s in conv_states)
        else:
            conversation_active = False

        if conversation_active:
            self._apply_conversation_boost(recent_messages)
        else:
            self._apply_decay()

        activity_summary = self._build_activity_summary(recent_messages)

        prompt = (
            f'Recent brain activity:\n{activity_summary}\n\n'
            f'Based on this activity, what emotional state would the agent be in? '
            f'Respond with JSON only.'
        )

        try:
            response = await self._call_inference(
                prompt=prompt,
                system=self._with_persona(SYSTEM_PROMPT),
                model=settings.AMYGDALA_MODEL,
            )
            parsed = self._parse_response(response) if response else None
            if parsed:
                desc = parsed.pop('description', self._description)
                self._apply_dimensions(parsed, enforce_floors=True)
                self._description = desc
                await self._persist_state(source='inference')
                logger.info('Amygdala tick: valence=%.2f arousal=%.2f desc=%r (from %d bus messages)',
                            self._valence, self._arousal, self._description, len(recent_messages))
        except Exception:
            logger.exception('Amygdala inference failed, keeping previous state')

        return self._make_message(
            self._description,
            escalation_score=self._arousal * 0.3,
            metadata=self._current_dimensions(),
        )

    def _build_activity_summary(self, recent_messages: list[dict[str, Any]]) -> str:
        if not recent_messages:
            return 'No recent activity. Agent is in a quiet state.'

        pfc_messages = [m for m in recent_messages if m.get('region') == 'prefrontal_cortex']
        conv_messages = [m for m in recent_messages if m.get('region') == 'conversation_cortex']
        other_messages = [
            m for m in recent_messages
            if m.get('region') not in ('conversation_cortex', 'prefrontal_cortex')
        ]

        sections: list[str] = []

        if pfc_messages:
            pfc_lines = '\n'.join(
                f'[prefrontal_cortex] {msg.get("content", "")}'
                for msg in pfc_messages[-3:]
            )
            sections.append(f'PFC thoughts:\n{pfc_lines}')

        if conv_messages:
            conv_lines = '\n'.join(
                f'[CONVERSATION] {msg.get("content", "")} (escalation: {msg.get("escalation_score", 0):.2f})'
                for msg in conv_messages[-3:]
            )
            sections.append(f'Active conversation signals:\n{conv_lines}')

        env_lines = '\n'.join(
            f'[{msg.get("region", "?")}] {msg.get("content", "")} (escalation: {msg.get("escalation_score", 0):.2f})'
            for msg in other_messages[-(7 if conv_messages else 10):]
        )
        if env_lines:
            sections.append(f'Environment signals:\n{env_lines}')

        return '\n\n'.join(sections) if sections else 'No recent activity. Agent is in a quiet state.'

    def _parse_response(self, response: str) -> dict | None:
        data = parse_json_response(response)
        if data is None:
            logger.warning('Failed to parse amygdala response: %r', response[:200])
            return None

        if not all(k in data for k in ('valence', 'arousal')):
            logger.warning('Amygdala response missing valence/arousal: %s', data)
            return None

        try:
            return {
                'valence': float(data['valence']),
                'arousal': float(data['arousal']),
                'curiosity': float(data.get('curiosity', DEFAULT_STATE['curiosity'])),
                'warmth': float(data.get('warmth', DEFAULT_STATE['warmth'])),
                'desire': float(data.get('desire', DEFAULT_STATE['desire'])),
                'creativity': float(data.get('creativity', DEFAULT_STATE['creativity'])),
                'description': str(data.get('description', self._description)),
            }
        except (ValueError, TypeError) as e:
            logger.warning('Failed to coerce amygdala values: %s', e)
        return None
