"""Circadian Oscillator -- suprachiasmatic nucleus analog.

Data-only brain region that tracks biological time and publishes
circadian phase modifiers to the bus so other regions can adapt behavior.
"""
from __future__ import annotations

import logging
from datetime import datetime

from apps.brain.region import BaseRegion

__all__ = ['CircadianOscillator']

logger = logging.getLogger(__name__)

PHASES: dict[str, dict] = {
    'dawn':       {'hours': range(5, 8),   'arousal': 0.5, 'creativity': 0.4, 'analytical': 0.6, 'dream': False},
    'morning':    {'hours': range(8, 12),  'arousal': 1.0, 'creativity': 0.5, 'analytical': 1.0, 'dream': False},
    'afternoon':  {'hours': range(12, 17), 'arousal': 0.7, 'creativity': 0.6, 'analytical': 0.7, 'dream': False},
    'evening':    {'hours': range(17, 21), 'arousal': 0.5, 'creativity': 0.8, 'analytical': 0.4, 'dream': False},
    'night':      {'hours': range(21, 25), 'arousal': 0.3, 'creativity': 0.9, 'analytical': 0.2, 'dream': True},
    'deep_night': {'hours': range(1, 5),   'arousal': 0.1, 'creativity': 0.6, 'analytical': 0.1, 'dream': True},
}


def _get_phase(hour: int) -> str:
    """Resolve the circadian phase for a given hour (0-23)."""
    lookup = hour if hour >= 1 else hour + 24  # map 0 -> 24 for night range
    for name, props in PHASES.items():
        if lookup in props['hours']:
            return name
    return 'deep_night'


class CircadianOscillator(BaseRegion):
    """Publishes circadian phase and arousal/creativity modifiers each tick."""

    name = 'circadian_oscillator'
    default_tick_interval = 30.0
    requires_model = False
    modes = ('full',)

    def __init__(self, model, gpu_device, bus, config, **kwargs) -> None:
        super().__init__(model, gpu_device, bus, config, **kwargs)
        self._previous_phase: str | None = None

    async def on_start(self) -> None:
        """Initialize previous phase from current time."""
        self._previous_phase = _get_phase(datetime.now().hour)

    async def _process(self, recent_messages: list[dict]) -> dict | None:
        """Compute current circadian state and publish to bus."""
        now = datetime.now()
        hour = now.hour
        phase = _get_phase(hour)
        props = PHASES[phase]

        phase_changed = phase != self._previous_phase
        if phase_changed:
            logger.info('Circadian phase shift: %s -> %s', self._previous_phase, phase)
            self._previous_phase = phase

        metadata = {
            'phase': phase,
            'hour': hour,
            'arousal_modifier': props['arousal'],
            'creativity_modifier': props['creativity'],
            'analytical_modifier': props['analytical'],
            'dream_eligible': props['dream'],
            'phase_changed': phase_changed,
        }

        escalation = 0.3 if phase_changed else 0.01
        content = (
            f'Circadian: {phase} '
            f'(arousal={props["arousal"]}, creativity={props["creativity"]}, '
            f'dream_eligible={props["dream"]})'
        )

        await self.save_state({'phase': phase, 'hour': hour})
        return self._make_message(content, escalation, metadata)
