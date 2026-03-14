"""Temporal cortex -- circadian and temporal awareness region.

Provides time-of-day context, tracks session patterns, and publishes
temporal signals to the bus. No inference needed -- purely data-driven.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from django.utils import timezone as django_tz

from apps.brain.region import BaseRegion
from apps.brain.region_queries import get_console_recency_seconds, get_hours_since_last_session

logger = logging.getLogger(__name__)

PERIODS = {
    'late_night': (0, 4),
    'early_morning': (4, 7),
    'morning': (7, 12),
    'afternoon': (12, 17),
    'evening': (17, 21),
    'night': (21, 24),
}

OPERATOR_PATTERNS = {
    'late_night': '{name} often codes late into the night. High chance of activity.',
    'early_morning': '{name} is usually asleep unless they pulled an all-nighter.',
    'morning': '{name} might be starting their day. Activity possible.',
    'afternoon': '{name} is likely working or doing errands.',
    'evening': '{name} often settles in for coding sessions around this time.',
    'night': 'Prime {name} coding hours. Expect activity.',
}

DAY_NAMES = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']


def _get_period(hour: int) -> str:
    for period, (start, end) in PERIODS.items():
        if start <= hour < end:
            return period
    return 'night'


class TemporalCortex(BaseRegion):

    name = 'temporal_cortex'
    default_tick_interval = 60.0
    requires_model = False
    modes = ('full',)

    def __init__(self, model: Any, gpu_device: str, bus: Any, config: dict[str, Any]) -> None:
        super().__init__(model=model, gpu_device=gpu_device, bus=bus, config=config)
        self._session_start: float = time.time()
        self._last_period: str = ''

    async def on_start(self) -> None:
        logger.info('TemporalCortex initialized (tick=%.0fs)', self.default_tick_interval)

    def _get_session_duration_minutes(self) -> float:
        return (time.time() - self._session_start) / 60.0

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        now = django_tz.localtime()
        hour = now.hour
        period = _get_period(hour)
        day_name = DAY_NAMES[now.weekday()]
        time_str = now.strftime('%I:%M %p')
        session_minutes = self._get_session_duration_minutes()
        hours_since = await get_hours_since_last_session()
        console_age = await get_console_recency_seconds()

        operator_name = self._config['operator_name']
        raw_pattern = OPERATOR_PATTERNS.get(period, '')
        operator_pattern = raw_pattern.format(name=operator_name) if raw_pattern else ''
        period_changed = period != self._last_period
        self._last_period = period

        context = {
            'timestamp': time.time(),
            'local_time': time_str,
            'hour': hour,
            'period': period,
            'day_of_week': day_name,
            'weekend': now.weekday() >= 5,
            'session_duration_minutes': round(session_minutes, 1),
            'hours_since_last_session': round(hours_since, 2) if hours_since else None,
            'operator_pattern_note': operator_pattern,
            'console_seconds_ago': round(console_age, 0) if console_age is not None else None,
        }
        await self.save_state(context)

        parts = [f'{day_name} {time_str} ({period})', f'session: {session_minutes:.0f}min']

        if hours_since is not None:
            if hours_since < 1:
                parts.append(f'last session: {hours_since * 60:.0f}min ago')
            else:
                parts.append(f'last session: {hours_since:.1f}h ago')

        if console_age is not None:
            if console_age < 60:
                parts.append(f'{operator_name}: at console')
            elif console_age < 300:
                parts.append(f'{operator_name}: console {console_age / 60:.0f}min ago')
            else:
                parts.append(f'{operator_name}: away from console')

        content = ' | '.join(parts)

        if period_changed:
            logger.info('TemporalCortex: period shift -> %s (%s)', period, operator_pattern)

        return self._make_message(content, escalation_score=0.05, metadata=context)
