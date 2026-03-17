"""Continuous temporal cortex -- circadian and temporal awareness via Mamba SSM.

Replaces tick-based temporal_cortex with persistent Mamba hidden state that
accumulates temporal context as bus messages arrive. The hidden state naturally
encodes time-of-day patterns, activity rhythms, and session duration -- making
this the region that benefits MOST from continuous state.

Key features:
- Processes every bus message through Mamba-370m as it arrives (event-driven)
- Extracts temporal signals from output token probabilities (heuristic)
- Maintains running awareness of time period, operator activity, session state
- Same bus message format and state persistence as the tick-based temporal cortex
- Uses the larger mamba-370m model for richer temporal state representation
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from django.utils import timezone as django_tz

from apps.brain.continuous_region import ContinuousRegion
from apps.brain.region_queries import get_console_recency_seconds, get_hours_since_last_session
from apps.brain.state_io import save_json_atomic

__all__ = ['TemporalCortexContinuous']

logger = logging.getLogger(__name__)

# ── Time period definitions (identical to tick-based temporal_cortex) ──

PERIODS: dict[str, tuple[int, int]] = {
    'late_night': (0, 4),
    'early_morning': (4, 7),
    'morning': (7, 12),
    'afternoon': (12, 17),
    'evening': (17, 21),
    'night': (21, 24),
}

OPERATOR_PATTERNS: dict[str, str] = {
    'late_night': '{name} often codes late into the night. High chance of activity.',
    'early_morning': '{name} is usually asleep unless they pulled an all-nighter.',
    'morning': '{name} might be starting their day. Activity possible.',
    'afternoon': '{name} is likely working or doing errands.',
    'evening': '{name} often settles in for coding sessions around this time.',
    'night': 'Prime {name} coding hours. Expect activity.',
}

DAY_NAMES: list[str] = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

# ── Temporal signal extraction ────────────────────────────────────────

TEMPORAL_WORDS: dict[str, dict[str, list[str]]] = {
    'activity_level': {
        'high': [
            'active', 'busy', 'working', 'coding', 'building', 'running',
            'fast', 'urgent', 'intense', 'focused', 'engaged', 'typing',
        ],
        'low': [
            'idle', 'quiet', 'sleeping', 'away', 'offline', 'inactive',
            'slow', 'calm', 'resting', 'paused', 'waiting', 'silent',
        ],
    },
    'transition': {
        'high': [
            'change', 'shift', 'new', 'start', 'begin', 'switch',
            'different', 'transition', 'update', 'moved', 'turned', 'woke',
        ],
    },
    'continuity': {
        'high': [
            'still', 'continue', 'same', 'ongoing', 'steady', 'maintain',
            'persistent', 'consistent', 'stable', 'regular', 'routine', 'keeps',
        ],
    },
}

# Precompute flattened word -> (dimension, polarity) lookup
_TEMPORAL_WORD_MAP: dict[str, list[tuple[str, float]]] = {}


def _build_temporal_word_map() -> None:
    """Populate the global _TEMPORAL_WORD_MAP from TEMPORAL_WORDS."""
    for dim, polarities in TEMPORAL_WORDS.items():
        for polarity, words in polarities.items():
            sign = -1.0 if polarity == 'low' else 1.0
            for word in words:
                token = word.lower().strip()
                if token not in _TEMPORAL_WORD_MAP:
                    _TEMPORAL_WORD_MAP[token] = []
                _TEMPORAL_WORD_MAP[token].append((dim, sign))


_build_temporal_word_map()


def extract_temporal_signals(
    top_tokens: list[dict[str, Any]],
) -> dict[str, float]:
    """Extract temporal dimension signals from Mamba output token probabilities.

    Scans the top-k output tokens for temporal-associated words and computes
    a weighted signal for each dimension based on token probabilities.

    Args:
        top_tokens: List of dicts with 'token' (str) and 'probability' (float)
                    keys, as returned by mamba_backend.forward_step().

    Returns:
        Dict mapping dimension names to raw signal values. Activity_level is
        bipolar [-1, 1] mapped to [0, 1]. Transition and continuity are
        unipolar [0, 1]. Only dimensions with detected signal are included.
    """
    dim_scores: dict[str, float] = {}
    dim_weights: dict[str, float] = {}

    for entry in top_tokens:
        token_str = entry.get('token', '').strip().lower()
        prob = float(entry.get('probability', 0.0))

        if not token_str or prob <= 0.0:
            continue

        for word in token_str.split():
            clean = word.strip('.,!?;:"\'-()[]{}')
            if clean in _TEMPORAL_WORD_MAP:
                for dim, sign in _TEMPORAL_WORD_MAP[clean]:
                    dim_scores[dim] = dim_scores.get(dim, 0.0) + sign * prob
                    dim_weights[dim] = dim_weights.get(dim, 0.0) + prob

    result: dict[str, float] = {}
    for dim in ('activity_level', 'transition', 'continuity'):
        if dim not in dim_scores or dim not in dim_weights or dim_weights[dim] == 0.0:
            continue

        raw = dim_scores[dim] / dim_weights[dim]

        if dim == 'activity_level':
            # Bipolar [-1, 1] mapped to [0, 1]
            result[dim] = (raw + 1.0) / 2.0
        else:
            # Unipolar: raw is already [0, 1]-ish
            result[dim] = max(0.0, min(1.0, raw))

    return result


# ── Helper (identical to tick-based temporal_cortex) ──────────────────

def _get_period(hour: int) -> str:
    """Return the time-of-day period name for a given hour."""
    for period, (start, end) in PERIODS.items():
        if start <= hour < end:
            return period
    return 'night'


# ── Default temporal state ────────────────────────────────────────────

TEMPORAL_DIMENSION_KEYS: tuple[str, ...] = ('activity_level', 'transition_score', 'continuity_score')

DEFAULT_ACTIVITY_LEVEL: float = 0.3
DEFAULT_TRANSITION_SCORE: float = 0.0
DEFAULT_CONTINUITY_SCORE: float = 0.5

_DEFAULT_EMA_ALPHA: float = 0.3
_DEFAULT_DECAY_RATE: float = 0.1

ACTIVITY_BASELINES: dict[str, float] = {
    'activity_level': DEFAULT_ACTIVITY_LEVEL,
    'transition_score': DEFAULT_TRANSITION_SCORE,
    'continuity_score': DEFAULT_CONTINUITY_SCORE,
}


class TemporalCortexContinuous(ContinuousRegion):
    """Event-driven temporal awareness region backed by Mamba SSM.

    Processes every bus message through a Mamba-370m model, extracting temporal
    signals from output token probabilities and maintaining a running awareness
    of time period, operator activity, and session state.

    Drop-in replacement for the tick-based TemporalCortex -- produces identical
    bus messages, state format, and dashboard metadata.
    """

    name = 'temporal_cortex'
    default_tick_interval = 60.0
    requires_model = False
    is_continuous = True
    modes = ('full',)

    def __init__(
        self,
        model: Any,
        gpu_device: str,
        bus: Any,
        config: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        super().__init__(model, gpu_device, bus, config, **kwargs)
        self._session_start: float = time.time()
        self._last_period: str = ''

        # Temporal signal state -- accumulated from Mamba output
        self._activity_level: float = DEFAULT_ACTIVITY_LEVEL
        self._transition_score: float = DEFAULT_TRANSITION_SCORE
        self._continuity_score: float = DEFAULT_CONTINUITY_SCORE

        # Configurable thresholds
        self._ema_alpha: float = self._thresholds.get('ema_alpha', _DEFAULT_EMA_ALPHA)
        self._decay_rate: float = self._thresholds.get('decay_rate', _DEFAULT_DECAY_RATE)

        # Track message count per period for activity detection
        self._period_message_count: int = 0

    # ── Lifecycle ─────────────────────────────────────────────────────

    async def on_start(self) -> None:
        """Load Mamba model and restore temporal state from DB."""
        await super().on_start()

        state = await self.load_state()
        if state:
            self._activity_level = state.get('activity_level', self._activity_level)
            self._transition_score = state.get('transition_score', self._transition_score)
            self._continuity_score = state.get('continuity_score', self._continuity_score)
            self._last_period = state.get('period', '')

        logger.info(
            'TemporalCortexContinuous initialized: activity=%.2f transition=%.2f '
            'continuity=%.2f period=%r',
            self._activity_level, self._transition_score,
            self._continuity_score, self._last_period,
        )

    # ── State accessors ───────────────────────────────────────────────

    def _get_session_duration_minutes(self) -> float:
        """Return minutes since the region session started."""
        return (time.time() - self._session_start) / 60.0

    def _current_temporal_dimensions(self) -> dict[str, float]:
        """Return the current temporal signal state as a dict."""
        return {
            'activity_level': self._activity_level,
            'transition_score': self._transition_score,
            'continuity_score': self._continuity_score,
        }

    # ── Decay ─────────────────────────────────────────────────────────

    def _apply_decay(self) -> None:
        """Nudge temporal dimensions toward resting baselines."""
        for key in TEMPORAL_DIMENSION_KEYS:
            current = getattr(self, f'_{key}')
            baseline = ACTIVITY_BASELINES[key]
            setattr(self, f'_{key}', current + (baseline - current) * self._decay_rate)

    # ── Core temporal context building (mirrors tick-based _process) ──

    async def _build_temporal_context(self) -> dict[str, Any]:
        """Build the full temporal context dict, same as tick-based _process.

        Returns:
            Dict with all temporal context fields.
        """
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

        if period_changed:
            self._period_message_count = 0
            # Boost transition score on period change
            self._transition_score = min(1.0, self._transition_score + 0.3)
            logger.info('TemporalCortexContinuous: period shift -> %s (%s)', period, operator_pattern)

        self._last_period = period

        context: dict[str, Any] = {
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
            'period_changed': period_changed,
            'activity_level': round(self._activity_level, 3),
            'transition_score': round(self._transition_score, 3),
            'continuity_score': round(self._continuity_score, 3),
            'period_message_count': self._period_message_count,
        }
        return context

    def _format_content(self, context: dict[str, Any]) -> str:
        """Format temporal context into the bus message content string.

        Produces the same pipe-separated format as the tick-based temporal cortex.

        Args:
            context: Temporal context dict from _build_temporal_context.

        Returns:
            Formatted content string.
        """
        operator_name = self._config['operator_name']
        day_name = context['day_of_week']
        time_str = context['local_time']
        period = context['period']
        session_minutes = context['session_duration_minutes']
        hours_since = context['hours_since_last_session']
        console_age = context['console_seconds_ago']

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

        return ' | '.join(parts)

    # ── State persistence ─────────────────────────────────────────────

    async def _persist_state(self, source: str) -> None:
        """Persist current temporal state to DB and JSON file.

        Args:
            source: Label for what triggered the save ('event', 'decay', 'maintenance').
        """
        context = await self._build_temporal_context()
        state = {
            **context,
            **self._current_temporal_dimensions(),
            'source': source,
            'last_updated': time.time(),
        }
        await self.save_state(state)

        from django.conf import settings
        _state_path = settings.AGENT_STATE_DIR / 'temporal_cortex_state.json'
        try:
            await asyncio.to_thread(save_json_atomic, _state_path, state)
        except OSError as e:
            logger.warning('Failed to write temporal_cortex_state.json: %s', e)

    # ── Event-driven processing ───────────────────────────────────────

    async def _on_bus_event(self, message: dict[str, Any]) -> None:
        """Process a single bus message through Mamba and update temporal state.

        Each bus message is formatted as text and fed through the Mamba model.
        The output token probabilities are scanned for temporal-associated words,
        producing raw signals that are blended into the running state via EMA.

        Args:
            message: A bus message dict with region, content, timestamp,
                     escalation_score, and metadata keys.
        """
        region = message.get('region', '')
        content = message.get('content', '')
        meta = message.get('metadata', {})

        # Skip our own messages and heartbeats to avoid feedback loops
        if region == self.name or meta.get('heartbeat'):
            return

        # Track activity: every non-self message is evidence of system activity
        self._period_message_count += 1

        # Format the bus message as text for Mamba input, enriched with temporal context
        now = django_tz.localtime()
        time_str = now.strftime('%I:%M %p')
        period = _get_period(now.hour)
        text = f'[{time_str} {period}] [{region}] {content}'
        escalation = message.get('escalation_score', 0.0)
        if escalation > 0.0:
            text += f' (escalation: {escalation:.2f})'

        # Forward through Mamba and get output token probabilities
        result = await self._forward(text)
        top_tokens = result.get('top_tokens', [])

        # Extract temporal signals from output logits
        raw_signal = extract_temporal_signals(top_tokens)

        # Blend with current state via EMA
        if raw_signal:
            alpha = self._ema_alpha
            if 'activity_level' in raw_signal:
                self._activity_level += (raw_signal['activity_level'] - self._activity_level) * alpha
                self._activity_level = max(0.0, min(1.0, self._activity_level))
            if 'transition' in raw_signal:
                self._transition_score += (raw_signal['transition'] - self._transition_score) * alpha
                self._transition_score = max(0.0, min(1.0, self._transition_score))
            if 'continuity' in raw_signal:
                self._continuity_score += (raw_signal['continuity'] - self._continuity_score) * alpha
                self._continuity_score = max(0.0, min(1.0, self._continuity_score))

        # Build and publish temporal context
        context = await self._build_temporal_context()
        content_str = self._format_content(context)

        await self._bus.publish(
            region=self.name,
            content=content_str,
            escalation_score=0.05,
            metadata=context,
        )

    async def _maintenance_tick(self) -> None:
        """Periodic maintenance: decay, persist, checkpoint.

        Called every maintenance_interval seconds (default 60s).
        """
        # Apply decay toward baselines
        self._apply_decay()
        await self._persist_state(source='decay')

        # Parent handles checkpoint + heartbeat
        await super()._maintenance_tick()

    # ── _process stub (satisfies ABC, never called) ───────────────────

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Not used by continuous regions -- event processing happens via _on_bus_event."""
        return None
