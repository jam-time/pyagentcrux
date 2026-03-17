"""Continuous thalamus -- event-driven routing/escalation via Mamba SSM.

Replaces tick-based snapshot scoring with persistent Mamba hidden state that
accumulates context about inter-region activity patterns. The hidden state
captures temporal trends (e.g. "sensory has been escalating for the last 5
messages") that single-tick weighted averaging cannot detect.

Key features:
- Processes every bus message through Mamba as it arrives (event-driven)
- Extracts routing priority signal from output token probabilities
- Maintains recency-weighted escalation window (same as tick-based thalamus)
- Preserves ALL existing thalamus behavior: scoring, cooldown, escalation
- Same bus message format and state persistence as the tick-based thalamus
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from typing import Any

from django.conf import settings

from apps.brain.continuous_region import ContinuousRegion
from apps.brain.state_io import save_json_atomic

__all__ = ['ThalamusContinuous']

logger = logging.getLogger(__name__)

# ── Constants (copied from thalamus.py) ───────────────────────────────

_DEFAULT_WINDOW_SIZE = 10
_DEFAULT_COOLDOWN = 300.0
_DEFAULT_ESCALATION_THRESHOLD = 0.75

# ── EMA blending alpha for routing priority signal ────────────────────

_DEFAULT_EMA_ALPHA = 0.3

# ── Priority keyword lists for heuristic extraction from Mamba output ─

PRIORITY_WORDS: dict[str, list[str]] = {
    'high': [
        'urgent', 'critical', 'alert', 'danger', 'emergency', 'important',
        'immediate', 'escalate', 'warn', 'error', 'failure', 'crash',
        'broken', 'severe', 'threat', 'alarm', 'risk', 'attention',
    ],
    'low': [
        'normal', 'routine', 'standard', 'idle', 'quiet', 'stable',
        'steady', 'fine', 'ok', 'calm', 'minor', 'background',
        'heartbeat', 'nominal', 'healthy', 'unchanged', 'baseline',
    ],
}

# Precompute word -> sign lookup for fast extraction.
_PRIORITY_WORD_MAP: dict[str, float] = {}


def _build_priority_word_map() -> None:
    """Populate the global _PRIORITY_WORD_MAP from PRIORITY_WORDS."""
    for word in PRIORITY_WORDS['high']:
        _PRIORITY_WORD_MAP[word.lower().strip()] = 1.0
    for word in PRIORITY_WORDS['low']:
        _PRIORITY_WORD_MAP[word.lower().strip()] = -1.0


_build_priority_word_map()


def extract_priority_from_logits(top_tokens: list[dict[str, Any]]) -> float | None:
    """Extract routing priority signal from Mamba output token probabilities.

    Scans the top-k output tokens for priority-associated words and computes
    a weighted signal based on token probabilities.

    Args:
        top_tokens: List of dicts with 'token' (str) and 'probability' (float)
                    keys, as returned by mamba_backend.forward_step().

    Returns:
        Priority signal in [0, 1] where 1.0 is highest priority, or None if
        no priority-relevant tokens were found.
    """
    weighted_sum = 0.0
    total_weight = 0.0

    for entry in top_tokens:
        token_str = entry.get('token', '').strip().lower()
        prob = float(entry.get('probability', 0.0))

        if not token_str or prob <= 0.0:
            continue

        for word in token_str.split():
            clean = word.strip('.,!?;:"\'-()[]{}')
            if clean in _PRIORITY_WORD_MAP:
                weighted_sum += _PRIORITY_WORD_MAP[clean] * prob
                total_weight += prob

    if total_weight == 0.0:
        return None

    # Normalize from [-1, 1] to [0, 1]
    raw = weighted_sum / total_weight
    return (raw + 1.0) / 2.0


class ThalamusContinuous(ContinuousRegion):
    """Event-driven routing/escalation region backed by Mamba SSM.

    Processes every bus message through a Mamba model, extracting routing
    priority signals from output token probabilities and blending them with
    the recency-weighted escalation window from the tick-based thalamus.

    Drop-in replacement for the tick-based Thalamus -- produces identical
    bus messages, escalation records, and state format.
    """

    name = 'thalamus'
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
        # Escalation window -- same as tick-based thalamus
        self._window_size: int = int(self._thresholds.get('window_size', _DEFAULT_WINDOW_SIZE))
        self._cooldown: float = self._thresholds.get('cooldown', _DEFAULT_COOLDOWN)
        self._escalation_threshold: float = self._thresholds.get(
            'escalation_threshold',
            self._config.get('escalation_threshold', _DEFAULT_ESCALATION_THRESHOLD),
        )
        self._window: deque[dict[str, Any]] = deque(maxlen=self._window_size)
        self._last_nudge_time: float = 0.0

        # EMA blending for Mamba-derived priority signal
        self._ema_alpha: float = self._thresholds.get('ema_alpha', _DEFAULT_EMA_ALPHA)
        self._mamba_priority: float = 0.5  # Running Mamba priority signal [0, 1]

    # ── Lifecycle ─────────────────────────────────────────────────────

    async def on_start(self) -> None:
        """Load Mamba model and restore thalamus state from DB."""
        await super().on_start()

        state = await self.load_state()
        if state:
            self._last_nudge_time = state.get('last_nudge_time', 0.0)
            self._mamba_priority = state.get('mamba_priority', 0.5)
            # Restore window from persisted messages
            for msg in state.get('window_messages', []):
                self._window.append(msg)

        logger.info(
            'ThalamusContinuous initialized: window_size=%d cooldown=%.0fs '
            'threshold=%.2f mamba_priority=%.2f',
            self._window_size, self._cooldown,
            self._escalation_threshold, self._mamba_priority,
        )

    # ── Scoring (identical to tick-based thalamus) ────────────────────

    def _compute_weighted_score(self) -> float:
        """Compute recency-weighted escalation score from the message window.

        More recent messages get higher weight (linearly increasing).

        Returns:
            Weighted escalation score in [0, 1].
        """
        messages = list(self._window)
        if not messages:
            return 0.0

        n = len(messages)
        total_weight = 0.0
        weighted_sum = 0.0

        for i, msg in enumerate(messages):
            weight = (i + 1) / n
            weighted_sum += msg.get('escalation_score', 0.0) * weight
            total_weight += weight

        return weighted_sum / total_weight if total_weight > 0 else 0.0

    def _compute_combined_score(self, window_score: float) -> float:
        """Combine window-based score with Mamba priority signal.

        The Mamba signal provides temporal pattern context that the
        window-based score alone cannot capture. When the Mamba model
        detects sustained urgency across many messages, it boosts the
        combined score even if individual message escalation values
        are moderate.

        Args:
            window_score: Recency-weighted escalation score from the window.

        Returns:
            Combined score in [0, 1].
        """
        # Blend: 60% window score (explicit escalation), 40% Mamba priority (temporal patterns)
        return 0.6 * window_score + 0.4 * self._mamba_priority

    # ── Escalation (identical to tick-based thalamus) ─────────────────

    async def _trigger_escalation(self, score: float) -> None:
        """Create an escalation record and publish to the bus.

        Args:
            score: The combined escalation score that triggered this.
        """
        recent_messages = [
            {
                'region': msg.get('region', ''),
                'content': msg.get('content', '')[:200],
                'timestamp': msg.get('timestamp', 0),
                'escalation_score': msg.get('escalation_score', 0),
            }
            for msg in self._window
        ]
        context_summary = ' | '.join(
            f'[{msg.get("region", "?")}] {msg.get("content", "")[:100]}'
            for msg in self._window
        )
        await self.publish_escalation(score=score, context=context_summary, messages=recent_messages)
        logger.info('Escalation published (score=%.3f)', score)

    # ── Event-driven processing ───────────────────────────────────────

    async def _on_bus_event(self, message: dict[str, Any]) -> None:
        """Process a single bus message through Mamba and update routing state.

        Each bus message is added to the escalation window and fed through the
        Mamba model. The output token probabilities are scanned for priority-
        associated words, producing a signal that is blended into the running
        Mamba priority via EMA.

        If the combined score exceeds the escalation threshold (and cooldown
        has elapsed), an escalation is triggered.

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

        # Add to escalation window (same as tick-based thalamus)
        self._window.append(message)

        # Format the bus message as text for Mamba input
        text = f'[{region}] {content}'
        escalation = message.get('escalation_score', 0.0)
        if escalation > 0.0:
            text += f' (escalation: {escalation:.2f})'

        # Forward through Mamba and get output token probabilities
        result = await self._forward(text)
        top_tokens = result.get('top_tokens', [])

        # Extract priority signal from output logits
        priority_signal = extract_priority_from_logits(top_tokens)

        # Blend with running Mamba priority via EMA
        if priority_signal is not None:
            alpha = self._ema_alpha
            self._mamba_priority += (priority_signal - self._mamba_priority) * alpha
            self._mamba_priority = max(0.0, min(1.0, self._mamba_priority))

        # Compute combined score
        window_score = self._compute_weighted_score()
        combined_score = self._compute_combined_score(window_score)

        # Check for escalation
        now = time.time()
        in_cooldown = (now - self._last_nudge_time) < self._cooldown

        if combined_score > self._escalation_threshold and not in_cooldown:
            await self._trigger_escalation(combined_score)
            self._last_nudge_time = now
            bus_content = (
                f'ESCALATION TRIGGERED: score={combined_score:.3f} > threshold={self._escalation_threshold}'
            )
            logger.info(bus_content)
        elif combined_score > self._escalation_threshold and in_cooldown:
            remaining = self._cooldown - (now - self._last_nudge_time)
            bus_content = (
                f'Escalation suppressed (cooldown {remaining:.0f}s remaining): score={combined_score:.3f}'
            )
            logger.debug(bus_content)
        else:
            bus_content = f'Monitoring: escalation_score={combined_score:.3f}'

        # Publish updated routing state to bus
        await self._bus.publish(
            region=self.name,
            content=bus_content,
            escalation_score=combined_score,
            metadata={
                'window_size': len(self._window),
                'in_cooldown': in_cooldown,
                'window_score': window_score,
                'mamba_priority': self._mamba_priority,
                'hidden_norm': result.get('hidden_norm', 0.0),
            },
        )

    # ── Maintenance tick ──────────────────────────────────────────────

    async def _maintenance_tick(self) -> None:
        """Periodic maintenance: persist state, checkpoint, heartbeat.

        Called every maintenance_interval seconds (default 60s).
        """
        await self._persist_state()

        # Parent handles checkpoint + heartbeat
        await super()._maintenance_tick()

    # ── State persistence ─────────────────────────────────────────────

    async def _persist_state(self) -> None:
        """Persist current thalamus state to DB and JSON file."""
        state = {
            'last_nudge_time': self._last_nudge_time,
            'mamba_priority': self._mamba_priority,
            'window_size': len(self._window),
            'escalation_threshold': self._escalation_threshold,
            'window_messages': [
                {
                    'region': msg.get('region', ''),
                    'content': msg.get('content', '')[:200],
                    'timestamp': msg.get('timestamp', 0),
                    'escalation_score': msg.get('escalation_score', 0),
                }
                for msg in self._window
            ],
            'last_updated': time.time(),
        }
        await self.save_state(state)
        state_path = settings.AGENT_STATE_DIR / 'thalamus_state.json'
        try:
            await asyncio.to_thread(save_json_atomic, state_path, state)
        except OSError as e:
            logger.warning('Failed to write thalamus_state.json: %s', e)
