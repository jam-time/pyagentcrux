"""Thalamus -- escalation gate region.

Monitors bus messages, computes recency-weighted escalation scores,
and triggers Escalation records when the score exceeds threshold.
Only runs in full mode. No inference needed.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any

from apps.brain.region import BaseRegion

logger = logging.getLogger(__name__)

_DEFAULT_WINDOW_SIZE = 10
_DEFAULT_COOLDOWN = 300.0


class Thalamus(BaseRegion):

    name = 'thalamus'
    default_tick_interval = 15.0
    requires_model = False
    modes = ('full',)

    def __init__(self, model: Any, gpu_device: str, bus: Any, config: dict[str, Any]) -> None:
        super().__init__(model=model, gpu_device=gpu_device, bus=bus, config=config)
        self._window_size: int = int(self._thresholds.get('window_size', _DEFAULT_WINDOW_SIZE))
        self._cooldown: float = self._thresholds.get('cooldown', _DEFAULT_COOLDOWN)
        self._window: deque[dict[str, Any]] = deque(maxlen=self._window_size)
        self._last_nudge_time: float = 0.0

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        for msg in recent_messages:
            self._window.append(msg)

        if not self._window:
            return None

        weighted_score = self._compute_weighted_score()
        threshold = self._config.get('escalation_threshold', 0.75)
        now = time.time()
        in_cooldown = (now - self._last_nudge_time) < self._cooldown

        if weighted_score > threshold and not in_cooldown:
            await self._trigger_escalation(weighted_score)
            self._last_nudge_time = now
            content = f'ESCALATION TRIGGERED: score={weighted_score:.3f} > threshold={threshold}'
            logger.info(content)
        elif weighted_score > threshold and in_cooldown:
            remaining = self._cooldown - (now - self._last_nudge_time)
            content = f'Escalation suppressed (cooldown {remaining:.0f}s remaining): score={weighted_score:.3f}'
            logger.debug(content)
        else:
            content = f'Monitoring: escalation_score={weighted_score:.3f}'

        return self._make_message(
            content,
            escalation_score=weighted_score,
            metadata={'window_size': len(self._window), 'in_cooldown': in_cooldown},
        )

    def _compute_weighted_score(self) -> float:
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

    async def _trigger_escalation(self, score: float) -> None:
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
