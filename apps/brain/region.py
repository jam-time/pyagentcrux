"""Abstract base class for Django-aware brain regions."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time as _time
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

from asgiref.sync import sync_to_async
from django.conf import settings
from django.utils import timezone

from apps.brain.bus import MessageBus
from apps.brain.models import Escalation, RegionState

logger = logging.getLogger(__name__)


def _classify_inference_error(exc: Exception) -> str:
    """Classify an inference exception into a short error type tag."""
    exc_type = type(exc).__name__.lower()
    exc_msg = str(exc).lower()

    if 'timeout' in exc_type or 'timeout' in exc_msg:
        return 'timeout'
    if any(tok in exc_type for tok in ('connection', 'connect', 'refused', 'reset')):
        return 'connection'
    if any(tok in exc_msg for tok in ('connection', 'connect', 'refused', 'reset')):
        return 'connection'
    if any(tok in exc_type for tok in ('http', 'status', 'server')):
        return 'http'
    if any(tok in exc_msg for tok in ('http', '500', '502', '503', '504')):
        return 'http'
    return 'unknown'


class BaseRegion(ABC):
    """Abstract base for a brain region plugin.

    Subclasses must set ``name`` and implement ``_process()``.
    The base class handles the async tick loop, bus draining,
    ORM state persistence, and graceful shutdown.
    """

    name: str = ''
    default_tick_interval: float = 60.0
    tick_timeout: float = 120.0
    requires_model: bool = True
    modes: tuple[str, ...] = ('low_op', 'full')

    def __init__(
        self,
        model: Any,
        gpu_device: str,
        bus: MessageBus,
        config: dict[str, Any],
    ) -> None:
        if not self.name:
            raise ValueError(f'{type(self).__name__} must define a non-empty name attribute')
        self._model = model
        self._gpu_device = gpu_device
        self._bus = bus
        self._config = config
        self._thresholds: dict[str, Any] = (
            config.get('brain', {}).get('thresholds', {}).get(self.name, {})
        )
        self._running = False
        self._tick_count = 0
        self._task: asyncio.Task[None] | None = None
        self._last_tick_ts: float = _time.time()
        self._error_backoff: float = 5.0

    async def start(self) -> None:
        """Start the region's tick loop as a background task."""
        self._running = True
        await self.on_start()
        self._task = asyncio.create_task(self._run(), name=f'region-{self.name}')
        logger.info('Region %s started (tick=%.0fs, gpu=%s)', self.name, self.default_tick_interval, self._gpu_device)

    async def stop(self) -> None:
        """Stop the region's tick loop and run cleanup."""
        self._running = False
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        await self.on_stop()
        logger.info('Region %s stopped', self.name)

    @abstractmethod
    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Process recent bus messages and optionally produce a new message."""
        ...

    async def _run(self) -> None:
        """Main tick loop: fetch recent bus messages, call _process, publish result."""
        try:
            first_tick = True
            while self._running:
                try:
                    if first_tick:
                        first_tick = False
                    else:
                        await asyncio.sleep(self.default_tick_interval)
                        if not self._running:
                            break
                    recent = await self._bus.get_recent(since=self._last_tick_ts, limit=50)
                    self._last_tick_ts = _time.time()
                    result = await asyncio.wait_for(
                        self._process(recent), timeout=self.tick_timeout,
                    )
                    if result:
                        meta = result.get('metadata') or {}
                        meta['last_tick_at'] = datetime.now(UTC).isoformat()
                        # Mark inference_success unless the region already set it
                        # (regions that catch their own inference errors set error/inference_error flags)
                        if 'inference_success' not in meta:
                            has_error = meta.get('error') or meta.get('inference_error') or meta.get('parse_error')
                            meta['inference_success'] = not bool(has_error)
                        result['metadata'] = meta
                        await self._bus.publish(**result)
                    self._tick_count += 1
                    self._error_backoff = 5.0
                    await self._save_health(healthy=True)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.exception('Error in region %s (backoff=%.0fs)', self.name, self._error_backoff)
                    await self._save_health(healthy=False, error=str(e))
                    try:
                        await self._bus.publish(
                            region='system.error',
                            content=f'{self.name}: {e}',
                            escalation_score=0.8,
                            metadata={'region': self.name, 'error': str(e)},
                        )
                    except Exception:
                        logger.warning('Could not publish error event to bus for %s', self.name, exc_info=True)
                    await asyncio.sleep(self._error_backoff)
                    self._error_backoff = min(self._error_backoff * 2, 60.0)  # Cap at 60s, not 300s
        except asyncio.CancelledError:
            pass

    async def save_state(self, state: dict[str, Any]) -> None:
        """Persist region state to Django ORM."""
        await sync_to_async(RegionState.objects.update_or_create)(
            region=self.name,
            defaults={
                'state': state,
                'last_tick': timezone.now(),
                'tick_count': self._tick_count,
            },
        )

    async def load_state(self) -> dict[str, Any]:
        """Load persisted region state from Django ORM."""
        def _load() -> dict[str, Any]:
            try:
                return RegionState.objects.get(region=self.name).state
            except RegionState.DoesNotExist:
                return {}

        return await sync_to_async(_load)()

    async def publish_escalation(
        self,
        score: float,
        context: str,
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        """Create an escalation record in the database."""
        await sync_to_async(Escalation.objects.create)(
            triggered_by=self.name,
            escalation_score=score,
            context_summary=context,
            recent_messages=messages or [],
        )

    async def _save_health(self, healthy: bool, error: str = '') -> None:
        """Update region health status in the database."""
        def _update() -> None:
            obj, created = RegionState.objects.get_or_create(
                region=self.name,
                defaults={
                    'is_healthy': healthy,
                    'last_tick': timezone.now(),
                    'tick_count': self._tick_count,
                    'error_count': 0 if healthy else 1,
                },
            )
            if not created:
                obj.is_healthy = healthy
                obj.last_tick = timezone.now()
                obj.tick_count = self._tick_count
                obj.error_count = 0 if healthy else obj.error_count + 1
                obj.save(update_fields=['is_healthy', 'last_tick', 'tick_count', 'error_count'])

        await sync_to_async(_update)()

    async def notify_operator(self, text: str) -> None:
        """Send a notification message to the operator via the bus.

        Publishes to the 'system.notify' topic so the pulse engine (or any
        other subscriber) can handle delivery without the brain coupling
        directly to pulse internals.
        """
        await self._bus.publish(
            region='system.notify',
            content=text,
            metadata={'sender': self.name},
        )

    async def notify_self(self, text: str) -> None:
        """Inject a notification directly into the agent session (not SMS).

        Publishes to 'system.inject' so the pulse engine injects the text
        into the active Claude Code session. Use for self-diagnostics and
        health alerts that the agent should act on.
        """
        await self._bus.publish(
            region='system.inject',
            content=text,
            metadata={'sender': self.name},
        )

    @property
    def task(self) -> asyncio.Task[None] | None:
        return self._task

    @staticmethod
    def _read_persona_file(path) -> str:
        """Read a persona file if it exists, return empty string otherwise."""
        if path and path.exists():
            return path.read_text(encoding='utf-8').strip()
        return ''

    def _with_persona(self, functional_prompt: str) -> str:
        """Build dynamic persona from seed traits + living identity + touchstones."""
        agent_name = self._config.get('agent_name', 'Agent')
        operator_name = self._config.get('operator_name', 'Operator')
        seed = self._config.get('identity', {})
        seed = seed.get('seed', {}) if isinstance(seed, dict) else {}

        header = f'You are {agent_name}'
        header += f', in a {seed["relationship"]} with {operator_name}.' if seed.get('relationship') else '.'

        parts = [header]
        if seed.get('core_personality'):
            parts.append(f'Personality: {seed["core_personality"].strip()}')
        for attr in ('LIVING_IDENTITY_PATH', 'TOUCHSTONES_PATH'):
            text = self._read_persona_file(getattr(settings, attr, None))
            if text:
                parts.append(text)

        persona = '\n'.join(parts)
        return f'{persona}\n\n{functional_prompt}'

    # ── Shared message builders ──────────────────────────────────────

    def _make_message(
        self,
        content: str,
        escalation_score: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a standard bus message dict with region name auto-filled."""
        return {
            'region': self.name,
            'content': content,
            'escalation_score': escalation_score,
            'metadata': metadata or {},
        }

    def _error_result(self, reason: str) -> dict[str, Any]:
        """Build a standard error return from _process()."""
        return self._make_message(reason, escalation_score=0.0, metadata={'error': True})

    def _skip_result(self, reason: str) -> dict[str, Any]:
        """Build a standard skip return from _process()."""
        return self._make_message(reason, escalation_score=0.0, metadata={'skipped': True, 'reason': reason})

    # ── Shared bus helpers ─────────────────────────────────────────

    @staticmethod
    def _latest_from_region(messages: list[dict[str, Any]], region: str) -> dict[str, Any] | None:
        """Return the most recent bus message from a given region, or None."""
        return next((m for m in reversed(messages) if m.get('region') == region), None)

    def _is_region_fresh(self, region: str, max_age_seconds: float = 600.0) -> bool:
        """Check if a region's data is fresh enough to use."""
        return self._bus.is_fresh(region, max_age_seconds=max_age_seconds)

    # ── Shared inference helper ────────────────────────────────────

    _INFERENCE_BACKOFF_SCHEDULE: tuple[float, ...] = (5.0, 10.0, 20.0, 40.0, 60.0)

    async def _call_inference(
        self,
        prompt: str,
        system: str,
        model: str,
        fmt: str = 'json',
        retry: bool = False,
    ) -> str | None:
        """Unified inference call with optional exponential backoff retry.

        When ``retry=True``, retries indefinitely with backoff (5s to 60s cap)
        and publishes ``inference_error`` / ``inference_recovered`` bus messages
        so metacognition can detect API-down patterns.

        When ``retry=False`` (default), returns None on first failure.
        Individual regions opt into retry when they need to block until
        inference succeeds (e.g., critical-path calls). The region tick
        loop already provides outer-level retry for routine calls.

        Args:
            prompt: The user/region prompt text.
            system: The system prompt.
            model: Model name to use for inference.
            fmt: Response format (``'json'`` or ``'text'``).
            retry: If True, retry indefinitely on failure. If False,
                   return None on first failure (default).

        Returns:
            The raw response string, or None on failure (only when retry=False).
        """
        attempt = 0
        failure_start: float | None = None

        while True:
            try:
                result = await self._model.generate(
                    prompt=prompt,
                    system=system,
                    model=model,
                    format=fmt,
                )
                # If we recovered from a previous failure, publish recovery
                if failure_start is not None:
                    downtime = _time.time() - failure_start
                    logger.info('%s inference recovered after %.1fs', self.name, downtime)
                    try:
                        await self._bus.publish(
                            region=self.name,
                            content=f'{self.name} inference recovered',
                            escalation_score=0.0,
                            metadata={
                                'inference_recovered': True,
                                'region': self.name,
                                'downtime_s': round(downtime, 1),
                            },
                        )
                    except Exception:
                        logger.warning('%s could not publish inference recovery event', self.name, exc_info=True)
                return result

            except Exception as exc:
                error_type = _classify_inference_error(exc)
                logger.warning(
                    '%s inference failed (attempt %d, type=%s): %s',
                    self.name, attempt + 1, error_type, exc,
                )

                # Publish inference error to bus for metacognition tracking
                try:
                    await self._bus.publish(
                        region=self.name,
                        content=f'{self.name} inference error: {error_type}',
                        escalation_score=0.3,
                        metadata={
                            'inference_error': True,
                            'error_type': error_type,
                            'region': self.name,
                            'attempt': attempt + 1,
                        },
                    )
                except Exception:
                    logger.warning('%s could not publish inference error event', self.name, exc_info=True)

                if not retry:
                    return None

                if failure_start is None:
                    failure_start = _time.time()

                backoff_idx = min(attempt, len(self._INFERENCE_BACKOFF_SCHEDULE) - 1)
                delay = self._INFERENCE_BACKOFF_SCHEDULE[backoff_idx]
                logger.info('%s retrying inference in %.0fs', self.name, delay)
                await asyncio.sleep(delay)
                attempt += 1

    async def on_start(self) -> None:  # noqa: B027
        """Hook called before the tick loop starts. Override in subclasses."""

    async def on_stop(self) -> None:  # noqa: B027
        """Hook called after the tick loop stops. Override in subclasses."""
