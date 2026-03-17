"""Brain engine orchestrator."""
from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import Any

from asgiref.sync import sync_to_async
from django.conf import settings
from django.db import transaction
from django.utils import timezone

from apps.brain.bus import MessageBus
from apps.brain.inference import get_inference_backend
from apps.brain.loader import discover_regions
from apps.brain.models import BrainMode, Escalation
from apps.brain.region import BaseRegion
from apps.core import agent_config

logger = logging.getLogger(__name__)

MODE_LOW_OP = 'low_op'
MODE_FULL = 'full'
PRUNE_INTERVAL = 3600
PRUNE_MAX_AGE_HOURS = 24

_EXPECTED_KEYS: list[tuple[list[str], type | None]] = [
    (['agent_name'], str),
    (['operator_name'], str),
    (['identity'], dict),
    (['identity', 'seed'], dict),
    (['identity', 'seed', 'core_personality'], str),
    (['controllers'], list),
    (['social_cortex'], dict),
    (['social_cortex', 'outreach_preferences'], list),
    (['inference'], dict),
    (['inference', 'backend'], str),
    (['models'], dict),
    (['models', 'pfc'], str),
    (['paths', 'agent_dir'], str),
    (['hubitat'], dict),
]


def _validate_config(config: dict[str, Any]) -> None:
    """Check that expected config keys are present and log warnings for missing ones.

    This is diagnostic only -- missing keys produce warnings but never block startup.
    Nested dicts are walked manually via dict.get() to avoid AttributeError on plain dicts.

    Args:
        config: The merged config dict produced by ``BrainEngine._get_config()``.
    """
    for key_path, expected_type in _EXPECTED_KEYS:
        node = config
        missing = False
        for i, segment in enumerate(key_path):
            if not isinstance(node, dict):
                dotted = '.'.join(key_path[:i])
                logger.warning(
                    'Config validation: expected %s to be a dict but got %s -- cannot check %s',
                    dotted,
                    type(node).__name__,
                    '.'.join(key_path),
                )
                missing = True
                break
            child = node.get(segment)
            if child is None:
                logger.warning('Config validation: missing key %s', '.'.join(key_path[:i + 1]))
                missing = True
                break
            node = child

        if missing:
            continue

        if expected_type is not None and not isinstance(node, expected_type):
            logger.warning(
                'Config validation: %s should be %s but got %s',
                '.'.join(key_path),
                expected_type.__name__,
                type(node).__name__,
            )


class BrainEngine:
    """Orchestrates brain regions on the message bus.

    Discovers region plugins, filters by mode, creates instances
    with the inference backend, and runs them as concurrent async tasks.
    """

    _active_bus: MessageBus | None = None

    def __init__(self, mode: str = MODE_FULL) -> None:
        self.mode = mode
        self.bus = MessageBus()
        self.regions: dict[str, BaseRegion] = {}
        self.inference = get_inference_backend()
        self._running = False
        self._tasks: list[asyncio.Task[None]] = []

    @classmethod
    def get_bus(cls) -> MessageBus | None:
        """Return the active brain message bus, if a BrainEngine is running."""
        return cls._active_bus

    async def start(self) -> None:
        """Discover regions, initialize them, and create background tasks.

        Call ``run_forever()`` after this to block until shutdown.
        """
        region_classes = discover_regions()
        config = self._get_config()
        _validate_config(config)

        # Continuous brain config for Mamba SSM regions
        continuous_cfg = config.get('brain', {}).get('continuous', {})
        continuous_models = continuous_cfg.get('models', {})
        continuous_device = continuous_cfg.get('device', 'cuda:1')

        for name, cls in region_classes.items():
            if self.mode not in cls.modes:
                logger.info('Region %s does not run in %s mode, skipping', name, self.mode)
                continue

            model = self.inference if cls.requires_model else None
            kwargs: dict[str, str] = {}
            if getattr(cls, 'is_continuous', False):
                kwargs['model_name'] = continuous_models.get(name, 'state-spaces/mamba-130m-hf')
                kwargs['device'] = continuous_device
            region = cls(model=model, gpu_device='cpu', bus=self.bus, config=config, **kwargs)
            self.regions[name] = region

        self._running = True
        BrainEngine._active_bus = self.bus
        await self._persist_mode()

        for region in self.regions.values():
            await region.start()

        self._tasks = [region.task for region in self.regions.values() if region.task is not None]
        self._tasks.append(asyncio.create_task(self._prune_loop(), name='bus-pruner'))
        self._tasks.append(asyncio.create_task(self._staleness_monitor(), name='staleness-monitor'))

        logger.info('Brain engine started: mode=%s, regions=[%s]', self.mode, ', '.join(sorted(self.regions)))

    async def run_forever(self) -> None:
        """Block until all region tasks complete or are cancelled."""
        if not self._tasks:
            logger.warning('run_forever() called with no tasks — was start() called first?')
            return
        try:
            results = await asyncio.gather(*self._tasks, return_exceptions=True)
            for i, result in enumerate(results):
                if isinstance(result, Exception) and not isinstance(result, asyncio.CancelledError):
                    logger.error('Brain task %s crashed: %s', self._tasks[i].get_name(), result)
        except asyncio.CancelledError:
            pass

    async def stop(self) -> None:
        """Stop all regions and clean up resources."""
        self._running = False
        BrainEngine._active_bus = None
        for region in self.regions.values():
            await region.stop()
        for task in self._tasks:
            if not task.done():
                task.cancel()
        await self.inference.close()
        logger.info('Brain engine stopped')

    async def switch_mode(self, new_mode: str) -> None:
        """Switch the brain operating mode. Requires restart for effect on running regions."""
        old_mode = self.mode
        if new_mode != old_mode:
            logger.warning('Mode switch %s -> %s takes effect on next restart', old_mode, new_mode)
        self.mode = new_mode
        await self._persist_mode()
        logger.info('Brain mode persisted: %s -> %s', old_mode, new_mode)

    async def _persist_mode(self) -> None:
        """Update BrainMode so the dashboard reflects the current mode."""

        def _update() -> None:
            with transaction.atomic():
                BrainMode.objects.select_for_update().filter(is_current=True).update(is_current=False)
                BrainMode.objects.create(mode=self.mode, is_current=True)
                stale_ids = list(
                    BrainMode.objects.filter(is_current=False)
                    .order_by('-created_at')
                    .values_list('id', flat=True)[10:]
                )
                if stale_ids:
                    BrainMode.objects.filter(id__in=stale_ids).delete()

        await sync_to_async(_update)()
        logger.info('BrainMode persisted: %s', self.mode)

    async def _prune_loop(self) -> None:
        """Periodically prune old bus messages and consumed escalations."""
        try:
            while self._running:
                await asyncio.sleep(PRUNE_INTERVAL)
                if self._running:
                    await self.bus.prune(max_age_hours=PRUNE_MAX_AGE_HOURS)
                    await self._prune_escalations()
        except asyncio.CancelledError:
            pass

    async def _staleness_monitor(self) -> None:
        """Periodically check if any region has gone silent for 2x its expected tick interval."""
        try:
            # Grace period after startup: regions need time to load models,
            # warm ChromaDB, and complete first tick before we alert.
            await asyncio.sleep(300.0)
            while self._running:
                for name, region in self.regions.items():
                    # LLM-dependent and continuous regions get a longer leash (5x tick)
                    # because Ollama can queue and Mamba checkpoints cause gaps.
                    multiplier = 5.0 if (region.requires_model or getattr(region, 'is_continuous', False)) else 2.0
                    max_age = region.default_tick_interval * multiplier
                    age = self.bus.get_region_age(name)
                    # Some regions (hippocampus) write state but don't publish
                    # bus messages frequently. If bus age looks stale, check
                    # RegionState.updated_at as a more reliable heartbeat.
                    if age is None or age > max_age:
                        from apps.brain.models import RegionState
                        rs = await sync_to_async(
                            lambda n=name: RegionState.objects.filter(region=n).first()
                        )()
                        if rs and rs.updated_at:
                            state_age = (timezone.now() - rs.updated_at).total_seconds()
                            # Use the fresher of bus age and state age
                            if age is None or state_age < age:
                                age = state_age
                    if age is not None and age > max_age:
                        logger.warning(
                            'Region %s appears stale: last published %.0fs ago (expected interval: %.0fs)',
                            name, age, region.default_tick_interval,
                        )
                await asyncio.sleep(60.0)
        except asyncio.CancelledError:
            pass

    async def _prune_escalations(self) -> None:
        """Remove consumed escalations older than 24 hours."""

        def _delete() -> int:
            cutoff = timezone.now() - timedelta(hours=24)
            deleted, _ = Escalation.objects.filter(consumed=True, consumed_at__lt=cutoff).delete()
            return deleted

        count = await sync_to_async(_delete)()
        if count:
            logger.info('Pruned %d consumed escalations', count)

    def _get_config(self) -> dict[str, Any]:
        """Build config dict from Django settings and external agent config."""
        config: dict[str, Any] = {
            'state_dir': str(getattr(settings, 'PYAGENTCRUX_STATE_DIR', '~/.pyagentcrux')),
            'mode': self.mode,
            'operator_name': getattr(settings, 'PYAGENTCRUX_OPERATOR_NAME', 'Operator'),
            'ollama_url': getattr(settings, 'PYAGENTCRUX_OLLAMA_URL', 'http://localhost:11434'),
            'escalation_threshold': getattr(settings, 'PYAGENTCRUX_ESCALATION_THRESHOLD', 0.75),
            'hubitat_url': getattr(settings, 'PYAGENTCRUX_HUBITAT_URL', ''),
            'hubitat_token': getattr(settings, 'PYAGENTCRUX_HUBITAT_TOKEN', ''),
            'kb_url': getattr(settings, 'PYAGENTCRUX_KB_URL', 'http://localhost:5765/search'),
        }
        # Merge external agent config (persona, interests, switch labels, etc.)
        config.update(agent_config.load())
        return config
