"""Base class for continuous brain regions powered by Mamba SSMs.

ContinuousRegion replaces the tick-based sleep-poll loop with event-driven
bus processing and persistent neural hidden state. The Mamba model runs on
a dedicated GPU and maintains real continuous state between inputs.
"""
from __future__ import annotations

import asyncio
import logging
import time as _time
from abc import abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from apps.brain.bus import MessageBus
from apps.brain.region import BaseRegion

__all__ = ['ContinuousRegion']

logger = logging.getLogger(__name__)

DEFAULT_MAINTENANCE_INTERVAL: float = 60.0
DEFAULT_CHECKPOINT_SUBDIR: str = 'checkpoints'


class ContinuousRegion(BaseRegion):
    """Event-driven brain region backed by a Mamba SSM instead of Ollama.

    Subclasses implement ``_on_bus_event()`` for reactive processing and
    ``_maintenance_tick()`` for periodic decay/housekeeping.  The base
    ``_run()`` loop subscribes to the bus, dispatches events, and runs
    maintenance on a configurable interval.

    The engine discovers this just like any other BaseRegion -- it has a
    ``name``, ``modes``, ``requires_model`` (False), and accepts the same
    ``(model, gpu_device, bus, config)`` constructor signature.
    """

    requires_model: bool = False
    is_continuous: bool = True

    def __init__(
        self,
        model: Any,
        gpu_device: str,
        bus: MessageBus,
        config: dict[str, Any],
        *,
        model_name: str = '',
        device: str = 'cuda:1',
    ) -> None:
        super().__init__(model=model, gpu_device=gpu_device, bus=bus, config=config)
        self.model_name: str = model_name
        self.device: str = device
        self._mamba_model: Any = None
        self._mamba_cache: Any = None
        self._tokenizer: Any = None
        self._messages_processed: int = 0
        self._maintenance_interval: float = self._thresholds.get(
            'maintenance_interval', DEFAULT_MAINTENANCE_INTERVAL,
        )
        self._event_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    # ── Lifecycle ─────────────────────────────────────────────────────

    async def on_start(self) -> None:
        """Load Mamba model and restore cached hidden state."""
        await super().on_start()

        try:
            from apps.brain import mamba_backend
        except ImportError as e:
            logger.error(
                'mamba_backend not available for region %s: %s', self.name, e,
            )
            raise

        self._mamba_model, self._tokenizer, self._mamba_cache = await asyncio.to_thread(
            mamba_backend.load_mamba, self.model_name, self.device,
        )

        checkpoint_path = self._checkpoint_path()
        if checkpoint_path.exists():
            self._mamba_cache = await asyncio.to_thread(
                mamba_backend.restore_cache, checkpoint_path, self.device,
            )
            logger.info(
                'Region %s restored Mamba cache from %s', self.name, checkpoint_path,
            )
        else:
            logger.info('Region %s starting with fresh Mamba state', self.name)

        logger.info(
            'ContinuousRegion %s started (model=%s, device=%s)',
            self.name, self.model_name, self.device,
        )

    async def on_stop(self) -> None:
        """Checkpoint hidden state and release GPU memory."""
        try:
            await self._checkpoint()
        except Exception:
            logger.exception('Region %s failed to checkpoint on stop', self.name)

        # Release GPU tensors
        self._mamba_model = None
        self._mamba_cache = None
        self._tokenizer = None

        await super().on_stop()

    # ── Main loop (replaces BaseRegion._run) ──────────────────────────

    async def _run(self) -> None:
        """Event-driven main loop with periodic maintenance.

        Subscribes to all bus messages (wildcard), enqueues them, and
        processes them as they arrive.  Runs ``_maintenance_tick()``
        on a configurable interval alongside event processing.
        """
        # Subscribe to all bus messages -- the callback enqueues for
        # ordered processing within our own task.
        self._bus.subscribe('*', self._enqueue_event)

        try:
            last_maintenance = _time.time()

            while self._running:
                # Calculate how long until the next maintenance tick
                elapsed = _time.time() - last_maintenance
                timeout = max(0.1, self._maintenance_interval - elapsed)

                try:
                    message = await asyncio.wait_for(
                        self._event_queue.get(), timeout=timeout,
                    )
                except TimeoutError:
                    message = None

                if not self._running:
                    break

                if message is not None:
                    try:
                        await self._on_bus_event(message)
                        self._error_backoff = 5.0
                        await self._save_health(healthy=True)
                    except Exception as e:
                        logger.exception(
                            'Error in %s._on_bus_event (backoff=%.0fs)',
                            self.name, self._error_backoff,
                        )
                        await self._save_health(healthy=False, error=str(e))
                        try:
                            await self._bus.publish(
                                region='system.error',
                                content=f'{self.name}: {e}',
                                escalation_score=0.8,
                                metadata={'region': self.name, 'error': str(e)},
                            )
                        except Exception:
                            logger.warning(
                                'Could not publish error event to bus for %s',
                                self.name, exc_info=True,
                            )
                        await asyncio.sleep(self._error_backoff)
                        self._error_backoff = min(self._error_backoff * 2, 300.0)

                # Check if maintenance is due
                if (_time.time() - last_maintenance) >= self._maintenance_interval:
                    try:
                        await self._maintenance_tick()
                        self._tick_count += 1
                        last_maintenance = _time.time()
                    except Exception:
                        logger.exception(
                            'Error in %s._maintenance_tick', self.name,
                        )

        except asyncio.CancelledError:
            pass

    async def _enqueue_event(self, message: dict[str, Any]) -> None:
        """Bus subscriber callback -- enqueue message for ordered processing."""
        await self._event_queue.put(message)

    # ── Abstract / overridable hooks ──────────────────────────────────

    @abstractmethod
    async def _on_bus_event(self, message: dict[str, Any]) -> None:
        """Process a single bus message through the Mamba model.

        Subclasses must implement this. Receives each bus message as it
        arrives and should process it through the SSM, updating internal
        state and optionally publishing results to the bus.

        Args:
            message: A bus message dict with region, content, timestamp,
                     escalation_score, and metadata keys.
        """
        ...

    async def _maintenance_tick(self) -> None:
        """Periodic maintenance: decay, baseline drift, checkpoint.

        Called every ``_maintenance_interval`` seconds (default 60s).
        Subclasses should override to add decay logic, then call
        ``await super()._maintenance_tick()`` for checkpoint + heartbeat.
        """
        await self._checkpoint()
        await self._bus.publish(
            region=self.name,
            content='heartbeat',
            escalation_score=0.0,
            metadata={
                'heartbeat': True,
                'messages_processed': self._messages_processed,
                'last_tick_at': datetime.now(UTC).isoformat(),
            },
        )

    # ── Mamba convenience methods ─────────────────────────────────────

    async def _forward(self, text: str) -> dict[str, Any]:
        """Tokenize and forward text through the Mamba model.

        Args:
            text: Input text to process through the SSM.

        Returns:
            Dict with model outputs (logits, hidden state info, etc.)
            as returned by ``mamba_backend.forward_step()``.

        Raises:
            RuntimeError: If the Mamba model is not loaded.
        """
        if self._mamba_model is None:
            raise RuntimeError(
                f'Region {self.name}: Mamba model not loaded -- was on_start() called?'
            )

        from apps.brain import mamba_backend

        result = await asyncio.to_thread(
            mamba_backend.forward_step,
            self._mamba_model,
            self._tokenizer,
            self._mamba_cache,
            text,
        )
        self._messages_processed += 1
        return result

    async def _checkpoint(self) -> None:
        """Save Mamba hidden state to disk.

        Checkpoint path is determined by config
        ``brain.continuous.checkpoint_dir / {region_name}.pt``.
        """
        if self._mamba_cache is None:
            logger.debug('Region %s: no cache to checkpoint', self.name)
            return

        from apps.brain import mamba_backend

        checkpoint_path = self._checkpoint_path()
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(
            mamba_backend.checkpoint_cache, self._mamba_cache, checkpoint_path,
        )
        logger.debug('Region %s checkpointed to %s', self.name, checkpoint_path)

    def _checkpoint_path(self) -> Path:
        """Compute the checkpoint file path for this region."""
        continuous_config = self._config.get('brain', {}).get('continuous', {})
        checkpoint_dir = continuous_config.get('checkpoint_dir', '')
        if checkpoint_dir:
            base = Path(checkpoint_dir)
        else:
            state_dir = self._config.get('state_dir', '')
            base = (
                Path(state_dir) / DEFAULT_CHECKPOINT_SUBDIR
                if state_dir
                else Path.home() / '.pyagentcrux' / DEFAULT_CHECKPOINT_SUBDIR
            )
        return base / f'{self.name}.pt'

    # ── _process is not used but satisfies the ABC ────────────────────

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Not used by continuous regions -- event processing happens via _on_bus_event.

        This implementation exists solely to satisfy the BaseRegion ABC.
        The ``_run()`` override never calls it.
        """
        return None
