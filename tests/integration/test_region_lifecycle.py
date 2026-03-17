"""Integration tests for region lifecycle — startup, ticking, error recovery, staleness.

Exercises the full BaseRegion lifecycle from creation through multiple ticks,
verifying bus publication, state persistence, error backoff/recovery, and
staleness detection via the bus freshness API.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock

import pytest

from apps.brain.bus import MessageBus
from apps.brain.region import BaseRegion


# ---------------------------------------------------------------------------
# Stub regions
# ---------------------------------------------------------------------------

class LifecycleRegion(BaseRegion):
    """Region that tracks its lifecycle events and publishes on every tick."""

    name = 'lifecycle_region'
    default_tick_interval = 0.05
    requires_model = False
    modes = ('low_op', 'full')

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.started = False
        self.stopped = False
        self.process_count = 0

    async def on_start(self) -> None:
        self.started = True

    async def on_stop(self) -> None:
        self.stopped = True

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        self.process_count += 1
        return {
            'region': self.name,
            'content': f'lifecycle tick {self.process_count}',
            'escalation_score': 0.0,
            'metadata': {'tick_number': self.process_count},
        }


class FailThenRecoverRegion(BaseRegion):
    """Region that raises on the first N ticks, then succeeds."""

    name = 'fail_recover_region'
    default_tick_interval = 0.05
    requires_model = False
    modes = ('low_op', 'full')

    def __init__(self, fail_count: int = 1, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.process_count = 0
        self._fail_count = fail_count

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        self.process_count += 1
        if self.process_count <= self._fail_count:
            raise RuntimeError(f'Intentional failure on tick {self.process_count}')
        return {
            'region': self.name,
            'content': f'recovered on tick {self.process_count}',
            'escalation_score': 0.0,
            'metadata': {},
        }


class SilentRegion(BaseRegion):
    """Region that publishes once then goes silent (returns None)."""

    name = 'silent_region'
    default_tick_interval = 0.05
    requires_model = False
    modes = ('low_op', 'full')

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.process_count = 0

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        self.process_count += 1
        if self.process_count == 1:
            return {
                'region': self.name,
                'content': 'first and only tick',
                'escalation_score': 0.0,
                'metadata': {},
            }
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _patch_bus_get_recent(bus: MessageBus) -> None:
    """Patch bus.get_recent to read from in-memory buffer instead of ORM."""
    async def _get_recent_from_buffer(
        region: str | None = None,
        limit: int = 20,
        since: float | None = None,
    ) -> list[dict[str, Any]]:
        async with bus._buffer_lock:
            messages = list(bus._message_buffer)
        if region is not None:
            messages = [m for m in messages if m['region'] == region]
        if since is not None:
            messages = [m for m in messages if m['timestamp'] >= since]
        return messages[-limit:]

    bus.get_recent = _get_recent_from_buffer  # type: ignore[method-assign]


def _make_region(
    cls: type[BaseRegion],
    bus: MessageBus,
    config: dict[str, Any],
    **extra: Any,
) -> BaseRegion:
    """Instantiate a region with ORM operations mocked out."""
    region = cls(
        model=None,
        gpu_device='cpu',
        bus=bus,
        config=config,
        **extra,
    )
    region.save_state = AsyncMock()  # type: ignore[method-assign]
    region.load_state = AsyncMock(return_value={})  # type: ignore[method-assign]
    region._save_health = AsyncMock()  # type: ignore[method-assign]
    region.publish_escalation = AsyncMock()  # type: ignore[method-assign]
    return region


async def _wait_for_ticks(region: BaseRegion, count: int, timeout: float = 5.0) -> None:
    """Wait until region._tick_count reaches at least count, or timeout."""
    deadline = time.time() + timeout
    while region._tick_count < count and time.time() < deadline:
        await asyncio.sleep(0.02)


async def _wait_for_process_count(region: Any, count: int, timeout: float = 5.0) -> None:
    """Wait until region.process_count reaches at least count, or timeout."""
    deadline = time.time() + timeout
    while region.process_count < count and time.time() < deadline:
        await asyncio.sleep(0.02)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestRegionStartupTickPublish:
    """Create a region -> start -> verify first tick publishes to bus -> verify state saved."""

    async def test_region_startup_tick_publish(
        self,
        real_bus: MessageBus,
        real_config: dict[str, Any],
    ) -> None:
        """Region starts, ticks, publishes to bus, and saves health state."""
        _patch_bus_get_recent(real_bus)
        region = _make_region(LifecycleRegion, real_bus, real_config)

        # Verify on_start lifecycle hook called
        assert not region.started

        await region.start()
        try:
            await _wait_for_ticks(region, 2)
        finally:
            await region.stop()

        # Verify lifecycle hooks ran
        assert region.started, 'on_start was not called'
        assert region.stopped, 'on_stop was not called'

        # Verify ticks ran
        assert region._tick_count >= 2, f'Expected >= 2 ticks, got {region._tick_count}'
        assert region.process_count >= 2, f'Expected >= 2 process calls, got {region.process_count}'

        # Verify bus has messages from this region
        messages = await real_bus.drain()
        region_messages = [m for m in messages if m['region'] == 'lifecycle_region']
        assert len(region_messages) >= 2, f'Expected >= 2 bus messages, got {len(region_messages)}'

        # Verify metadata enrichment
        for msg in region_messages:
            meta = msg['metadata']
            assert 'last_tick_at' in meta, 'last_tick_at not in metadata'
            assert 'inference_success' in meta, 'inference_success not in metadata'
            assert meta['inference_success'] is True
            assert 'tick_number' in meta, 'Custom tick_number metadata missing'

        # Verify health was saved (mocked)
        assert region._save_health.call_count >= 2  # type: ignore[union-attr]

        # Verify bus freshness
        age = real_bus.get_region_age('lifecycle_region')
        assert age is not None, 'Region never published to bus'
        assert age < 5.0, f'Region age {age:.2f}s too high'


@pytest.mark.integration
class TestRegionErrorRecovery:
    """Region that throws on first tick -> verify error backoff -> verify recovery."""

    async def test_region_error_recovery(
        self,
        real_bus: MessageBus,
        real_config: dict[str, Any],
    ) -> None:
        """A region that errors recovers after backoff and publishes successfully."""
        _patch_bus_get_recent(real_bus)
        region = _make_region(FailThenRecoverRegion, real_bus, real_config, fail_count=1)
        region._error_backoff = 0.01  # Speed up backoff for tests

        await region.start()
        try:
            # Wait for at least 2 process calls (1 fail + 1 success)
            await _wait_for_process_count(region, 2)
        finally:
            await region.stop()

        assert region.process_count >= 2, f'Expected >= 2 process calls, got {region.process_count}'

        messages = await real_bus.drain()

        # Verify error was published to system.error
        error_messages = [m for m in messages if m['region'] == 'system.error']
        assert len(error_messages) >= 1, 'Expected system.error message from failed tick'
        assert 'fail_recover_region' in error_messages[0]['content']

        # Verify health was saved as unhealthy then healthy
        health_calls = region._save_health.call_args_list  # type: ignore[union-attr]
        unhealthy_calls = [c for c in health_calls if c.kwargs.get('healthy') is False or (c.args and c.args[0] is False)]
        healthy_calls = [c for c in health_calls if c.kwargs.get('healthy') is True or (c.args and c.args[0] is True)]
        assert len(unhealthy_calls) >= 1, 'Expected at least one unhealthy health save'
        assert len(healthy_calls) >= 1, 'Expected at least one healthy health save after recovery'

        # Verify successful recovery message on bus
        success_messages = [m for m in messages if m['region'] == 'fail_recover_region']
        assert len(success_messages) >= 1, 'Expected recovery message on bus'
        assert 'recovered' in success_messages[0]['content']


@pytest.mark.integration
class TestRegionStalenessDetection:
    """Region that stops ticking -> verify staleness monitor detects it."""

    async def test_region_staleness_detection(
        self,
        real_bus: MessageBus,
        real_config: dict[str, Any],
    ) -> None:
        """After a region stops publishing, bus detects staleness via age and is_fresh."""
        _patch_bus_get_recent(real_bus)
        region = _make_region(SilentRegion, real_bus, real_config)

        await region.start()
        try:
            # Wait for first publish (the only one SilentRegion will do)
            await _wait_for_ticks(region, 1)
        finally:
            await region.stop()

        # Immediately after stop, the region should still be "fresh"
        age_immediate = real_bus.get_region_age('silent_region')
        assert age_immediate is not None, 'Region never published'
        assert age_immediate < 2.0, f'Unexpected age {age_immediate:.2f}s immediately after stop'

        # Simulate time passing by backdating the publish timestamp
        stale_seconds = 5.0
        real_bus._last_publish_at['silent_region'] = time.time() - stale_seconds

        # Now the region should be stale
        age_after = real_bus.get_region_age('silent_region')
        assert age_after is not None
        assert age_after >= stale_seconds - 0.5, (
            f'Expected age >= {stale_seconds - 0.5:.1f}s, got {age_after:.2f}s'
        )

        # is_fresh should return False with a tight threshold
        assert not real_bus.is_fresh('silent_region', max_age_seconds=1.0), (
            'Expected is_fresh=False for stale region'
        )

        # But is_fresh with a generous threshold should pass
        assert real_bus.is_fresh('silent_region', max_age_seconds=stale_seconds + 10.0), (
            'Expected is_fresh=True with generous threshold'
        )

        # Verify the typical staleness check pattern: age > 2 * tick_interval
        max_age = region.default_tick_interval * 2.0
        assert age_after > max_age, (
            f'Expected age {age_after:.2f}s > 2x interval {max_age:.2f}s for staleness detection'
        )
