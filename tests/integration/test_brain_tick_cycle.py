"""Integration tests for brain tick cycle — real bus, real regions, mocked inference.

Exercises the full tick loop: region._run() → _process() → bus.publish(),
verifying that regions produce bus messages with correct metadata, stimuli
flow through, staleness detection fires, and regions recover from errors.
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
# Lightweight test regions — avoid importing real regions that pull in
# heavy Django settings at module level (AGENT_STATE_DIR, model names, etc.)
# ---------------------------------------------------------------------------

class StubRegion(BaseRegion):
    """Minimal region that always publishes a result."""

    name = 'stub_region'
    default_tick_interval = 0.05
    requires_model = True
    modes = ('low_op', 'full')

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.process_count = 0

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        self.process_count += 1
        return {
            'region': self.name,
            'content': f'tick {self.process_count}',
            'escalation_score': 0.1,
            'metadata': {'custom_field': True},
        }


class SecondStubRegion(BaseRegion):
    """Second region for multi-region tests."""

    name = 'second_stub'
    default_tick_interval = 0.05
    requires_model = False
    modes = ('low_op', 'full')

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.process_count = 0

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        self.process_count += 1
        return {
            'region': self.name,
            'content': f'second tick {self.process_count}',
            'escalation_score': 0.0,
            'metadata': {},
        }


class ErrorRegion(BaseRegion):
    """Region that raises on the first N ticks, then succeeds."""

    name = 'error_region'
    default_tick_interval = 0.05
    requires_model = False
    modes = ('low_op', 'full')

    def __init__(self, fail_count: int = 2, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.process_count = 0
        self._fail_count = fail_count

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        self.process_count += 1
        if self.process_count <= self._fail_count:
            raise RuntimeError(f'Simulated error on tick {self.process_count}')
        return {
            'region': self.name,
            'content': f'recovered tick {self.process_count}',
            'escalation_score': 0.0,
            'metadata': {},
        }


class AmygdalaStub(BaseRegion):
    """Publishes amygdala-shaped messages for cross-region tests."""

    name = 'amygdala'
    default_tick_interval = 0.05
    requires_model = False
    modes = ('low_op', 'full')

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        return {
            'region': 'amygdala',
            'content': 'warmly engaged',
            'escalation_score': 0.2,
            'metadata': {
                'valence': 0.8,
                'arousal': 0.6,
                'curiosity': 0.5,
                'warmth': 0.7,
                'desire': 0.2,
                'creativity': 0.4,
            },
        }


class SocialCortexStub(BaseRegion):
    """Reads amygdala state from bus messages, like the real social cortex."""

    name = 'social_cortex'
    default_tick_interval = 0.05
    requires_model = False
    modes = ('full',)

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.observed_amygdala: dict[str, Any] | None = None

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        # Mirror the real social_cortex._extract_amygdala_state pattern
        amygdala_msg = next(
            (m for m in reversed(recent_messages) if m.get('region') == 'amygdala'),
            None,
        )
        if amygdala_msg is not None:
            meta = amygdala_msg.get('metadata', {})
            self.observed_amygdala = {
                'valence': meta.get('valence'),
                'arousal': meta.get('arousal'),
                'description': amygdala_msg.get('content', ''),
            }
        return {
            'region': 'social_cortex',
            'content': 'social eval done',
            'escalation_score': 0.0,
            'metadata': {'saw_amygdala': self.observed_amygdala is not None},
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _patch_bus_get_recent(bus: MessageBus) -> None:
    """Patch bus.get_recent to read from in-memory buffer instead of ORM.

    The real_bus fixture patches publish but not get_recent, which hits
    the Django ORM. This patches get_recent to serve from the buffer,
    matching the same filtering semantics (region, since, limit).
    """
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
        # Return latest `limit` messages in chronological order
        return messages[-limit:]

    bus.get_recent = _get_recent_from_buffer  # type: ignore[method-assign]


def _make_region(
    cls: type[BaseRegion],
    bus: MessageBus,
    config: dict[str, Any],
    inference: Any = None,
    **extra: Any,
) -> BaseRegion:
    """Instantiate a region, patching ORM operations to skip the database."""
    region = cls(
        model=inference,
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


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestFullTickCycleAllRegions:
    """Start engine-like setup with multiple regions, verify all produce bus messages."""

    async def test_full_tick_cycle_all_regions(
        self,
        real_bus: MessageBus,
        real_config: dict[str, Any],
        mock_inference: AsyncMock,
    ) -> None:
        """All regions run one tick and produce bus messages with last_tick_at and inference_success metadata."""
        _patch_bus_get_recent(real_bus)

        regions = [
            _make_region(StubRegion, real_bus, real_config, inference=mock_inference),
            _make_region(SecondStubRegion, real_bus, real_config),
        ]

        for region in regions:
            await region.start()

        try:
            deadline = time.time() + 5.0
            while time.time() < deadline:
                if all(r._tick_count >= 1 for r in regions):
                    break
                await asyncio.sleep(0.02)
        finally:
            for region in regions:
                await region.stop()

        for region in regions:
            assert region._tick_count >= 1, f'{region.name} did not tick'

        messages = await real_bus.drain()
        region_names = {m['region'] for m in messages}
        assert 'stub_region' in region_names, 'stub_region message not found on bus'
        assert 'second_stub' in region_names, 'second_stub message not found on bus'

        # Verify metadata enrichment from BaseRegion._run
        for msg in messages:
            if msg['region'] in ('stub_region', 'second_stub'):
                meta = msg['metadata']
                assert 'last_tick_at' in meta, f'last_tick_at missing from {msg["region"]}'
                assert 'inference_success' in meta, f'inference_success missing from {msg["region"]}'
                assert meta['inference_success'] is True


@pytest.mark.integration
class TestTickWithStimulusInjection:
    """Inject a stimulus via the bus, verify regions receive it in their tick."""

    async def test_tick_with_stimulus_injection(
        self,
        real_bus: MessageBus,
        real_config: dict[str, Any],
    ) -> None:
        """A stimulus published to the bus flows through to regions via the tick loop."""
        _patch_bus_get_recent(real_bus)
        seen_stimulus: list[bool] = []

        class StimulusCapture(BaseRegion):
            name = 'stimulus_capture'
            default_tick_interval = 0.05
            requires_model = False
            modes = ('full',)

            async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
                has_stimulus = any(
                    m.get('region') == 'stimulus' and m.get('content') == 'User typed hello'
                    for m in recent_messages
                )
                if has_stimulus:
                    seen_stimulus.append(True)
                return {
                    'region': self.name,
                    'content': 'captured',
                    'metadata': {'saw_stimulus': has_stimulus},
                }

        region = _make_region(StimulusCapture, real_bus, real_config)

        # Publish a stimulus before starting the region
        await real_bus.publish(
            region='stimulus',
            content='User typed hello',
            metadata={'source': 'sms'},
        )

        # Start the region — its first tick should see the stimulus in get_recent
        await region.start()
        try:
            deadline = time.time() + 3.0
            while not seen_stimulus and time.time() < deadline:
                await asyncio.sleep(0.02)
        finally:
            await region.stop()

        assert seen_stimulus, 'Region never saw the injected stimulus'


@pytest.mark.integration
class TestStalenessDetectionFires:
    """Stop a region and verify staleness is detectable via bus.get_region_age."""

    async def test_staleness_detection_fires(
        self,
        real_bus: MessageBus,
        real_config: dict[str, Any],
    ) -> None:
        """After a region stops publishing, bus.get_region_age exceeds 2x interval."""
        _patch_bus_get_recent(real_bus)
        region = _make_region(StubRegion, real_bus, real_config)
        region.default_tick_interval = 0.05

        # Run one tick to establish a publish timestamp
        await region.start()
        deadline = time.time() + 3.0
        while region._tick_count < 1 and time.time() < deadline:
            await asyncio.sleep(0.02)
        await region.stop()

        # Verify the region published at least once
        age_before = real_bus.get_region_age('stub_region')
        assert age_before is not None, 'Region never published to bus'
        assert age_before < 2.0, 'Region age too high immediately after publish'

        # Simulate time passing by manipulating the publish timestamp
        real_bus._last_publish_at['stub_region'] = time.time() - 1.0
        age_after = real_bus.get_region_age('stub_region')
        assert age_after is not None
        assert age_after >= 1.0, 'Expected age >= 1.0s after timestamp manipulation'

        # Verify the staleness check logic: age > 2 * default_tick_interval
        max_age = region.default_tick_interval * 2.0
        assert age_after > max_age, (
            f'Expected age {age_after:.2f} > 2x interval {max_age:.2f} for staleness detection'
        )

        # Also verify is_fresh returns False for stale data
        assert not real_bus.is_fresh('stub_region', max_age_seconds=max_age)


@pytest.mark.integration
class TestRegionErrorRecovery:
    """Force a region to error, verify the engine continues and the region recovers."""

    async def test_region_error_recovery(
        self,
        real_bus: MessageBus,
        real_config: dict[str, Any],
    ) -> None:
        """A region that errors on first ticks recovers and publishes successfully."""
        _patch_bus_get_recent(real_bus)
        region = _make_region(ErrorRegion, real_bus, real_config, fail_count=2)
        # Shorten error backoff for test speed
        region._error_backoff = 0.01

        await region.start()
        try:
            deadline = time.time() + 5.0
            while region.process_count < 3 and time.time() < deadline:
                await asyncio.sleep(0.02)
        finally:
            await region.stop()

        assert region.process_count >= 3, f'Expected >= 3 process calls, got {region.process_count}'

        # The bus should have error messages from the failed ticks
        messages = await real_bus.drain()
        error_messages = [m for m in messages if m['region'] == 'system.error']
        assert len(error_messages) >= 1, 'Expected system.error messages from failed ticks'

        # And a success message from recovery
        success_messages = [m for m in messages if m['region'] == 'error_region']
        assert len(success_messages) >= 1, 'Expected success message after recovery'
        assert 'recovered' in success_messages[0]['content']

        # Metadata on success should show inference_success=True
        meta = success_messages[0]['metadata']
        assert meta.get('inference_success') is True


@pytest.mark.integration
class TestThresholdConfigPropagation:
    """Verify that thresholds from config are read by regions during initialization."""

    def test_threshold_config_propagation(
        self,
        real_bus: MessageBus,
        real_config: dict[str, Any],
    ) -> None:
        """Regions pick up threshold values from config['brain']['thresholds'][region_name]."""
        config_with_thresholds = {
            **real_config,
            'brain': {
                'thresholds': {
                    'stub_region': {
                        'custom_threshold': 42.0,
                        'another_setting': 'hello',
                    },
                },
            },
        }

        region = _make_region(StubRegion, real_bus, config_with_thresholds)
        assert region._thresholds == {
            'custom_threshold': 42.0,
            'another_setting': 'hello',
        }

        # Verify with a different region name and threshold keys
        amygdala_config = {
            **real_config,
            'brain': {
                'thresholds': {
                    'amygdala': {
                        'valence_floor': 0.3,
                        'arousal_floor': 0.2,
                        'decay_rate': 0.1,
                    },
                },
            },
        }

        class AmygdalaThresholdCheck(BaseRegion):
            name = 'amygdala'
            default_tick_interval = 60.0
            requires_model = False
            modes = ('full',)

            async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
                return None

        check_region = _make_region(AmygdalaThresholdCheck, real_bus, amygdala_config)
        assert check_region._thresholds['valence_floor'] == 0.3
        assert check_region._thresholds['arousal_floor'] == 0.2
        assert check_region._thresholds['decay_rate'] == 0.1


@pytest.mark.integration
class TestBusMessageFlowBetweenRegions:
    """Verify social_cortex reads amygdala state from the bus."""

    async def test_bus_message_flow_between_regions(
        self,
        real_bus: MessageBus,
        real_config: dict[str, Any],
    ) -> None:
        """social_cortex stub extracts amygdala emotional state from bus messages."""
        _patch_bus_get_recent(real_bus)
        amygdala = _make_region(AmygdalaStub, real_bus, real_config)
        social = _make_region(SocialCortexStub, real_bus, real_config)

        # Run amygdala first so it publishes to bus
        await amygdala.start()
        deadline = time.time() + 3.0
        while amygdala._tick_count < 1 and time.time() < deadline:
            await asyncio.sleep(0.02)
        await amygdala.stop()

        # Verify amygdala published
        amygdala_age = real_bus.get_region_age('amygdala')
        assert amygdala_age is not None, 'Amygdala never published'

        # Now get the amygdala message from the buffer
        messages = await real_bus.drain()
        amygdala_messages = [m for m in messages if m['region'] == 'amygdala']
        assert len(amygdala_messages) >= 1

        # Pass amygdala messages to social cortex's _process directly
        result = await social._process(amygdala_messages)
        assert result is not None

        # Verify social cortex extracted amygdala state
        assert social.observed_amygdala is not None, 'social_cortex did not observe amygdala state'
        assert social.observed_amygdala['valence'] == 0.8
        assert social.observed_amygdala['arousal'] == 0.6
        assert social.observed_amygdala['description'] == 'warmly engaged'

        assert result['metadata']['saw_amygdala'] is True
