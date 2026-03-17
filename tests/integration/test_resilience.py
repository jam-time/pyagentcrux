"""Resilience / chaos integration tests.

Exercises failure cascades, stale data handling, queue overflow,
config fallbacks, malformed bus messages, and concurrent stimulus
injection using real components with mocked inference.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.brain.bus import MessageBus
from apps.pulse.stimulus_queue import StimulusQueue

pytestmark = [pytest.mark.integration]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_bus_message(
    region: str,
    content: str = 'test',
    escalation_score: float = 0.0,
    metadata: dict[str, Any] | None = None,
    timestamp: float | None = None,
) -> dict[str, Any]:
    """Build a bus message dict matching the MessageBus publish format."""
    return {
        'region': region,
        'content': content,
        'timestamp': timestamp or time.time(),
        'escalation_score': escalation_score,
        'metadata': metadata or {},
    }


def _make_metacognition(
    config: dict[str, Any],
    bus: MessageBus,
    thresholds: dict[str, Any] | None = None,
) -> Any:
    """Instantiate Metacognition with real bus, no inference needed."""
    from regions.metacognition import Metacognition

    cfg = {**config}
    cfg.setdefault('brain', {})
    cfg['brain'].setdefault('thresholds', {})
    cfg['brain']['thresholds']['metacognition'] = thresholds or {
        'silence_tolerance': 2.0,
        'alert_cooldown': 1800.0,
        'health_report_interval': 0.0,
        'inference_rolling_window': 5,
        'inference_failure_threshold': 0.5,
    }
    return Metacognition(model=None, gpu_device='cpu', bus=bus, config=cfg)


def _make_region(
    region_cls: type,
    config: dict[str, Any],
    bus: MessageBus,
    mock_inference: AsyncMock,
) -> Any:
    """Instantiate any BaseRegion subclass with real bus + mock inference."""
    model = mock_inference if region_cls.requires_model else None
    return region_cls(model=model, gpu_device='cpu', bus=bus, config=config)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.django_db
class TestInferenceFailureCascade:
    """When all model-dependent regions fail inference, metacognition detects it."""

    async def test_inference_failure_cascade_detected(
        self,
        real_bus: MessageBus,
        real_config: dict[str, Any],
    ) -> None:
        """Mock all 4 model-dependent regions to fail inference, run tick,
        verify metacognition detects >50% failure and sets health alert."""
        meta = _make_metacognition(real_config, real_bus, thresholds={
            'silence_tolerance': 2.0,
            'alert_cooldown': 1800.0,
            'health_report_interval': 0.0,
            'inference_rolling_window': 5,
            'inference_failure_threshold': 0.5,
        })

        # The 4 model-dependent regions
        model_regions = {
            'amygdala', 'social_cortex', 'prefrontal_cortex', 'conversation_cortex',
        }
        meta._model_dependent_regions = model_regions
        meta._inference_history = {
            name: deque(maxlen=5) for name in model_regions
        }
        meta._startup_grace_until = 0
        meta._grace_transitioned = True
        meta._expected_intervals = {name: 60.0 for name in model_regions}
        meta._last_seen = {name: time.time() for name in model_regions}

        # Seed 3+ failures per region so the rolling window shows degradation
        for name in model_regions:
            for _ in range(3):
                meta._inference_history[name].append(False)

        # Build recent bus messages reflecting inference failures
        now = time.time()
        recent_messages = [
            _make_bus_message(
                region=name,
                content='Inference failed',
                metadata={'inference_success': False},
                timestamp=now,
            )
            for name in model_regions
        ]

        with patch('regions.metacognition.asyncio.create_task') as mock_task, \
             patch.object(meta, 'notify_self', new_callable=AsyncMock) as mock_notify, \
             patch.object(meta, 'save_state', new_callable=AsyncMock), \
             patch.object(meta, '_check_region_states', new_callable=AsyncMock, return_value=[]):

            result = await meta._process(recent_messages)

        assert result is not None
        assert result['metadata']['healthy'] is False
        assert result['metadata']['inference_issues']
        # All 4 should be reported degraded
        inference_issues = result['metadata']['inference_issues']
        assert len(inference_issues) == 4
        for name in model_regions:
            assert any(name in issue for issue in inference_issues)


@pytest.mark.django_db
class TestSingleRegionFailure:
    """A single region failure should not cascade to others."""

    async def test_single_region_failure_doesnt_cascade(
        self,
        real_bus: MessageBus,
        real_config: dict[str, Any],
    ) -> None:
        """One region fails, others continue, metacognition reports partial health."""
        meta = _make_metacognition(real_config, real_bus, thresholds={
            'silence_tolerance': 2.0,
            'alert_cooldown': 1800.0,
            'health_report_interval': 0.0,
            'inference_rolling_window': 5,
            'inference_failure_threshold': 0.5,
        })

        model_regions = {
            'amygdala', 'social_cortex', 'prefrontal_cortex', 'conversation_cortex',
        }
        meta._model_dependent_regions = model_regions
        meta._inference_history = {
            name: deque(maxlen=5) for name in model_regions
        }
        meta._startup_grace_until = 0
        meta._grace_transitioned = True
        meta._expected_intervals = {name: 60.0 for name in model_regions}
        meta._last_seen = {name: time.time() for name in model_regions}

        # Only amygdala is failing; others are succeeding
        for _ in range(3):
            meta._inference_history['amygdala'].append(False)
        for name in model_regions - {'amygdala'}:
            for _ in range(3):
                meta._inference_history[name].append(True)

        now = time.time()
        recent_messages = [
            _make_bus_message(
                region='amygdala',
                content='Inference failed',
                metadata={'inference_success': False},
                timestamp=now,
            ),
        ] + [
            _make_bus_message(
                region=name,
                content='OK',
                metadata={'inference_success': True},
                timestamp=now,
            )
            for name in model_regions - {'amygdala'}
        ]

        with patch.object(meta, 'save_state', new_callable=AsyncMock), \
             patch.object(meta, '_check_region_states', new_callable=AsyncMock, return_value=[]):

            result = await meta._process(recent_messages)

        assert result is not None
        inference_issues = result['metadata'].get('inference_issues', [])
        # Only amygdala should be degraded
        assert len(inference_issues) == 1
        assert 'amygdala' in inference_issues[0]
        # 1 out of 4 is 25%, below the 50% threshold for mass failure alert
        # So healthy is False (has issues) but no mass alert fired
        region_issues = result['metadata'].get('region_issues', [])
        # Other regions still appear healthy in terms of silence
        assert not any('social_cortex' in i for i in region_issues)


@pytest.mark.django_db
class TestStaleRegionData:
    """Bus freshness checks should reject stale data."""

    async def test_stale_region_data_rejected(
        self,
        real_bus: MessageBus,
        real_config: dict[str, Any],
        mock_inference: AsyncMock,
    ) -> None:
        """Publish bus message with old last_tick_at, verify social_cortex
        uses safe defaults for stale amygdala data."""
        from regions.social_cortex import SocialCortex

        # Configure inference to return a no-reach-out decision
        mock_inference.generate.return_value = (
            '{"reach_out": false, "message": "", "reason": ""}'
        )

        cfg = {**real_config}
        cfg['brain']['thresholds']['social_cortex'] = {
            'reach_out_cooldown': 0.0,
        }
        social = SocialCortex(
            model=mock_inference, gpu_device='cpu', bus=real_bus, config=cfg,
        )

        # Mark amygdala as published well beyond the 600s freshness window
        real_bus._last_publish_at['amygdala'] = time.time() - 1200

        # Create a stale amygdala message in the list
        old_message = _make_bus_message(
            region='amygdala',
            content='excited and energized',
            metadata={'valence': 0.95, 'arousal': 0.9},
            timestamp=time.time() - 1200,
        )

        # social_cortex._extract_amygdala_state should detect staleness
        extracted = social._extract_amygdala_state([old_message])

        # Stale data should be rejected -- returns None (safe default)
        assert extracted is None

        # Verify is_fresh returns False for the stale region
        assert real_bus.is_fresh('amygdala', max_age_seconds=120.0) is False


class TestStimulusQueueOverflow:
    """Queue should handle large volume without OOM or excessive slowdown."""

    def test_stimulus_queue_overflow(
        self,
        real_stimulus_queue: StimulusQueue,
    ) -> None:
        """Enqueue 1000 stimuli, drain, verify handles without OOM or
        excessive slowdown."""
        count = 1000
        start = time.time()

        for i in range(count):
            real_stimulus_queue.enqueue(
                stimulus=f'Test stimulus {i}: {"x" * 100}',
                source=f'test_source_{i % 10}',
                priority=(i % 4) + 1,
            )

        enqueue_elapsed = time.time() - start

        drain_start = time.time()
        entries = real_stimulus_queue.drain()
        drain_elapsed = time.time() - drain_start

        # All entries should be drained (none expired -- TTL is 1 hour)
        assert len(entries) == count

        # Entries should be sorted by priority then timestamp
        for i in range(1, len(entries)):
            prev = entries[i - 1]
            curr = entries[i]
            assert (prev.priority, prev.timestamp) <= (curr.priority, curr.timestamp)

        # Sanity: operations should complete within reasonable time
        # (generous bounds -- mainly guarding against O(n^2) behavior)
        assert enqueue_elapsed < 30.0, f'Enqueue took {enqueue_elapsed:.1f}s for {count} items'
        assert drain_elapsed < 10.0, f'Drain took {drain_elapsed:.1f}s for {count} items'

        # Queue should be empty after drain
        assert real_stimulus_queue.peek_count() == 0


@pytest.mark.django_db
class TestConfigMissingGracefulFallback:
    """Regions should fall back to defaults when config thresholds are missing."""

    async def test_config_missing_graceful_fallback(
        self,
        real_bus: MessageBus,
        mock_inference: AsyncMock,
    ) -> None:
        """Start engine with empty config (no brain.thresholds), verify all
        regions fall back to defaults."""
        from regions.amygdala import Amygdala, _DEFAULT_DECAY_RATE, _DEFAULT_VALENCE_FLOOR
        from regions.conversation_cortex import ConversationCortex, _DEFAULT_ACTIVE_THRESHOLD
        from regions.metacognition import (
            Metacognition,
            _DEFAULT_INFERENCE_FAILURE_THRESHOLD,
            _DEFAULT_SILENCE_TOLERANCE,
        )
        from regions.social_cortex import SocialCortex, _DEFAULT_REACH_OUT_COOLDOWN
        from regions.thalamus import Thalamus, _DEFAULT_COOLDOWN, _DEFAULT_WINDOW_SIZE

        # Empty config -- no brain.thresholds at all
        empty_config: dict[str, Any] = {
            'agent_name': 'TestAgent',
            'operator_name': 'TestOperator',
            'identity': {'seed': {'core_personality': 'test', 'relationship': 'test'}},
            'controllers': [],
            'social_cortex': {'outreach_preferences': []},
            'inference': {'backend': 'test', 'ollama_url': ''},
            'models': {},
            'paths': {'agent_dir': '', 'state_dir': ''},
            'hubitat': {'url': '', 'token': ''},
        }
        # No 'brain' key at all

        # Each region should instantiate without error and use defaults
        meta = Metacognition(model=None, gpu_device='cpu', bus=real_bus, config=empty_config)
        assert meta._silence_tolerance == _DEFAULT_SILENCE_TOLERANCE
        assert meta._inference_failure_threshold == _DEFAULT_INFERENCE_FAILURE_THRESHOLD

        social = SocialCortex(model=mock_inference, gpu_device='cpu', bus=real_bus, config=empty_config)
        assert social._reach_out_cooldown == _DEFAULT_REACH_OUT_COOLDOWN

        thalamus = Thalamus(model=None, gpu_device='cpu', bus=real_bus, config=empty_config)
        assert thalamus._window_size == _DEFAULT_WINDOW_SIZE
        assert thalamus._cooldown == _DEFAULT_COOLDOWN

        conv = ConversationCortex(model=mock_inference, gpu_device='cpu', bus=real_bus, config=empty_config)
        assert conv._active_threshold == _DEFAULT_ACTIVE_THRESHOLD

        amygdala = Amygdala(model=mock_inference, gpu_device='cpu', bus=real_bus, config=empty_config)
        assert amygdala._valence_floor == _DEFAULT_VALENCE_FLOOR
        assert amygdala._decay_rate == _DEFAULT_DECAY_RATE


@pytest.mark.django_db
class TestBusMalformedMessages:
    """Bus consumers should handle malformed messages gracefully."""

    async def test_bus_message_with_missing_fields(
        self,
        real_bus: MessageBus,
        real_config: dict[str, Any],
        mock_inference: AsyncMock,
    ) -> None:
        """Publish malformed messages, verify consumers handle gracefully."""
        from regions.social_cortex import SocialCortex
        from regions.thalamus import Thalamus

        # --- Thalamus: handles messages with missing escalation_score ---
        thalamus = Thalamus(
            model=None, gpu_device='cpu', bus=real_bus, config=real_config,
        )

        malformed_messages = [
            # Missing escalation_score
            {'region': 'amygdala', 'content': 'test', 'timestamp': time.time(), 'metadata': {}},
            # Missing content
            {'region': 'sensory', 'timestamp': time.time(), 'escalation_score': 0.5, 'metadata': {}},
            # Missing region
            {'content': 'orphan', 'timestamp': time.time(), 'escalation_score': 0.1, 'metadata': {}},
            # Empty metadata
            {'region': 'hippocampus', 'content': 'ok', 'timestamp': time.time(), 'escalation_score': 0.0},
            # Completely empty
            {},
        ]

        # Thalamus._process should not raise on any of these
        result = await thalamus._process(malformed_messages)
        assert result is not None
        assert result['region'] == 'thalamus'

        # --- SocialCortex: extract methods should handle missing data ---
        mock_inference.generate.return_value = (
            '{"reach_out": false, "message": "", "reason": ""}'
        )
        cfg = {**real_config}
        cfg['brain']['thresholds']['social_cortex'] = {'reach_out_cooldown': 0.0}
        social = SocialCortex(
            model=mock_inference, gpu_device='cpu', bus=real_bus, config=cfg,
        )

        # Extract from messages with missing/malformed metadata
        assert social._extract_amygdala_state([{}]) is None
        assert social._extract_sensory_state([{}]) is None
        assert social._extract_pfc_thought([{}]) is None

        # Extract from message with wrong region
        wrong_region_msg = _make_bus_message(region='thalamus', content='test')
        assert social._extract_amygdala_state([wrong_region_msg]) is None

        # --- Metacognition: handles malformed messages in inference tracking ---
        meta = _make_metacognition(real_config, real_bus)
        meta._startup_grace_until = 0
        meta._model_dependent_regions = {'amygdala'}
        meta._inference_history = {'amygdala': deque(maxlen=5)}

        # Message with missing inference_success key
        msg_no_inference = _make_bus_message(
            region='amygdala', metadata={'some_other_key': True},
        )
        # Should not crash, and should not add to history
        meta._check_inference_health([msg_no_inference])
        assert len(meta._inference_history['amygdala']) == 0


@pytest.mark.django_db
class TestConcurrentWebChatAndVoice:
    """Concurrent stimulus injection should serialize safely."""

    async def test_concurrent_web_chat_and_voice(
        self,
        real_stimulus_queue: StimulusQueue,
    ) -> None:
        """Simulate web chat + voice injecting simultaneously, verify the
        queue serializes writes and nothing is lost."""
        from apps.pulse.stimulus_queue import PRIORITY_VOICE, PRIORITY_WEB_CHAT

        web_count = 50
        voice_count = 50
        errors: list[str] = []

        def _inject_web() -> None:
            for i in range(web_count):
                try:
                    real_stimulus_queue.enqueue(
                        stimulus=f'[Web Chat] Message {i}',
                        source='web_chat',
                        priority=PRIORITY_WEB_CHAT,
                    )
                except Exception as e:
                    errors.append(f'web_{i}: {e}')

        def _inject_voice() -> None:
            for i in range(voice_count):
                try:
                    real_stimulus_queue.enqueue(
                        stimulus=f'[Voice] Utterance {i}',
                        source='voice',
                        priority=PRIORITY_VOICE,
                    )
                except Exception as e:
                    errors.append(f'voice_{i}: {e}')

        # Run both injectors concurrently in separate threads
        web_task = asyncio.get_event_loop().run_in_executor(None, _inject_web)
        voice_task = asyncio.get_event_loop().run_in_executor(None, _inject_voice)
        await asyncio.gather(web_task, voice_task)

        assert not errors, f'Injection errors: {errors}'

        # Drain and verify all messages are present
        entries = real_stimulus_queue.drain()
        total_expected = web_count + voice_count
        assert len(entries) == total_expected, (
            f'Expected {total_expected} entries, got {len(entries)}'
        )

        # Verify ordering: should be sorted by priority then timestamp
        for i in range(1, len(entries)):
            prev = entries[i - 1]
            curr = entries[i]
            assert (prev.priority, prev.timestamp) <= (curr.priority, curr.timestamp)

        # Verify sources
        web_entries = [e for e in entries if e.source == 'web_chat']
        voice_entries = [e for e in entries if e.source == 'voice']
        assert len(web_entries) == web_count
        assert len(voice_entries) == voice_count

        # Web chat (priority 2) should come before voice (priority 3)
        if web_entries and voice_entries:
            assert web_entries[0].priority < voice_entries[0].priority

        # Queue is empty after drain
        assert real_stimulus_queue.peek_count() == 0
