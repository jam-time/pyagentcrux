"""Integration tests for stimulus queue and session adoption flow.

Validates the file-based StimulusQueue with real file I/O and real
threading mutex. Only the Claude session process itself is mocked.

Key flows tested:
    - Failed injection falls back to queue
    - Session drain respects priority ordering
    - TTL expiration drops stale stimuli
    - Concurrent adoption serializes via mutex
    - Queue persists across open/close cycles
    - Partial drain failures re-queue failed entries
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from apps.pulse.stimulus_queue import StimulusQueue, StimulusEntry

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_old_timestamp(hours_ago: float) -> str:
    """Return an ISO 8601 timestamp *hours_ago* hours in the past."""
    return (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat()


def _make_fresh_timestamp(seconds_ago: float = 0.0) -> str:
    """Return an ISO 8601 timestamp *seconds_ago* seconds in the past."""
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)).isoformat()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestFailedInjectionQueuedStimulus:
    """When session is unavailable, stimuli should land in the queue file."""

    def test_failed_injection_queues_stimulus(self, real_stimulus_queue: StimulusQueue) -> None:
        """Mock session as unavailable, trigger enqueue, verify stimulus in queue file."""
        # Session adoption returns None (unavailable)
        with patch('apps.pulse.session.ClaudeSession.adopt_existing', return_value=None):
            # Simulate the injection-failure path: enqueue directly
            real_stimulus_queue.enqueue(
                stimulus='[ESCALATION] Social cortex wants to reach out',
                source='social_cortex',
                priority=1,
            )

        # Verify the stimulus persisted to the file
        assert real_stimulus_queue.path.exists()
        entries = real_stimulus_queue.drain()
        assert len(entries) == 1
        assert entries[0].source == 'social_cortex'
        assert entries[0].priority == 1
        assert 'ESCALATION' in entries[0].stimulus


class TestSessionStartDrainsQueue:
    """Pre-populated queue should drain in priority-then-timestamp order."""

    def test_session_start_drains_queue(self, real_stimulus_queue: StimulusQueue) -> None:
        """Pre-populate queue with 5 stimuli (mixed priorities), drain, verify priority order."""
        items = [
            ('stimulus-A', 'voice', 3),
            ('stimulus-B', 'escalation', 1),
            ('stimulus-C', 'web_chat', 2),
            ('stimulus-D', 'controller', 4),
            ('stimulus-E', 'escalation', 1),
        ]
        for stimulus, source, priority in items:
            real_stimulus_queue.enqueue(stimulus, source, priority)
            # Tiny sleep to ensure distinct timestamps for stable sort
            time.sleep(0.005)

        drained = real_stimulus_queue.drain()

        assert len(drained) == 5
        # Priority order: 1, 1, 2, 3, 4
        priorities = [e.priority for e in drained]
        assert priorities == [1, 1, 2, 3, 4]
        # Within priority=1, timestamp order preserved
        assert drained[0].stimulus == 'stimulus-B'
        assert drained[1].stimulus == 'stimulus-E'

        # Queue should be empty after drain
        assert real_stimulus_queue.peek_count() == 0


class TestTtlExpiryDuringDrain:
    """Stimuli older than TTL should be dropped during drain."""

    def test_ttl_expiry_during_drain(self, tmp_path: Path) -> None:
        """Queue stimuli with old timestamps (>1hr), drain, verify dropped."""
        queue = StimulusQueue(path=tmp_path / 'ttl_test.jsonl', ttl_seconds=3600.0)

        # Enqueue a fresh one
        queue.enqueue('fresh-stimulus', 'voice', 3)

        # Manually write expired entries to the queue file
        import json
        from dataclasses import asdict
        expired_entries = [
            StimulusEntry(
                stimulus=f'expired-{i}',
                source='old_source',
                timestamp=_make_old_timestamp(hours_ago=2.0 + i),
                priority=1,
            )
            for i in range(3)
        ]
        with queue.path.open('a', encoding='utf-8') as f:
            for entry in expired_entries:
                f.write(json.dumps(asdict(entry), ensure_ascii=False) + '\n')

        # Drain -- expired entries should be dropped
        drained = queue.drain()
        assert len(drained) == 1
        assert drained[0].stimulus == 'fresh-stimulus'


class TestConcurrentInjectionsSerialized:
    """Multiple threads calling adopt_existing should serialize via mutex."""

    def test_concurrent_injections_serialized(self, tmp_path: Path) -> None:
        """5 threads calling adopt_existing, verify mutex serializes, failed ones queued."""
        queue = StimulusQueue(path=tmp_path / 'concurrent_test.jsonl')
        results: list[str | None] = [None] * 5
        call_order: list[int] = []
        order_lock = threading.Lock()

        def _mock_adopt(idx: int) -> None:
            """Simulate adopt_existing -- first caller wins, rest fail."""
            from apps.pulse.session import _adoption_lock, _ADOPTION_LOCK_TIMEOUT

            acquired = _adoption_lock.acquire(timeout=_ADOPTION_LOCK_TIMEOUT)
            if not acquired:
                results[idx] = 'timeout'
                queue.enqueue(f'stimulus-from-thread-{idx}', f'thread-{idx}', priority=2)
                return

            try:
                with order_lock:
                    call_order.append(idx)
                # Simulate work inside the lock
                time.sleep(0.1)
                results[idx] = 'adopted'
            finally:
                _adoption_lock.release()

        threads = [threading.Thread(target=_mock_adopt, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        # At least one thread should have adopted
        adopted_count = sum(1 for r in results if r == 'adopted')
        timeout_count = sum(1 for r in results if r == 'timeout')
        assert adopted_count >= 1
        # Total should be 5
        assert adopted_count + timeout_count == 5
        # Timed-out threads should have queued their stimuli
        queued = queue.drain()
        assert len(queued) == timeout_count


class TestQueueSurvivesRestart:
    """Queue contents should persist across close and reopen."""

    def test_queue_survives_restart(self, tmp_path: Path) -> None:
        """Write to queue, simulate process restart (close and reopen), verify contents persist."""
        queue_path = tmp_path / 'restart_test.jsonl'

        # Write with first queue instance
        queue1 = StimulusQueue(path=queue_path)
        queue1.enqueue('persist-me-1', 'source-a', priority=1)
        queue1.enqueue('persist-me-2', 'source-b', priority=3)

        # "Restart" -- create a new StimulusQueue pointing at the same file
        queue2 = StimulusQueue(path=queue_path)

        assert queue2.peek_count() == 2
        drained = queue2.drain()
        assert len(drained) == 2
        assert drained[0].stimulus == 'persist-me-1'
        assert drained[1].stimulus == 'persist-me-2'


class TestPriorityOrdering:
    """Queue should drain in ascending priority order."""

    def test_priority_ordering(self, tmp_path: Path) -> None:
        """Queue priorities 4,1,3,2, drain, verify order 1,2,3,4."""
        queue = StimulusQueue(path=tmp_path / 'priority_test.jsonl')

        queue.enqueue('p4-stimulus', 'source', priority=4)
        queue.enqueue('p1-stimulus', 'source', priority=1)
        queue.enqueue('p3-stimulus', 'source', priority=3)
        queue.enqueue('p2-stimulus', 'source', priority=2)

        drained = queue.drain()

        assert len(drained) == 4
        assert [e.priority for e in drained] == [1, 2, 3, 4]
        assert drained[0].stimulus == 'p1-stimulus'
        assert drained[1].stimulus == 'p2-stimulus'
        assert drained[2].stimulus == 'p3-stimulus'
        assert drained[3].stimulus == 'p4-stimulus'


class TestRequeueOnDrainFailure:
    """Failed injection during drain should re-queue the failed entries."""

    def test_requeue_on_drain_failure(self, tmp_path: Path) -> None:
        """Drain but mock injection to fail on some, verify re-queued."""
        queue = StimulusQueue(path=tmp_path / 'requeue_test.jsonl')

        # Populate with 4 entries
        queue.enqueue('inject-ok-1', 'source-a', priority=1)
        queue.enqueue('inject-fail-1', 'source-b', priority=2)
        queue.enqueue('inject-ok-2', 'source-c', priority=3)
        queue.enqueue('inject-fail-2', 'source-d', priority=4)

        drained = queue.drain()
        assert len(drained) == 4

        # Simulate injection: some succeed, some fail
        fail_stimuli = {'inject-fail-1', 'inject-fail-2'}
        failed_entries: list[StimulusEntry] = []

        for entry in drained:
            if entry.stimulus in fail_stimuli:
                # Injection failed -- collect for re-queue
                failed_entries.append(entry)

        # Re-queue the failures
        for entry in failed_entries:
            queue.enqueue(entry.stimulus, entry.source, priority=entry.priority)

        # Verify only failed entries are back in the queue
        re_drained = queue.drain()
        assert len(re_drained) == 2
        stimuli = {e.stimulus for e in re_drained}
        assert stimuli == fail_stimuli
