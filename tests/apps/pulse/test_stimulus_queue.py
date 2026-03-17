"""Tests for apps.pulse.stimulus_queue."""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from apps.pulse.stimulus_queue import (
    DEFAULT_TTL_SECONDS,
    PRIORITY_CONTROLLER,
    PRIORITY_ESCALATION,
    PRIORITY_VOICE,
    PRIORITY_WEB_CHAT,
    StimulusEntry,
    StimulusQueue,
    get_stimulus_queue,
)


class TestStimulusEntry:
    """Tests for the StimulusEntry dataclass."""

    def test_creation_with_defaults(self) -> None:
        entry = StimulusEntry(stimulus='hello', source='test')
        assert entry.stimulus == 'hello'
        assert entry.source == 'test'
        assert entry.priority == PRIORITY_CONTROLLER
        # Timestamp should be a valid ISO 8601 string
        parsed = datetime.fromisoformat(entry.timestamp)
        assert parsed.tzinfo is not None

    def test_to_dict_roundtrip(self) -> None:
        from dataclasses import asdict
        entry = StimulusEntry(
            stimulus='ping',
            source='web_chat',
            priority=PRIORITY_WEB_CHAT,
        )
        data = asdict(entry)
        restored = StimulusEntry(**data)
        assert restored.stimulus == entry.stimulus
        assert restored.source == entry.source
        assert restored.priority == entry.priority
        assert restored.timestamp == entry.timestamp

    def test_age_seconds_recent(self) -> None:
        entry = StimulusEntry(stimulus='x', source='test')
        assert entry.age_seconds() < 2.0

    def test_age_seconds_old_timestamp(self) -> None:
        old_ts = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        entry = StimulusEntry(stimulus='x', source='test', timestamp=old_ts)
        assert entry.age_seconds() >= 7200.0

    def test_age_seconds_invalid_timestamp(self) -> None:
        entry = StimulusEntry(stimulus='x', source='test', timestamp='not-a-date')
        assert entry.age_seconds() == float('inf')


class TestStimulusQueue:
    """Tests for the StimulusQueue file-backed queue."""

    def test_enqueue_writes_to_file(self, tmp_path: Path) -> None:
        q = StimulusQueue(path=tmp_path / 'q.jsonl')
        q.enqueue('hello world', source='test')

        lines = q.path.read_text(encoding='utf-8').strip().splitlines()
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert data['stimulus'] == 'hello world'
        assert data['source'] == 'test'
        assert data['priority'] == PRIORITY_CONTROLLER

    def test_enqueue_multiple_entries(self, tmp_path: Path) -> None:
        q = StimulusQueue(path=tmp_path / 'q.jsonl')
        q.enqueue('first', source='a')
        q.enqueue('second', source='b')
        q.enqueue('third', source='c')

        lines = q.path.read_text(encoding='utf-8').strip().splitlines()
        assert len(lines) == 3

    def test_drain_returns_sorted_by_priority_then_timestamp(self, tmp_path: Path) -> None:
        q = StimulusQueue(path=tmp_path / 'q.jsonl')
        # Enqueue in reverse priority order with controlled timestamps
        ts_base = datetime.now(timezone.utc)
        entries_data = [
            ('low-prio', 'a', PRIORITY_CONTROLLER, (ts_base + timedelta(seconds=1)).isoformat()),
            ('high-prio', 'b', PRIORITY_ESCALATION, (ts_base + timedelta(seconds=2)).isoformat()),
            ('mid-prio', 'c', PRIORITY_WEB_CHAT, (ts_base + timedelta(seconds=0)).isoformat()),
        ]
        for stimulus, source, priority, ts in entries_data:
            line = json.dumps({
                'stimulus': stimulus,
                'source': source,
                'priority': priority,
                'timestamp': ts,
            })
            with q.path.open('a', encoding='utf-8') as f:
                f.write(line + '\n')

        result = q.drain()
        assert len(result) == 3
        # Priority ascending: 1 (escalation), 2 (web_chat), 4 (controller)
        assert result[0].stimulus == 'high-prio'
        assert result[1].stimulus == 'mid-prio'
        assert result[2].stimulus == 'low-prio'

    def test_drain_drops_expired_entries(self, tmp_path: Path) -> None:
        q = StimulusQueue(path=tmp_path / 'q.jsonl', ttl_seconds=3600.0)
        # Write one fresh and one expired entry
        fresh_ts = datetime.now(timezone.utc).isoformat()
        expired_ts = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()

        for stimulus, ts in [('fresh', fresh_ts), ('expired', expired_ts)]:
            line = json.dumps({
                'stimulus': stimulus,
                'source': 'test',
                'priority': PRIORITY_CONTROLLER,
                'timestamp': ts,
            })
            with q.path.open('a', encoding='utf-8') as f:
                f.write(line + '\n')

        result = q.drain()
        assert len(result) == 1
        assert result[0].stimulus == 'fresh'

    def test_drain_truncates_file(self, tmp_path: Path) -> None:
        q = StimulusQueue(path=tmp_path / 'q.jsonl')
        q.enqueue('will be drained', source='test')
        assert q.path.stat().st_size > 0

        q.drain()
        assert q.path.read_text(encoding='utf-8') == ''

    def test_drain_empty_queue_returns_empty(self, tmp_path: Path) -> None:
        q = StimulusQueue(path=tmp_path / 'q.jsonl')
        result = q.drain()
        assert result == []

    def test_thread_safety_concurrent_enqueue(self, tmp_path: Path) -> None:
        q = StimulusQueue(path=tmp_path / 'q.jsonl')
        num_threads = 10
        entries_per_thread = 20
        barrier = threading.Barrier(num_threads)

        def writer(thread_id: int) -> None:
            barrier.wait()
            for i in range(entries_per_thread):
                q.enqueue(f't{thread_id}-{i}', source=f'thread-{thread_id}')

        threads = [threading.Thread(target=writer, args=(t,)) for t in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        lines = q.path.read_text(encoding='utf-8').strip().splitlines()
        assert len(lines) == num_threads * entries_per_thread

    def test_get_stimulus_queue_singleton(self) -> None:
        import apps.pulse.stimulus_queue as mod
        # Reset singleton state
        original = mod._singleton
        mod._singleton = None
        try:
            q1 = get_stimulus_queue()
            q2 = get_stimulus_queue()
            assert q1 is q2
        finally:
            mod._singleton = original

    def test_enqueue_clamps_priority(self, tmp_path: Path) -> None:
        q = StimulusQueue(path=tmp_path / 'q.jsonl')
        q.enqueue('low', source='test', priority=0)
        q.enqueue('high', source='test', priority=99)

        lines = q.path.read_text(encoding='utf-8').strip().splitlines()
        assert json.loads(lines[0])['priority'] == 1
        assert json.loads(lines[1])['priority'] == 4

    def test_peek_count(self, tmp_path: Path) -> None:
        q = StimulusQueue(path=tmp_path / 'q.jsonl')
        assert q.peek_count() == 0
        q.enqueue('a', source='test')
        q.enqueue('b', source='test')
        assert q.peek_count() == 2
