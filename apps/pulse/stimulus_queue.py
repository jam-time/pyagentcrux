"""File-based stimulus queue for deferred session injection.

When the active Claude session is unavailable, stimuli are written to an
append-only JSONL file. When a session starts or resumes, the queue is
drained and pending stimuli are injected in priority-then-timestamp order.

Features:
    - Append-only JSONL format (crash-resilient)
    - Priority ordering (1=highest, 4=lowest)
    - TTL expiration (default 1 hour)
    - Thread-safe writes via threading.Lock
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from django.conf import settings

__all__ = [
    'StimulusEntry',
    'StimulusQueue',
    'get_stimulus_queue',
]

logger = logging.getLogger(__name__)

# Priority levels
PRIORITY_ESCALATION = 1
PRIORITY_WEB_CHAT = 2
PRIORITY_VOICE = 3
PRIORITY_CONTROLLER = 4

# Default TTL: 1 hour
DEFAULT_TTL_SECONDS = 3600.0


@dataclass(slots=True)
class StimulusEntry:
    """A single queued stimulus awaiting session injection.

    Args:
        stimulus: The tagged text to inject.
        source: Origin of the stimulus (e.g. 'social_cortex', 'web_chat').
        timestamp: ISO 8601 timestamp of when the stimulus was created.
        priority: 1=escalation, 2=web_chat, 3=voice, 4=controller.
    """

    stimulus: str
    source: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    priority: int = PRIORITY_CONTROLLER
    retries: int = 0

    def age_seconds(self) -> float:
        """Return the age of this entry in seconds."""
        try:
            created = datetime.fromisoformat(self.timestamp)
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            return (datetime.now(timezone.utc) - created).total_seconds()
        except (ValueError, TypeError):
            return float('inf')


def _default_queue_path() -> Path:
    """Compute the default queue file path from Django settings."""
    state_dir: Path = getattr(settings, 'AGENT_STATE_DIR', Path.home() / '.pyagentcrux')
    return state_dir / 'stimulus_queue.jsonl'


class StimulusQueue:
    """Thread-safe, file-based stimulus queue.

    Stimuli are appended as JSONL lines. On drain, entries are read,
    sorted by priority then timestamp, expired entries are discarded,
    and the file is truncated.

    Args:
        path: Path to the JSONL queue file.
        ttl_seconds: Maximum age in seconds before a stimulus expires.
    """

    def __init__(self, path: Path | None = None, ttl_seconds: float = DEFAULT_TTL_SECONDS) -> None:
        self._path = path or _default_queue_path()
        self._ttl = ttl_seconds
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        """Path to the queue file."""
        return self._path

    def enqueue(self, stimulus: str, source: str, priority: int = PRIORITY_CONTROLLER, retries: int = 0) -> None:
        """Append a stimulus to the queue.

        Args:
            stimulus: Tagged text to inject later.
            source: Origin identifier.
            priority: Priority level (1=highest).
            retries: Number of previous failed injection attempts.
        """
        entry = StimulusEntry(
            stimulus=stimulus,
            source=source,
            priority=max(1, min(4, priority)),
            retries=retries,
        )
        line = json.dumps(asdict(entry), ensure_ascii=False)

        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open('a', encoding='utf-8') as f:
                f.write(line + '\n')

        logger.info(
            'Stimulus queued: source=%s, priority=%d, len=%d',
            source, entry.priority, len(stimulus),
        )

    def drain(self) -> list[StimulusEntry]:
        """Read, filter, sort, and clear all pending stimuli.

        Returns entries sorted by priority (ascending) then timestamp
        (ascending). Entries older than the TTL are discarded.

        Returns:
            List of valid StimulusEntry objects ready for injection.
        """
        with self._lock:
            entries = self._read_all()
            if entries:
                self._truncate()

        if not entries:
            return []

        # Filter expired
        valid: list[StimulusEntry] = []
        expired_count = 0
        for entry in entries:
            age = entry.age_seconds()
            if age > self._ttl:
                expired_count += 1
                logger.debug(
                    'Expired stimulus dropped: source=%s, age=%.0fs, ttl=%.0fs',
                    entry.source, age, self._ttl,
                )
            else:
                valid.append(entry)

        if expired_count:
            logger.info('Dropped %d expired stimuli from queue', expired_count)

        # Sort: priority ascending, then timestamp ascending
        valid.sort(key=lambda e: (e.priority, e.timestamp))

        if valid:
            logger.info('Drained %d stimuli from queue', len(valid))

        return valid

    def peek_count(self) -> int:
        """Return the number of entries in the queue without draining.

        Returns:
            Number of queued entries.
        """
        with self._lock:
            return len(self._read_all())

    def _read_all(self) -> list[StimulusEntry]:
        """Read all entries from the queue file. Must be called under lock."""
        if not self._path.exists():
            return []

        entries: list[StimulusEntry] = []
        try:
            text = self._path.read_text(encoding='utf-8')
        except OSError as e:
            logger.error('Failed to read stimulus queue at %s: %s', self._path, e)
            return []

        for i, line in enumerate(text.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                entries.append(StimulusEntry(**data))
            except (json.JSONDecodeError, TypeError) as e:
                logger.warning('Skipping malformed queue entry at line %d: %s', i + 1, e)

        return entries

    def _truncate(self) -> None:
        """Clear the queue file. Must be called under lock."""
        try:
            self._path.write_text('', encoding='utf-8')
        except OSError as e:
            logger.error('Failed to truncate stimulus queue at %s: %s', self._path, e)


# Module-level singleton
_singleton: StimulusQueue | None = None
_singleton_lock = threading.Lock()


def get_stimulus_queue() -> StimulusQueue:
    """Return the module-level StimulusQueue singleton.

    Returns:
        The shared StimulusQueue instance.
    """
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = StimulusQueue()
    return _singleton
