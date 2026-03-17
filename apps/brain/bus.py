"""Async message bus backed by Django ORM."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from collections.abc import Callable, Coroutine
from typing import Any

from asgiref.sync import sync_to_async

from apps.brain.models import BusMessage as BusMessageModel

logger = logging.getLogger(__name__)

MAX_BUFFER = 500
DEFAULT_FRESHNESS_MAX_AGE = 120.0


class MessageBus:
    """Async pub/sub message bus backed by Django ORM.

    Messages are published to named regions and persisted to the
    BusMessage Django model. Subscribers receive messages via
    async callbacks.
    """

    def __init__(self) -> None:
        self._subscribers: dict[str, list[Callable[..., Coroutine[Any, Any, None]]]] = defaultdict(list)
        self._wildcard_subscribers: list[Callable[..., Coroutine[Any, Any, None]]] = []
        self._message_buffer: list[dict[str, Any]] = []
        self._buffer_lock = asyncio.Lock()
        self._last_publish_at: dict[str, float] = {}

    async def publish(
        self,
        region: str,
        content: str,
        escalation_score: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Publish a message: persist to ORM and notify subscribers."""
        ts = time.time()
        meta = metadata or {}

        self._last_publish_at[region] = ts

        msg = {
            'region': region,
            'content': content,
            'timestamp': ts,
            'escalation_score': escalation_score,
            'metadata': meta,
        }

        try:
            await sync_to_async(BusMessageModel.objects.create)(
                region=region,
                content=content,
                timestamp=ts,
                escalation_score=escalation_score,
                metadata=meta,
            )
        except Exception as e:
            logger.error('Failed to persist bus message from %s: %s', region, e)
            return
        else:
            async with self._buffer_lock:
                self._message_buffer.append(msg)
                if len(self._message_buffer) > MAX_BUFFER:
                    dropped = len(self._message_buffer) - MAX_BUFFER
                    self._message_buffer = self._message_buffer[-MAX_BUFFER:]
                    logger.debug('Bus buffer trimmed, dropped %d oldest message(s)', dropped)

        callbacks = list(self._subscribers.get(region, [])) + list(self._wildcard_subscribers)
        if callbacks:
            results = await asyncio.gather(*(cb(msg) for cb in callbacks), return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    logger.exception('Subscriber callback failed for region %s: %s', region, result)

    def is_fresh(self, region: str, max_age_seconds: float = DEFAULT_FRESHNESS_MAX_AGE) -> bool:
        """Check whether a region has published recently.

        Args:
            region: The region name to check.
            max_age_seconds: Maximum age in seconds before data is considered stale.

        Returns:
            True if the region published within max_age_seconds, or if no
            publish timestamp is recorded (backwards compatible -- assumes fresh).
        """
        last_ts = self._last_publish_at.get(region)
        if last_ts is None:
            return True
        return (time.time() - last_ts) <= max_age_seconds

    def get_region_age(self, region: str) -> float | None:
        """Return seconds since the region last published, or None if unknown."""
        last_ts = self._last_publish_at.get(region)
        if last_ts is None:
            return None
        return time.time() - last_ts

    async def get_recent(
        self,
        region: str | None = None,
        limit: int = 20,
        since: float | None = None,
    ) -> list[dict[str, Any]]:
        """Get recent messages from the database."""
        def _query() -> list[dict[str, Any]]:
            qs = BusMessageModel.objects.all()
            if region is not None:
                qs = qs.filter(region=region)
            if since is not None:
                qs = qs.filter(timestamp__gte=since)
            fields = ('region', 'content', 'timestamp', 'escalation_score', 'metadata')
            messages = list(
                qs.order_by('-timestamp')[:limit].values(*fields)
            )
            messages.reverse()
            return messages

        return await sync_to_async(_query)()

    def subscribe(self, region: str, callback: Callable[..., Coroutine[Any, Any, None]]) -> None:
        """Subscribe to messages from a specific region, or '*' for all."""
        if region == '*':
            self._wildcard_subscribers.append(callback)
            logger.info('Wildcard subscriber registered')
        else:
            self._subscribers[region].append(callback)
            logger.info('Subscriber registered for region %s', region)

    async def drain(self) -> list[dict[str, Any]]:
        """Drain all buffered messages since the last drain."""
        async with self._buffer_lock:
            messages = self._message_buffer.copy()
            self._message_buffer.clear()
        return messages

    async def prune(self, max_age_hours: int = 24) -> int:
        """Remove messages older than max_age_hours."""
        cutoff = time.time() - (max_age_hours * 3600)

        def _delete() -> int:
            result = BusMessageModel.objects.filter(timestamp__lt=cutoff).delete()
            return result[0]

        count = await sync_to_async(_delete)()
        if count:
            logger.info('Pruned %d bus messages older than %d hours', count, max_age_hours)
        return count
