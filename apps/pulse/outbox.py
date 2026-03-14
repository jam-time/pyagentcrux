"""Outbox processor for outbound messages.

Polls the Django Message model for unprocessed outbound messages and sends
them via a pluggable SMS transport. Supports retry with exponential backoff
per message, and logs failures without crashing the loop.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from asgiref.sync import sync_to_async
from django.utils import timezone

from apps.pulse.models import Message

__all__ = ['OutboxProcessor']

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_BASE_BACKOFF_SECONDS = 2.0


class OutboxProcessor:
    """Processes outbound messages and sends via configured transport.

    Polls the Message table for unprocessed outbound messages on a fixed
    interval. Each message is sent via the injected transport callable
    with retry logic.

    Args:
        transport: Callable that sends SMS. Signature: (text, image_path=None) -> bool.
        poll_interval: Seconds between outbox polls.
    """

    def __init__(self, transport: Callable[..., Any], poll_interval: int = 5) -> None:
        self._transport = transport
        self._poll_interval = poll_interval
        self._running = False

    async def _send_with_retry(self, text: str, image_path: str = '') -> bool:
        """Send a message via transport with async-safe retry logic.

        Args:
            text: Message body.
            image_path: Optional image path for MMS.

        Returns:
            True if sent successfully.
        """
        preview = text[:50] + '...' if len(text) > 50 else text

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                kwargs: dict[str, Any] = {}
                if image_path:
                    kwargs['image_path'] = image_path

                result = await sync_to_async(self._transport)(text, **kwargs)
                if result is not False:
                    logger.info('SMS sent (attempt %d): %s', attempt, preview)
                    return True
                logger.warning('SMS transport returned failure (attempt %d): %s', attempt, preview)
            except Exception as exc:
                logger.error('SMS send error (attempt %d): %s -- %s', attempt, exc, preview)

            if attempt < _MAX_RETRIES:
                backoff = _BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
                await asyncio.sleep(backoff)

        logger.error('SMS send failed after %d attempts: %s', _MAX_RETRIES, preview)
        return False

    async def process(self) -> int:
        """Check for unprocessed outbound messages and send them.

        Returns:
            Number of messages successfully processed.
        """
        messages = await sync_to_async(list)(
            Message.objects.filter(direction='outbound', processed=False, send_failed=False)
            .order_by('created_at')[:10]
        )

        processed_count = 0
        for msg in messages:
            msg.send_attempts += 1
            success = await self._send_with_retry(msg.text, msg.image_path)
            if success:
                msg.processed = True
                msg.processed_at = timezone.now()
                await sync_to_async(msg.save)(update_fields=['processed', 'processed_at', 'send_attempts'])
                processed_count += 1
            else:
                if msg.send_attempts >= _MAX_RETRIES:
                    msg.send_failed = True
                    msg.processed = True  # exclude from future polling
                    logger.error('Permanently failed outbound message id=%d after %d attempts: %s',
                                 msg.pk, msg.send_attempts, msg.text[:80])
                    # Publish failure to bus so operator can be notified
                    try:
                        from apps.brain.engine import BrainEngine
                        bus = BrainEngine.get_bus()
                        if bus is not None:
                            await bus.publish(
                                region='system.notify',
                                content=f'SMS delivery failed after {_MAX_RETRIES} attempts: {msg.text[:100]}',
                                escalation_score=0.5,
                                metadata={'msg_id': msg.pk},
                            )
                    except Exception as exc:
                        logger.warning('Could not publish SMS failure to brain bus: %s', exc)
                await sync_to_async(msg.save)(update_fields=['processed', 'send_attempts', 'send_failed'])

        return processed_count

    async def start(self) -> None:
        """Start the outbox processing loop."""
        self._running = True
        logger.info('Outbox processor starting (poll_interval=%ds)', self._poll_interval)

        while self._running:
            try:
                count = await self.process()
                if count > 0:
                    logger.info('Outbox processed %d message(s)', count)
            except Exception as exc:
                logger.error('Outbox processing error: %s', exc)

            await asyncio.sleep(self._poll_interval)

        logger.info('Outbox processor stopped')

    async def stop(self) -> None:
        """Signal the processor to stop."""
        self._running = False
