"""Outbox routing -- dispatch outbound messages to the appropriate channel.

Routes messages to web chat (dashboard Message records) or SMS (via the
sms service transport). Each channel records the message and handles
delivery independently.
"""
from __future__ import annotations

import logging

from apps.pulse.models import Message

__all__ = ['route_message']

logger = logging.getLogger(__name__)


def route_message(msg_type: str, text: str, metadata: dict | None = None) -> dict:
    """Route an outbound message to the appropriate delivery channel.

    Args:
        msg_type: Channel type -- 'web_chat' or 'sms'.
        text: Message body text.
        metadata: Optional channel-specific metadata.
            For 'sms': may contain 'image_path' for MMS.

    Returns:
        Dict with 'status' key and channel-specific details.

    Raises:
        ValueError: If msg_type is not a recognized channel.
    """
    metadata = metadata or {}

    if msg_type == 'web_chat':
        return _route_web_chat(text)
    elif msg_type == 'sms':
        return _route_sms(text, metadata)
    else:
        raise ValueError(f'Unknown message type: {msg_type!r}')


def _route_web_chat(text: str) -> dict:
    """Create an outbound web_chat Message record.

    Args:
        text: Message body.

    Returns:
        Dict with status and message_id.
    """
    msg = Message.objects.create(
        direction='outbound',
        sender='web_chat',
        text=text,
        processed=True,
    )
    logger.info('Outbox routed web_chat message (id=%d)', msg.id)
    return {'status': 'ok', 'message_id': msg.id}


def _route_sms(text: str, metadata: dict) -> dict:
    """Send an SMS/MMS via the sms service.

    Args:
        text: Message body.
        metadata: May contain 'image_path' for MMS.

    Returns:
        Dict with status.
    """
    from apps.sms.service import send_sms

    image_path = metadata.get('image_path')
    send_sms(text, image_path=image_path)
    logger.info('Outbox routed SMS message (image=%s)', bool(image_path))
    return {'status': 'ok'}
