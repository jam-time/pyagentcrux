"""SMS service -- send and record SMS/MMS messages.

Bridges the SMTP transport with Django ORM persistence. All outbound
messages are recorded as SMSMessage rows. Credentials are resolved from
Django settings (env vars) or from the secrets vault as fallback.
"""
from __future__ import annotations

import logging

from django.conf import settings
from django.utils import timezone

from apps.core.auth import DEFAULT_CARRIER_GATEWAY, get_gmail_address, get_operator_phone
from apps.core.secrets import get_secret
from apps.sms.models import GatewayConfig, SMSMessage
from apps.sms.transport import SMTPCarrierTransport

__all__ = ['send_sms', 'send_call_link']

logger = logging.getLogger(__name__)

_SMS_CHAR_LIMIT = 160


def _get_transport() -> SMTPCarrierTransport:
    """Build an SMTP transport from Django settings or agent vault fallback.

    Returns:
        Configured SMTPCarrierTransport.

    Raises:
        RuntimeError: If no credentials are available.
    """
    username = getattr(settings, 'PYAGENTCRUX_SMTP_USERNAME', '')
    password = getattr(settings, 'PYAGENTCRUX_SMTP_PASSWORD', '')
    gateway = getattr(settings, 'PYAGENTCRUX_SMS_CARRIER_GATEWAY', '')
    recipient = getattr(settings, 'PYAGENTCRUX_SMS_RECIPIENT', '')

    # If Django settings are configured, use them directly.
    if username and password and gateway and recipient:
        return SMTPCarrierTransport(
            smtp_host=getattr(settings, 'PYAGENTCRUX_SMTP_HOST', 'smtp.gmail.com'),
            smtp_port=getattr(settings, 'PYAGENTCRUX_SMTP_PORT', 587),
            username=username,
            password=password,
            carrier_gateway=gateway,
            recipient_phone=recipient,
        )

    # Fallback: use pyagentcrux secrets vault.
    try:
        email = get_gmail_address()
        pwd = get_secret('gmail_app_password').replace('-', '').replace(' ', '')
        phone = get_operator_phone()

        return SMTPCarrierTransport(
            smtp_host='smtp.gmail.com',
            smtp_port=587,
            username=email,
            password=pwd,
            carrier_gateway=DEFAULT_CARRIER_GATEWAY,
            recipient_phone=phone,
        )
    except Exception as exc:
        raise RuntimeError(
            'No SMS credentials configured. Set PYAGENTCRUX_SMTP_* and '
            'PYAGENTCRUX_SMS_* in .env, or ensure secrets vault is accessible.'
        ) from exc


def _get_or_create_gateway() -> GatewayConfig:
    """Get or create the default GatewayConfig record."""
    gateway, _ = GatewayConfig.objects.get_or_create(
        name='default',
        defaults={
            'carrier_gateway': getattr(settings, 'PYAGENTCRUX_SMS_CARRIER_GATEWAY', ''),
            'recipient_phone': getattr(settings, 'PYAGENTCRUX_SMS_RECIPIENT', ''),
            'smtp_host': getattr(settings, 'PYAGENTCRUX_SMTP_HOST', 'smtp.gmail.com'),
            'smtp_port': getattr(settings, 'PYAGENTCRUX_SMTP_PORT', 587),
            'is_active': True,
        },
    )
    return gateway


def send_sms(message: str, image_path: str | None = None) -> SMSMessage:
    """Send an SMS/MMS and record it in the database.

    Args:
        message: Text message body.
        image_path: Optional path to an image file for MMS.

    Returns:
        The created SMSMessage record.

    Raises:
        RuntimeError: On transport failure.
    """
    if len(message) > _SMS_CHAR_LIMIT and image_path is None:
        logger.warning(
            'Message is %d chars (exceeds %d-char SMS limit).',
            len(message), _SMS_CHAR_LIMIT,
        )

    transport = _get_transport()
    gateway = _get_or_create_gateway()

    # Create message record (pending).
    sms_record = SMSMessage.objects.create(
        gateway=gateway,
        direction='outbound',
        text=message,
        delivered=False,
    )

    try:
        transport.send(message, image_path=image_path)
        sms_record.delivered = True
        sms_record.sent_at = timezone.now()
        sms_record.save(update_fields=['delivered', 'sent_at'])
        logger.info('SMS sent and recorded (id=%d)', sms_record.pk)
    except RuntimeError as exc:
        sms_record.error = str(exc)
        sms_record.save(update_fields=['error'])
        logger.error('SMS send failed: %s', exc)
        raise

    return sms_record


def send_call_link(message: str | None = None) -> SMSMessage:
    """Send an SMS with a call link.

    Args:
        message: Optional custom prefix. Defaults to 'Want to talk?'.

    Returns:
        The created SMSMessage record.
    """
    base_url = settings.AGENT_CALL_URL.rstrip('/')
    prefix = message or 'Want to talk?'
    full_message = f'{prefix} {base_url}/call'
    return send_sms(full_message)
