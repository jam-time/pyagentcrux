"""SMS transport via SMTP carrier email gateway.

Sends SMS/MMS messages by emailing the carrier's email-to-SMS gateway
(e.g., Google Fi's msg.fi.google.com). Supports plain text SMS and
image attachments for MMS.

Configuration is pulled from Django settings. If the carrier gateway
is not configured, the transport returns None (pulse runs without SMS).
"""
from __future__ import annotations

import logging
import smtplib
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

from django.conf import settings

from apps.core.auth import DEFAULT_CARRIER_GATEWAY, get_operator_phone, gmail_credentials

__all__ = ['SMTPCarrierTransport', 'get_sms_transport']

logger = logging.getLogger(__name__)

_SUBTYPE_MAP = {
    '.jpg': 'jpeg', '.jpeg': 'jpeg', '.png': 'png',
    '.webp': 'webp', '.gif': 'gif', '.bmp': 'bmp',
}


class SMTPCarrierTransport:
    """Sends SMS via SMTP to a carrier email gateway.

    Constructs an email message and sends it via SMTP with STARTTLS.
    Supports plain text SMS and MMS with image attachments.

    Args:
        smtp_host: SMTP server hostname.
        smtp_port: SMTP server port (typically 587 for STARTTLS).
        username: SMTP login username (email address).
        password: SMTP login password (app password).
        carrier_gateway: Carrier gateway domain (e.g., msg.fi.google.com).
        recipient_phone: Recipient phone number (digits only).
    """

    def __init__(
        self,
        smtp_host: str,
        smtp_port: int,
        username: str,
        password: str,
        carrier_gateway: str,
        recipient_phone: str,
    ) -> None:
        if not carrier_gateway:
            raise ValueError(
                'carrier_gateway is required (e.g. msg.fi.google.com) '
                '— check sms.carrier_gateway in agent_config.yaml'
            )
        if not recipient_phone:
            raise ValueError('recipient_phone is required — check vault key operator_phone')
        if not username or not password:
            raise ValueError('SMTP credentials are required — check vault keys gmail_address and gmail_app_password')
        self._smtp_host = smtp_host
        self._smtp_port = smtp_port
        self._username = username
        self._password = password
        self._carrier_gateway = carrier_gateway
        self._recipient_phone = recipient_phone

    def send(self, text: str, image_path: str | None = None) -> bool:
        """Send an SMS or MMS message.

        Args:
            text: Message body text.
            image_path: Optional path to an image file for MMS.

        Returns:
            True on success.

        Raises:
            RuntimeError: On SMTP or connection failure.
        """
        recipient = f'{self._recipient_phone}@{self._carrier_gateway}'

        msg = (  # noqa: SIM108
            self._build_mms(text, Path(image_path))
            if image_path and Path(image_path).exists()
            else MIMEText(text)
        )

        msg['From'] = self._username
        msg['To'] = recipient
        msg['Subject'] = ''  # SMS gateways ignore subject

        try:
            with smtplib.SMTP(self._smtp_host, self._smtp_port, timeout=30) as server:
                server.starttls()
                server.login(self._username, self._password)
                server.send_message(msg)
        except smtplib.SMTPAuthenticationError as exc:
            raise RuntimeError('SMTP authentication failed -- check credentials') from exc
        except smtplib.SMTPException as exc:
            raise RuntimeError(f'SMTP failure: {exc}') from exc
        except OSError as exc:
            raise RuntimeError(f'Connection failed: {exc}') from exc

        logger.info('SMS sent to %s...%s', self._recipient_phone[:3], self._recipient_phone[-4:])
        return True

    def _build_mms(self, text: str, image_path: Path) -> MIMEMultipart:
        """Build a multipart MMS message with text and image.

        Args:
            text: Message body.
            image_path: Path to image file.

        Returns:
            Constructed MIMEMultipart message.
        """
        msg = MIMEMultipart()
        msg.attach(MIMEText(text))

        ext = image_path.suffix.lower()
        subtype = _SUBTYPE_MAP.get(ext, 'jpeg')
        img_data = image_path.read_bytes()

        img_attachment = MIMEImage(img_data, _subtype=subtype)
        img_attachment.add_header(
            'Content-Disposition', 'attachment', filename=image_path.name,
        )
        msg.attach(img_attachment)

        logger.debug('MMS attachment: %s (%d bytes)', image_path.name, len(img_data))
        return msg


def _transport_from_vault() -> SMTPCarrierTransport | None:
    """Build SMS transport from encrypted vault credentials.

    Returns:
        SMTPCarrierTransport if vault has the required secrets, None otherwise.
    """
    try:
        username, password = gmail_credentials()
        recipient_phone = get_operator_phone()

        if not username or not password or not recipient_phone:
            return None

        logger.info('SMS transport initialized from vault credentials')
        return SMTPCarrierTransport(
            smtp_host='smtp.gmail.com',
            smtp_port=587,
            username=username,
            password=password,
            carrier_gateway=DEFAULT_CARRIER_GATEWAY,
            recipient_phone=recipient_phone,
        )
    except KeyError as exc:
        logger.debug('Vault credentials unavailable for SMS transport: %s', exc)
        return None


def _transport_from_settings() -> SMTPCarrierTransport | None:
    """Build SMS transport from Django settings (fallback).

    Returns:
        SMTPCarrierTransport if Django settings are configured, None otherwise.
    """
    gateway = getattr(settings, 'PYAGENTCRUX_SMS_CARRIER_GATEWAY', '')
    if not gateway:
        return None

    username = getattr(settings, 'PYAGENTCRUX_SMTP_USERNAME', '')
    password = getattr(settings, 'PYAGENTCRUX_SMTP_PASSWORD', '')
    if not username or not password:
        logger.warning('SMS gateway configured but SMTP credentials missing in Django settings')
        return None

    logger.info('SMS transport initialized from Django settings')
    return SMTPCarrierTransport(
        smtp_host=getattr(settings, 'PYAGENTCRUX_SMTP_HOST', 'smtp.gmail.com'),
        smtp_port=getattr(settings, 'PYAGENTCRUX_SMTP_PORT', 587),
        username=username,
        password=password,
        carrier_gateway=gateway,
        recipient_phone=getattr(settings, 'PYAGENTCRUX_SMS_RECIPIENT', ''),
    )


def get_sms_transport() -> SMTPCarrierTransport | None:
    """Get configured SMS transport, trying vault credentials first.

    Resolution order:
        1. Encrypted vault via apps.core.auth / apps.core.secrets
        2. Django settings (PYAGENTCRUX_SMTP_* / PYAGENTCRUX_SMS_*)

    Returns:
        SMTPCarrierTransport instance if configured, None otherwise.
    """
    return _transport_from_vault() or _transport_from_settings()
