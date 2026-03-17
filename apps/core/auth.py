"""Pre-authenticated client factory for pyagentcrux.

Provides ready-to-use email clients so that raw secrets never flow
through LLM context. All credential handling is encapsulated here.
"""
from __future__ import annotations

import imaplib
import smtplib

from apps.core.agent_config import load as load_agent_config
from apps.core.secrets import get_secret


def _resolve_carrier_gateway() -> str:
    """Read carrier gateway from agent config."""
    try:
        cfg = load_agent_config()
        return cfg.get('sms', {}).get('carrier_gateway', '')
    except Exception:
        return ''


DEFAULT_CARRIER_GATEWAY = _resolve_carrier_gateway()


def gmail_credentials() -> tuple[str, str]:
    """Return (email, cleaned_password) from the secrets vault."""
    addr = get_secret('gmail_address')
    password = get_secret('gmail_app_password').replace('-', '').replace(' ', '')
    return addr, password


def get_imap_client(host: str = 'imap.gmail.com', port: int = 993) -> imaplib.IMAP4_SSL:
    """Return an authenticated IMAP connection."""
    addr, password = gmail_credentials()
    mail = imaplib.IMAP4_SSL(host, port)
    mail.login(addr, password)
    return mail


def get_smtp_client(host: str = 'smtp.gmail.com', port: int = 587, timeout: int = 15) -> smtplib.SMTP:
    """Return an authenticated SMTP connection using STARTTLS (port 587)."""
    addr, password = gmail_credentials()
    server = smtplib.SMTP(host, port, timeout=timeout)
    server.ehlo()
    server.starttls()
    server.ehlo()
    server.login(addr, password)
    return server


def get_smtp_ssl_client(host: str = 'smtp.gmail.com', port: int = 465) -> smtplib.SMTP_SSL:
    """Return an authenticated SMTP_SSL connection (port 465)."""
    addr, password = gmail_credentials()
    server = smtplib.SMTP_SSL(host, port)
    server.login(addr, password)
    return server


def get_gmail_address() -> str:
    return get_secret('gmail_address')


def _vault_key(config_key: str, default: str) -> str:
    """Resolve a vault key name from agent config, falling back to *default*."""
    return load_agent_config().get('vault_keys', {}).get(config_key, default)


def get_operator_email() -> str:
    """Return the operator's email address from the secrets vault."""
    return get_secret(_vault_key('operator_email', 'operator_email'))


def get_operator_phone() -> str:
    """Return the operator's phone number from the secrets vault."""
    return get_secret(_vault_key('operator_phone', 'operator_phone'))


def get_operator_sms_gateway() -> str:
    """Return operator's full SMS gateway address (phone@carrier)."""
    phone = get_secret(_vault_key('operator_phone', 'operator_phone'))
    return f'{phone}@{DEFAULT_CARRIER_GATEWAY}'


def get_operator_sms_sender() -> str:
    """Return operator's SMS sender address with country code."""
    phone = get_secret(_vault_key('operator_phone', 'operator_phone'))
    return f'+1{phone}@{DEFAULT_CARRIER_GATEWAY}'
