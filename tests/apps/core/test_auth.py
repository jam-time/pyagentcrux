"""Tests for apps.core.auth -- credential factory and email client builders."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from apps.core.auth import (
    DEFAULT_CARRIER_GATEWAY,
    get_gmail_address,
    get_imap_client,
    get_operator_email,
    get_operator_phone,
    get_operator_sms_gateway,
    get_operator_sms_sender,
    get_smtp_client,
    get_smtp_ssl_client,
    gmail_credentials,
)


class TestGmailCredentials:
    """Tests for gmail_credentials."""

    @patch('apps.core.auth.get_secret')
    def test_returns_cleaned_password(self, mock_secret) -> None:
        mock_secret.side_effect = lambda k: {
            'gmail_address': 'test@gmail.com',
            'gmail_app_password': 'ab-cd ef-gh',
        }[k]
        addr, pwd = gmail_credentials()
        assert addr == 'test@gmail.com'
        assert pwd == 'abcdefgh'

    @patch('apps.core.auth.get_secret')
    def test_password_without_separators(self, mock_secret) -> None:
        mock_secret.side_effect = lambda k: {
            'gmail_address': 'a@b.com',
            'gmail_app_password': 'plainpassword',
        }[k]
        _, pwd = gmail_credentials()
        assert pwd == 'plainpassword'


class TestGetImapClient:
    """Tests for get_imap_client."""

    @patch('apps.core.auth.imaplib.IMAP4_SSL')
    @patch('apps.core.auth.gmail_credentials', return_value=('a@b.com', 'pass'))
    def test_creates_and_logs_in(self, mock_creds, mock_imap) -> None:
        mock_conn = MagicMock()
        mock_imap.return_value = mock_conn

        client = get_imap_client()
        mock_imap.assert_called_once_with('imap.gmail.com', 993)
        mock_conn.login.assert_called_once_with('a@b.com', 'pass')
        assert client is mock_conn

    @patch('apps.core.auth.imaplib.IMAP4_SSL')
    @patch('apps.core.auth.gmail_credentials', return_value=('a@b.com', 'pass'))
    def test_custom_host_port(self, mock_creds, mock_imap) -> None:
        mock_imap.return_value = MagicMock()
        get_imap_client(host='custom.host', port=1234)
        mock_imap.assert_called_once_with('custom.host', 1234)


class TestGetSmtpClient:
    """Tests for get_smtp_client."""

    @patch('apps.core.auth.smtplib.SMTP')
    @patch('apps.core.auth.gmail_credentials', return_value=('a@b.com', 'pass'))
    def test_creates_with_starttls(self, mock_creds, mock_smtp) -> None:
        mock_server = MagicMock()
        mock_smtp.return_value = mock_server

        server = get_smtp_client()
        mock_smtp.assert_called_once_with('smtp.gmail.com', 587, timeout=15)
        mock_server.ehlo.assert_called()
        mock_server.starttls.assert_called_once()
        mock_server.login.assert_called_once_with('a@b.com', 'pass')
        assert server is mock_server


class TestGetSmtpSslClient:
    """Tests for get_smtp_ssl_client."""

    @patch('apps.core.auth.smtplib.SMTP_SSL')
    @patch('apps.core.auth.gmail_credentials', return_value=('a@b.com', 'pass'))
    def test_creates_ssl_connection(self, mock_creds, mock_smtp_ssl) -> None:
        mock_server = MagicMock()
        mock_smtp_ssl.return_value = mock_server

        server = get_smtp_ssl_client()
        mock_smtp_ssl.assert_called_once_with('smtp.gmail.com', 465)
        mock_server.login.assert_called_once_with('a@b.com', 'pass')
        assert server is mock_server


class TestGetGmailAddress:
    """Tests for get_gmail_address."""

    @patch('apps.core.auth.get_secret', return_value='me@gmail.com')
    def test_returns_address(self, mock_secret) -> None:
        assert get_gmail_address() == 'me@gmail.com'
        mock_secret.assert_called_once_with('gmail_address')


class TestGetOperatorInfo:
    """Tests for operator-related helpers."""

    @patch('apps.core.auth.load_agent_config', return_value={})
    @patch('apps.core.auth.get_secret', return_value='op@example.com')
    def test_get_operator_email(self, mock_secret, mock_config) -> None:
        assert get_operator_email() == 'op@example.com'

    @patch('apps.core.auth.load_agent_config', return_value={})
    @patch('apps.core.auth.get_secret', return_value='5551234567')
    def test_get_operator_phone(self, mock_secret, mock_config) -> None:
        assert get_operator_phone() == '5551234567'

    @patch('apps.core.auth.load_agent_config', return_value={})
    @patch('apps.core.auth.get_secret', return_value='5551234567')
    def test_get_operator_sms_gateway(self, mock_secret, mock_config) -> None:
        result = get_operator_sms_gateway()
        assert result == f'5551234567@{DEFAULT_CARRIER_GATEWAY}'

    @patch('apps.core.auth.load_agent_config', return_value={})
    @patch('apps.core.auth.get_secret', return_value='5551234567')
    def test_get_operator_sms_sender(self, mock_secret, mock_config) -> None:
        result = get_operator_sms_sender()
        assert result == f'+15551234567@{DEFAULT_CARRIER_GATEWAY}'

    @patch('apps.core.auth.load_agent_config', return_value={'vault_keys': {'operator_email': 'custom_key'}})
    @patch('apps.core.auth.get_secret', return_value='custom@example.com')
    def test_custom_vault_key(self, mock_secret, mock_config) -> None:
        get_operator_email()
        mock_secret.assert_called_with('custom_key')
