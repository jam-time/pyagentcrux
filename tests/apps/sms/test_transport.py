"""Tests for apps.sms.transport -- SMTP carrier SMS transport."""
from __future__ import annotations

import smtplib
from unittest.mock import MagicMock, patch

import pytest

from apps.sms.transport import SMTPCarrierTransport


@pytest.fixture()
def transport() -> SMTPCarrierTransport:
    return SMTPCarrierTransport(
        smtp_host='smtp.test.com',
        smtp_port=587,
        username='test@test.com',
        password='password123',
        carrier_gateway='msg.test.com',
        recipient_phone='5551234567',
    )


class TestTransport:
    """Tests for SMTPCarrierTransport.send()."""

    def test_send_sms(self, transport) -> None:
        mock_server = MagicMock()
        with patch('apps.sms.transport.smtplib.SMTP', return_value=mock_server):
            mock_server.__enter__ = MagicMock(return_value=mock_server)
            mock_server.__exit__ = MagicMock(return_value=False)

            result = transport.send('Hello from test')

        assert result is True
        mock_server.starttls.assert_called_once()
        mock_server.login.assert_called_once_with('test@test.com', 'password123')
        mock_server.send_message.assert_called_once()

    def test_send_failure_handling(self, transport) -> None:
        mock_server = MagicMock()
        mock_server.login.side_effect = smtplib.SMTPAuthenticationError(535, b'Bad credentials')

        with (
            patch('apps.sms.transport.smtplib.SMTP', return_value=mock_server),
            pytest.raises(RuntimeError, match='SMTP authentication failed'),
        ):
            mock_server.__enter__ = MagicMock(return_value=mock_server)
            mock_server.__exit__ = MagicMock(return_value=False)
            transport.send('This will fail')

    def test_send_connection_failure(self, transport) -> None:
        with (
            patch('apps.sms.transport.smtplib.SMTP', side_effect=OSError('Connection refused')),
            pytest.raises(RuntimeError, match='Connection failed'),
        ):
            transport.send('No connection')

    def test_send_mms_with_image(self, transport, tmp_path) -> None:
        image_path = tmp_path / 'photo.png'
        image_path.write_bytes(b'\x89PNG\r\n\x1a\n' + b'\x00' * 100)

        mock_server = MagicMock()
        with patch('apps.sms.transport.smtplib.SMTP', return_value=mock_server):
            mock_server.__enter__ = MagicMock(return_value=mock_server)
            mock_server.__exit__ = MagicMock(return_value=False)

            result = transport.send('Check this out', image_path=str(image_path))

        assert result is True
        # Verify multipart message was sent
        sent_msg = mock_server.send_message.call_args[0][0]
        assert sent_msg.is_multipart()
