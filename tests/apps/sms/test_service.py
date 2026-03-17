"""Tests for apps.sms.service -- SMS send/record service."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from apps.sms.models import GatewayConfig, SMSMessage


@pytest.mark.django_db
class TestSMSService:
    """Tests for send_sms and receive message recording."""

    def test_send_message(self) -> None:
        from apps.sms.service import send_sms

        mock_transport = MagicMock()
        mock_transport.send.return_value = True

        with patch('apps.sms.service._get_transport', return_value=mock_transport):
            result = send_sms('Hello')

        assert isinstance(result, SMSMessage)
        assert result.direction == 'outbound'
        assert result.text == 'Hello'
        assert result.delivered is True
        mock_transport.send.assert_called_once_with('Hello', image_path=None)

    def test_send_message_with_image(self) -> None:
        from apps.sms.service import send_sms

        mock_transport = MagicMock()
        mock_transport.send.return_value = True

        with patch('apps.sms.service._get_transport', return_value=mock_transport):
            result = send_sms('Photo attached', image_path='/tmp/photo.png')

        assert result.delivered is True
        mock_transport.send.assert_called_once_with('Photo attached', image_path='/tmp/photo.png')

    def test_send_failure_records_error(self) -> None:
        from apps.sms.service import send_sms

        mock_transport = MagicMock()
        mock_transport.send.side_effect = RuntimeError('SMTP failure: timeout')

        with (
            patch('apps.sms.service._get_transport', return_value=mock_transport),
            pytest.raises(RuntimeError, match='SMTP failure'),
        ):
            send_sms('This will fail')

        # Verify error was recorded on the message
        sms = SMSMessage.objects.last()
        assert sms is not None
        assert sms.delivered is False
        assert 'SMTP failure' in sms.error

    def test_receive_message(self) -> None:
        """Inbound SMS messages can be recorded via the model directly."""
        gateway = GatewayConfig.objects.create(
            name='test',
            carrier_gateway='msg.test.com',
            recipient_phone='5551234567',
        )
        sms = SMSMessage.objects.create(
            gateway=gateway,
            direction='inbound',
            text='Test message, what time is it?',
            delivered=True,
        )
        assert sms.direction == 'inbound'
        assert sms.text == 'Test message, what time is it?'
        assert SMSMessage.objects.filter(direction='inbound').count() == 1
