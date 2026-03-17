"""Tests for apps.sms.models -- GatewayConfig and SMSMessage."""
from __future__ import annotations

import pytest

from apps.sms.models import GatewayConfig, SMSMessage


@pytest.mark.django_db
class TestGatewayConfig:
    """Tests for the GatewayConfig model."""

    def test_create_and_str(self) -> None:
        gw = GatewayConfig.objects.create(
            name='default',
            carrier_gateway='msg.fi.google.com',
            recipient_phone='5551234567',
        )
        assert str(gw) == 'default'

    def test_defaults(self) -> None:
        gw = GatewayConfig.objects.create(carrier_gateway='gw.com', recipient_phone='123')
        assert gw.smtp_host == 'smtp.gmail.com'
        assert gw.smtp_port == 587
        assert gw.is_active is True

    def test_timestamps(self) -> None:
        gw = GatewayConfig.objects.create(carrier_gateway='gw.com', recipient_phone='123')
        assert gw.created_at is not None
        assert gw.updated_at is not None


@pytest.mark.django_db
class TestSMSMessage:
    """Tests for the SMSMessage model."""

    def test_create_and_str(self) -> None:
        gw = GatewayConfig.objects.create(carrier_gateway='gw.com', recipient_phone='123')
        msg = SMSMessage.objects.create(
            gateway=gw,
            direction='outbound',
            text='Hello from agent!',
        )
        assert 'outbound' in str(msg)
        assert 'Hello from agent!' in str(msg)

    def test_str_truncates_long_text(self) -> None:
        msg = SMSMessage.objects.create(
            direction='inbound',
            text='A' * 100,
        )
        assert len(str(msg)) <= 80  # direction + ': ' + 60 chars

    def test_defaults(self) -> None:
        msg = SMSMessage.objects.create(direction='outbound', text='test')
        assert msg.delivered is False
        assert msg.error == ''
        assert msg.sent_at is None

    def test_gateway_set_null_on_delete(self) -> None:
        gw = GatewayConfig.objects.create(carrier_gateway='gw.com', recipient_phone='123')
        msg = SMSMessage.objects.create(gateway=gw, direction='outbound', text='test')
        gw.delete()
        msg.refresh_from_db()
        assert msg.gateway is None

    def test_timestamps(self) -> None:
        msg = SMSMessage.objects.create(direction='outbound', text='test')
        assert msg.created_at is not None
