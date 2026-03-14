"""Tests for apps.dashboard.outbox -- outbound message routing."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from apps.dashboard.outbox import route_message


@pytest.mark.django_db
class TestRouteMessage:
    """Tests for route_message dispatch."""

    def test_web_chat_creates_message(self) -> None:
        result = route_message('web_chat', 'Hello from web')
        assert result['status'] == 'ok'
        assert 'message_id' in result

        from apps.pulse.models import Message
        msg = Message.objects.get(id=result['message_id'])
        assert msg.direction == 'outbound'
        assert msg.sender == 'web_chat'
        assert msg.text == 'Hello from web'
        assert msg.processed is True

    @patch('apps.sms.service.send_sms')
    def test_sms_calls_send_sms(self, mock_send: MagicMock) -> None:
        result = route_message('sms', 'Hello via SMS')
        assert result['status'] == 'ok'
        mock_send.assert_called_once_with('Hello via SMS', image_path=None)

    @patch('apps.sms.service.send_sms')
    def test_sms_with_image(self, mock_send: MagicMock) -> None:
        result = route_message('sms', 'Check this out', metadata={'image_path': '/tmp/pic.png'})
        assert result['status'] == 'ok'
        mock_send.assert_called_once_with('Check this out', image_path='/tmp/pic.png')

    def test_unknown_type_raises(self) -> None:
        with pytest.raises(ValueError, match='Unknown message type'):
            route_message('carrier_pigeon', 'coo')

    def test_none_metadata_defaults_to_empty(self) -> None:
        result = route_message('web_chat', 'test', metadata=None)
        assert result['status'] == 'ok'
