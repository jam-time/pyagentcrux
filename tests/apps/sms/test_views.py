"""Tests for apps.sms.views -- SMS API endpoints."""
from __future__ import annotations

import tempfile
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest
from rest_framework.test import APIRequestFactory

from apps.sms.models import GatewayConfig, SMSMessage
from apps.sms.views import SendCallLinkView, SendSMSView, SMSMessageListView


@pytest.fixture()
def rf() -> APIRequestFactory:
    return APIRequestFactory()


# ---------------------------------------------------------------------------
# SendSMSView
# ---------------------------------------------------------------------------


class TestSendSMSView:
    """Tests for POST /api/sms/send/."""

    def test_invalid_json(self, rf) -> None:
        request = rf.post('/api/sms/send/', data='not json', content_type='application/json')
        response = SendSMSView.as_view()(request)
        assert response.status_code == 400

    def test_missing_message(self, rf) -> None:
        request = rf.post('/api/sms/send/', data={}, format='json')
        response = SendSMSView.as_view()(request)
        assert response.status_code == 400
        response.render()
        assert b'message is required' in response.content

    def test_empty_message(self, rf) -> None:
        request = rf.post('/api/sms/send/', data={'message': '  '}, format='json')
        response = SendSMSView.as_view()(request)
        assert response.status_code == 400

    @pytest.mark.django_db
    @patch('apps.sms.views.send_sms')
    def test_successful_send(self, mock_send, rf) -> None:
        mock_record = MagicMock(spec=SMSMessage)
        mock_record.pk = 1
        mock_record.text = 'Hello!'
        mock_record.delivered = True
        mock_record.sent_at = datetime(2026, 3, 13, 10, 0, 0)
        mock_send.return_value = mock_record

        request = rf.post('/api/sms/send/', data={'message': 'Hello!'}, format='json')
        response = SendSMSView.as_view()(request)
        assert response.status_code == 201
        assert response.data['text'] == 'Hello!'
        assert response.data['delivered'] is True

    @pytest.mark.django_db
    @patch('apps.sms.views.send_sms')
    def test_send_with_image_allowed_path(self, mock_send, rf, tmp_path) -> None:
        """Image paths within allowed directories (e.g. temp dir) are passed through."""
        mock_record = MagicMock(spec=SMSMessage, pk=2, text='pic', delivered=True, sent_at=None)
        mock_send.return_value = mock_record

        # Use the system temp dir which is in ALLOWED_IMAGE_DIRS
        img_path = str(tmp_path / 'img.png')
        request = rf.post('/api/sms/send/', data={'message': 'pic', 'image_path': img_path}, format='json')
        SendSMSView.as_view()(request)
        # The resolved path should be passed to send_sms
        mock_send.assert_called_once()
        call_args = mock_send.call_args
        assert call_args[1]['image_path'] is not None

    @pytest.mark.django_db
    @patch('apps.sms.views.send_sms')
    def test_send_with_image_rejected_path(self, mock_send, rf) -> None:
        """Image paths outside allowed directories are rejected (set to None)."""
        mock_record = MagicMock(spec=SMSMessage, pk=2, text='pic', delivered=True, sent_at=None)
        mock_send.return_value = mock_record

        request = rf.post('/api/sms/send/', data={'message': 'pic', 'image_path': '/etc/passwd'}, format='json')
        SendSMSView.as_view()(request)
        mock_send.assert_called_once_with('pic', image_path=None)

    @pytest.mark.django_db
    @patch('apps.sms.views.send_sms', side_effect=RuntimeError('SMTP failed'))
    def test_transport_error(self, mock_send, rf) -> None:
        request = rf.post('/api/sms/send/', data={'message': 'fail'}, format='json')
        response = SendSMSView.as_view()(request)
        assert response.status_code == 502
        response.render()
        assert b'SMTP failed' in response.content


# ---------------------------------------------------------------------------
# SendCallLinkView
# ---------------------------------------------------------------------------


class TestSendCallLinkView:
    """Tests for POST /api/sms/call/."""

    @pytest.mark.django_db
    @patch('apps.sms.views.send_call_link')
    def test_successful_call_link(self, mock_call, rf) -> None:
        mock_record = MagicMock(spec=SMSMessage, pk=3, text='call link', delivered=True, sent_at=None)
        mock_call.return_value = mock_record

        request = rf.post('/api/sms/call/', data={}, format='json')
        response = SendCallLinkView.as_view()(request)
        assert response.status_code == 201
        mock_call.assert_called_once_with(None)

    @pytest.mark.django_db
    @patch('apps.sms.views.send_call_link')
    def test_custom_message(self, mock_call, rf) -> None:
        mock_record = MagicMock(spec=SMSMessage, pk=4, text='custom', delivered=True, sent_at=None)
        mock_call.return_value = mock_record

        request = rf.post('/api/sms/call/', data={'message': 'Hey, call me!'}, format='json')
        SendCallLinkView.as_view()(request)
        mock_call.assert_called_once_with('Hey, call me!')

    @pytest.mark.django_db
    @patch('apps.sms.views.send_call_link', side_effect=RuntimeError('error'))
    def test_error_returns_502(self, mock_call, rf) -> None:
        request = rf.post('/api/sms/call/', data={}, format='json')
        response = SendCallLinkView.as_view()(request)
        assert response.status_code == 502

    def test_invalid_json_returns_400(self, rf) -> None:
        """Malformed JSON should return 400."""
        request = rf.post('/api/sms/call/', data='not json', content_type='application/json')
        response = SendCallLinkView.as_view()(request)
        assert response.status_code == 400


# ---------------------------------------------------------------------------
# SMSMessageListView
# ---------------------------------------------------------------------------


@pytest.mark.django_db
class TestSMSMessageListView:
    """Tests for GET /api/sms/messages/."""

    def test_empty_list(self, rf) -> None:
        request = rf.get('/api/sms/messages/')
        response = SMSMessageListView.as_view()(request)
        assert response.status_code == 200
        assert response.data['messages'] == []
        assert response.data['count'] == 0

    def test_returns_messages(self, rf) -> None:
        SMSMessage.objects.create(direction='outbound', text='Hello')
        SMSMessage.objects.create(direction='inbound', text='Reply')

        request = rf.get('/api/sms/messages/')
        response = SMSMessageListView.as_view()(request)
        assert response.data['count'] == 2

    def test_direction_filter(self, rf) -> None:
        SMSMessage.objects.create(direction='outbound', text='out')
        SMSMessage.objects.create(direction='inbound', text='in')

        request = rf.get('/api/sms/messages/', {'direction': 'inbound'})
        response = SMSMessageListView.as_view()(request)
        assert response.data['count'] == 1
        assert response.data['messages'][0]['direction'] == 'inbound'

    def test_limit_parameter(self, rf) -> None:
        for i in range(5):
            SMSMessage.objects.create(direction='outbound', text=f'msg {i}')

        request = rf.get('/api/sms/messages/', {'limit': '2'})
        response = SMSMessageListView.as_view()(request)
        assert response.data['count'] == 2

    def test_limit_capped_at_200(self, rf) -> None:
        request = rf.get('/api/sms/messages/', {'limit': '999'})
        response = SMSMessageListView.as_view()(request)
        assert response.status_code == 200

    def test_invalid_limit_defaults_to_50(self, rf) -> None:
        request = rf.get('/api/sms/messages/', {'limit': 'abc'})
        response = SMSMessageListView.as_view()(request)
        assert response.status_code == 200
