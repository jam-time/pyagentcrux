"""Tests for apps.dashboard.api_views -- chat and TTS endpoints."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from django.test import Client

from apps.dashboard.api_views import _combine_offset


@pytest.fixture()
def api_client() -> Client:
    return Client()


@pytest.mark.django_db
class TestChatAPI:
    """Tests for the chat send endpoint."""

    def test_chat_endpoint_valid_request(self, api_client) -> None:
        with patch('apps.dashboard.api_views._inject_into_brain', return_value=True):
            resp = api_client.post(
                '/api/chat/send/',
                data=json.dumps({'message': 'Hello Agent'}),
                content_type='application/json',
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data['status'] == 'ok'
        assert 'message_id' in data

    def test_chat_endpoint_missing_message(self, api_client) -> None:
        resp = api_client.post(
            '/api/chat/send/',
            data=json.dumps({}),
            content_type='application/json',
        )
        assert resp.status_code == 400
        assert 'error' in resp.json()

    def test_chat_endpoint_empty_message(self, api_client) -> None:
        resp = api_client.post(
            '/api/chat/send/',
            data=json.dumps({'message': '   '}),
            content_type='application/json',
        )
        assert resp.status_code == 400

    def test_chat_endpoint_invalid_json(self, api_client) -> None:
        resp = api_client.post(
            '/api/chat/send/',
            data='not json at all',
            content_type='application/json',
        )
        assert resp.status_code == 400


@pytest.mark.django_db
class TestTTSAPI:
    """Tests for the TTS voice endpoint."""

    def test_tts_returns_audio(self, api_client) -> None:
        fake_audio = b'\xff\xfb\x90\x00' * 100

        async def fake_stream():
            yield {'type': 'audio', 'data': fake_audio}

        mock_communicate = MagicMock()
        mock_communicate.stream = fake_stream

        with (
            patch('apps.dashboard.api_views._get_tts_voice', return_value=('en-US-AriaNeural', '+0%', '+0Hz')),
            patch('apps.dashboard.api_views._read_amygdala_emotion', return_value=None),
            patch.dict('sys.modules', {'edge_tts': MagicMock()}) as _,
        ):
            import sys
            sys.modules['edge_tts'].Communicate.return_value = mock_communicate

            resp = api_client.post(
                '/api/voice/tts/',
                data=json.dumps({'text': 'Hello world'}),
                content_type='application/json',
            )

        assert resp.status_code == 200
        assert resp['Content-Type'] == 'audio/mpeg'

    def test_tts_empty_text(self, api_client) -> None:
        resp = api_client.post(
            '/api/voice/tts/',
            data=json.dumps({'text': ''}),
            content_type='application/json',
        )
        assert resp.status_code == 400
        assert resp.json()['error'] == 'Empty text'

    def test_tts_text_too_long(self, api_client) -> None:
        resp = api_client.post(
            '/api/voice/tts/',
            data=json.dumps({'text': 'x' * 5001}),
            content_type='application/json',
        )
        assert resp.status_code == 400
        assert 'too long' in resp.json()['error']

    def test_tts_invalid_json(self, api_client) -> None:
        resp = api_client.post(
            '/api/voice/tts/',
            data='bad',
            content_type='application/json',
        )
        assert resp.status_code == 400


class TestCombineOffset:
    """Tests for _combine_offset prosody helper."""

    def test_integer_offsets(self) -> None:
        assert _combine_offset('+0%', '+10%') == '+10%'
        assert _combine_offset('+5%', '-3%') == '+2%'

    def test_float_offsets(self) -> None:
        """Float values like '+10.5%' should not raise ValueError."""
        result = _combine_offset('+10.5%', '+5%')
        assert result == '+16%'

    def test_float_both_sides(self) -> None:
        result = _combine_offset('+2.5Hz', '+3.7Hz')
        assert result == '+6Hz'

    def test_negative_result(self) -> None:
        result = _combine_offset('+5%', '-10%')
        assert result == '-5%'

    def test_zero_result(self) -> None:
        result = _combine_offset('+5%', '-5%')
        assert result == '+0%'

    def test_invalid_base_returns_base(self) -> None:
        assert _combine_offset('bad', '+5%') == 'bad'
