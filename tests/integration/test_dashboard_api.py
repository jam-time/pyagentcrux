"""Integration tests for dashboard API endpoints.

Tests chat send/receive, chat history ordering, TTS synthesis,
emotion/amygdala state, dashboard settings CRUD, and avatar selection.
All tests use the real Django test client and database with mocked
inference and TTS engines.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from django.test import Client

from apps.brain.models import RegionState
from apps.dashboard.models import DashboardPreferences, DEFAULT_THEME, DEFAULT_WIDGET_ORDER, DEFAULT_WIDGET_VISIBILITY
from apps.pulse.models import Message


pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _post_json(client: Client, url: str, data: dict[str, Any]) -> Any:
    """POST JSON to a URL and return the parsed response."""
    return client.post(
        url,
        data=json.dumps(data),
        content_type='application/json',
    )


def _patch_json(client: Client, url: str, data: dict[str, Any]) -> Any:
    """PATCH JSON to a URL and return the parsed response."""
    return client.patch(
        url,
        data=json.dumps(data),
        content_type='application/json',
    )


# ---------------------------------------------------------------------------
# Chat send & receive
# ---------------------------------------------------------------------------


@pytest.mark.django_db
def test_chat_send_and_receive(client: Client) -> None:
    """POST a chat message, verify Message record created and response shape."""
    with patch('apps.dashboard.api_views._inject_into_brain', return_value=False):
        resp = _post_json(client, '/api/chat/send/', {'message': 'Hello from test'})

    assert resp.status_code == 200
    body = resp.json()
    assert body['status'] == 'ok'
    assert 'message_id' in body

    msg = Message.objects.get(id=body['message_id'])
    assert msg.text == 'Hello from test'
    assert msg.direction == 'inbound'
    assert msg.sender == 'web_chat'
    assert msg.processed is True


@pytest.mark.django_db
def test_chat_send_empty_message(client: Client) -> None:
    """Sending an empty message returns 400."""
    resp = _post_json(client, '/api/chat/send/', {'message': ''})
    assert resp.status_code == 400
    assert 'error' in resp.json()


@pytest.mark.django_db
def test_chat_send_invalid_json(client: Client) -> None:
    """Sending malformed JSON returns 400."""
    resp = client.post(
        '/api/chat/send/',
        data='not json',
        content_type='application/json',
    )
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Chat history ordering
# ---------------------------------------------------------------------------


@pytest.mark.django_db
def test_chat_history_ordering(client: Client) -> None:
    """Multiple messages returned in chronological order with pagination."""
    texts = [f'Message {i}' for i in range(5)]
    with patch('apps.dashboard.api_views._inject_into_brain', return_value=False):
        for text in texts:
            resp = _post_json(client, '/api/chat/send/', {'message': text})
            assert resp.status_code == 200

    # Fetch all history
    resp = client.get('/api/chat/history/')
    assert resp.status_code == 200
    body = resp.json()
    messages = body['messages']
    assert len(messages) == 5

    # Verify chronological order (earliest first)
    for i, msg in enumerate(messages):
        assert msg['text'] == texts[i]
        assert msg['direction'] == 'inbound'
        assert msg['id'] is not None
        assert msg['created_at'] is not None

    # Test limit parameter
    resp = client.get('/api/chat/history/?limit=2')
    body = resp.json()
    assert len(body['messages']) == 2

    # Test since_id polling
    first_id = messages[2]['id']
    resp = client.get(f'/api/chat/history/?since_id={first_id}')
    body = resp.json()
    assert len(body['messages']) == 2
    assert all(m['id'] > first_id for m in body['messages'])


# ---------------------------------------------------------------------------
# TTS endpoint
# ---------------------------------------------------------------------------


@pytest.mark.django_db
def test_tts_endpoint_returns_audio(client: Client) -> None:
    """POST text to TTS endpoint, verify audio bytes returned (mock edge-tts)."""
    fake_audio = b'\xff\xfb\x90\x00' * 100  # fake MP3 bytes

    mock_communicate = MagicMock()

    async def fake_stream():
        yield {'type': 'audio', 'data': fake_audio}

    mock_communicate.return_value.stream = fake_stream

    with patch.dict('sys.modules', {'edge_tts': MagicMock()}):
        import sys
        edge_tts_mock = sys.modules['edge_tts']
        edge_tts_mock.Communicate = mock_communicate

        resp = _post_json(client, '/api/voice/tts/', {'text': 'Hello world'})

    assert resp.status_code == 200
    assert resp['Content-Type'] == 'audio/mpeg'

    content = b''.join(resp.streaming_content)
    assert len(content) > 0


@pytest.mark.django_db
def test_tts_endpoint_empty_text(client: Client) -> None:
    """TTS with empty text returns 400."""
    resp = _post_json(client, '/api/voice/tts/', {'text': ''})
    assert resp.status_code == 400


@pytest.mark.django_db
def test_tts_endpoint_text_too_long(client: Client) -> None:
    """TTS with text > 5000 chars returns 400."""
    resp = _post_json(client, '/api/voice/tts/', {'text': 'x' * 5001})
    assert resp.status_code == 400
    assert 'too long' in resp.json()['error']


# ---------------------------------------------------------------------------
# Emotion endpoint (amygdala state)
# ---------------------------------------------------------------------------


@pytest.mark.django_db
def test_emotion_endpoint_returns_amygdala_state(client: Client) -> None:
    """GET emotion via avatar endpoint, verify amygdala vector dimensions."""
    RegionState.objects.create(
        region='amygdala',
        state={
            'description': 'cheerful and excited',
            'valence': 0.8,
            'arousal': 0.7,
            'curiosity': 0.5,
            'warmth': 0.9,
            'desire': 0.3,
            'creativity': 0.6,
        },
        is_healthy=True,
    )

    with patch('apps.dashboard.gallery_views.search_avatar', return_value={
        'filename': 'cheerful_sunny.png',
        'relative_path': 'cheerful_sunny.png',
    }):
        resp = client.get('/api/dashboard/avatar/')

    assert resp.status_code == 200
    body = resp.json()
    assert body['description'] == 'cheerful and excited'
    dims = body['dimensions']
    assert dims['valence'] == 0.8
    assert dims['arousal'] == 0.7
    assert dims['curiosity'] == 0.5
    assert dims['warmth'] == 0.9
    assert dims['desire'] == 0.3
    assert dims['creativity'] == 0.6


@pytest.mark.django_db
def test_emotion_endpoint_no_amygdala(client: Client) -> None:
    """Avatar endpoint returns defaults when no amygdala state exists."""
    resp = client.get('/api/dashboard/avatar/')
    assert resp.status_code == 200
    body = resp.json()
    assert body['description'] == 'neutral'
    assert body['dimensions'] == {}


# ---------------------------------------------------------------------------
# Settings API CRUD
# ---------------------------------------------------------------------------


@pytest.mark.django_db
def test_settings_api_crud(client: Client) -> None:
    """GET/PATCH settings, verify persistence across requests."""
    # GET defaults
    resp = client.get('/api/dashboard/settings/')
    assert resp.status_code == 200
    body = resp.json()
    assert body['title'] == 'pyagentcrux'
    assert body['subtitle'] == 'neural control plane'
    assert body['theme'] == DEFAULT_THEME
    assert body['widget_order'] == DEFAULT_WIDGET_ORDER
    assert body['widget_visibility'] == DEFAULT_WIDGET_VISIBILITY
    assert body['polling_interval'] == 5

    # PATCH title and polling_interval
    resp = _patch_json(client, '/api/dashboard/settings/', {
        'title': 'My Dashboard',
        'polling_interval': 10,
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body['title'] == 'My Dashboard'
    assert body['polling_interval'] == 10

    # Verify persistence via fresh GET
    resp = client.get('/api/dashboard/settings/')
    body = resp.json()
    assert body['title'] == 'My Dashboard'
    assert body['polling_interval'] == 10

    # PATCH theme
    resp = _patch_json(client, '/api/dashboard/settings/', {
        'theme': {'accent': '#ff0000'},
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body['theme']['accent'] == '#ff0000'
    # Other theme keys preserved
    assert body['theme']['background'] == DEFAULT_THEME['background']

    # PATCH widget_visibility
    resp = _patch_json(client, '/api/dashboard/settings/', {
        'widget_visibility': {'brain-status': False},
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body['widget_visibility']['brain-status'] is False
    # Other widgets remain visible
    assert body['widget_visibility']['emotional-state'] is True

    # POST also works for updates
    resp = _post_json(client, '/api/dashboard/settings/', {
        'subtitle': 'updated subtitle',
    })
    assert resp.status_code == 200
    assert resp.json()['subtitle'] == 'updated subtitle'


@pytest.mark.django_db
def test_settings_api_polling_interval_clamped(client: Client) -> None:
    """Polling interval is clamped to [1, 60]."""
    resp = _patch_json(client, '/api/dashboard/settings/', {'polling_interval': 0})
    assert resp.json()['polling_interval'] == 1

    resp = _patch_json(client, '/api/dashboard/settings/', {'polling_interval': 999})
    assert resp.json()['polling_interval'] == 60


# ---------------------------------------------------------------------------
# Avatar selection based on emotion
# ---------------------------------------------------------------------------


@pytest.mark.django_db
def test_avatar_selection_based_on_emotion(client: Client) -> None:
    """Set amygdala state, call avatar endpoint, verify search_avatar called with description."""
    RegionState.objects.create(
        region='amygdala',
        state={
            'description': 'deeply calm and contemplative',
            'valence': 0.6,
            'arousal': 0.2,
        },
        is_healthy=True,
    )

    with patch('apps.dashboard.gallery_views.search_avatar', return_value={
        'filename': 'calm_contemplative.png',
        'relative_path': 'emotions/calm_contemplative.png',
    }) as mock_search:
        resp = client.get('/api/dashboard/avatar/')

    assert resp.status_code == 200
    body = resp.json()
    assert body['avatar'] == 'calm_contemplative.png'
    assert body['avatar_url'] == '/avatar/emotions/calm_contemplative.png'
    mock_search.assert_called_once_with(description='deeply calm and contemplative')


@pytest.mark.django_db
def test_avatar_neutral_skips_search(client: Client) -> None:
    """When amygdala description is 'neutral', search_avatar is not called."""
    RegionState.objects.create(
        region='amygdala',
        state={'description': 'neutral'},
        is_healthy=True,
    )

    with patch('apps.dashboard.gallery_views.search_avatar') as mock_search:
        resp = client.get('/api/dashboard/avatar/')

    assert resp.status_code == 200
    mock_search.assert_not_called()
    assert resp.json()['avatar'] == '01_standing_neutral.png'
