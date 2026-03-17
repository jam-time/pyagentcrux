"""Tests for apps.dashboard.views -- template views and polling endpoints."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from django.test import Client, RequestFactory

from apps.dashboard.models import DEFAULT_THEME, DEFAULT_WIDGET_ORDER, DashboardPreferences
from apps.dashboard.views import (
    _format_datetime,
    _format_relative,
    _format_time,
    _serialize_prefs,
    _time_ago,
    serve_project,
)


@pytest.fixture()
def client() -> Client:
    return Client()


@pytest.fixture()
def rf() -> RequestFactory:
    return RequestFactory()


class TestHelpers:
    """Tests for view helper functions."""

    def test_format_datetime_none(self) -> None:
        assert _format_datetime(None) is None

    def test_format_datetime_value(self) -> None:
        from datetime import datetime, timezone
        dt = datetime(2026, 3, 13, 12, 0, 0, tzinfo=timezone.utc)
        result = _format_datetime(dt)
        assert '2026-03-13' in result

    def test_time_ago_none(self) -> None:
        assert _time_ago(None) == 'never'

    def test_time_ago_seconds(self) -> None:
        from django.utils import timezone
        from datetime import timedelta
        dt = timezone.now() - timedelta(seconds=30)
        result = _time_ago(dt)
        assert 's ago' in result

    def test_time_ago_minutes(self) -> None:
        from django.utils import timezone
        from datetime import timedelta
        dt = timezone.now() - timedelta(minutes=5)
        result = _time_ago(dt)
        assert 'm ago' in result

    def test_time_ago_hours(self) -> None:
        from django.utils import timezone
        from datetime import timedelta
        dt = timezone.now() - timedelta(hours=3)
        result = _time_ago(dt)
        assert 'h ago' in result

    def test_time_ago_days(self) -> None:
        from django.utils import timezone
        from datetime import timedelta
        dt = timezone.now() - timedelta(days=5)
        result = _time_ago(dt)
        assert 'd ago' in result

    def test_format_time(self) -> None:
        import time as _time
        result = _format_time(_time.time())
        assert ':' in result

    def test_format_relative_seconds(self) -> None:
        import time as _time
        now = _time.time()
        assert 's ago' in _format_relative(now - 10, now)

    def test_format_relative_minutes(self) -> None:
        import time as _time
        now = _time.time()
        assert 'm ago' in _format_relative(now - 120, now)

    def test_format_relative_hours(self) -> None:
        import time as _time
        now = _time.time()
        assert 'h ago' in _format_relative(now - 7200, now)

    def test_format_relative_days(self) -> None:
        import time as _time
        now = _time.time()
        assert 'd ago' in _format_relative(now - 200000, now)


class TestSerializePrefs:
    """Tests for _serialize_prefs helper."""

    def test_serializes_all_fields(self) -> None:
        prefs = DashboardPreferences(
            title='Test',
            subtitle='sub',
            theme={'accent': '#fff'},
            widget_order=['a'],
            widget_visibility={'a': True},
            polling_interval=10,
        )
        data = _serialize_prefs(prefs)
        assert data['title'] == 'Test'
        assert data['subtitle'] == 'sub'
        assert data['polling_interval'] == 10

    def test_defaults_on_empty(self) -> None:
        prefs = DashboardPreferences(
            theme={},
            widget_order=[],
            widget_visibility={},
        )
        data = _serialize_prefs(prefs)
        assert data['theme'] == DEFAULT_THEME
        assert data['widget_order'] == DEFAULT_WIDGET_ORDER


@pytest.mark.django_db
class TestApiDashboardSettings:
    """Tests for api_dashboard_settings endpoint."""

    def test_get_returns_preferences(self, client: Client) -> None:
        DashboardPreferences.load()
        resp = client.get('/api/dashboard/settings/')
        assert resp.status_code == 200
        data = resp.json()
        assert 'title' in data
        assert 'theme' in data

    def test_post_updates_title(self, client: Client) -> None:
        DashboardPreferences.load()
        resp = client.post(
            '/api/dashboard/settings/',
            data=json.dumps({'title': 'New Title'}),
            content_type='application/json',
        )
        assert resp.status_code == 200
        assert resp.json()['title'] == 'New Title'

    def test_patch_updates_theme(self, client: Client) -> None:
        DashboardPreferences.load()
        resp = client.patch(
            '/api/dashboard/settings/',
            data=json.dumps({'theme': {'accent': '#ff0000'}}),
            content_type='application/json',
        )
        assert resp.status_code == 200
        assert resp.json()['theme']['accent'] == '#ff0000'

    def test_invalid_json_returns_400(self, client: Client) -> None:
        resp = client.post(
            '/api/dashboard/settings/',
            data='not json',
            content_type='application/json',
        )
        assert resp.status_code == 400

    def test_polling_interval_clamped(self, client: Client) -> None:
        DashboardPreferences.load()
        resp = client.post(
            '/api/dashboard/settings/',
            data=json.dumps({'polling_interval': 999}),
            content_type='application/json',
        )
        assert resp.status_code == 200
        assert resp.json()['polling_interval'] == 60

    def test_polling_interval_minimum(self, client: Client) -> None:
        DashboardPreferences.load()
        resp = client.post(
            '/api/dashboard/settings/',
            data=json.dumps({'polling_interval': 0}),
            content_type='application/json',
        )
        assert resp.status_code == 200
        assert resp.json()['polling_interval'] == 1


@pytest.mark.django_db
class TestApiBrainState:
    """Tests for api_brain_state endpoint."""

    def test_empty_state(self, client: Client) -> None:
        from apps.brain.models import RegionState
        RegionState.objects.all().delete()
        resp = client.get('/api/dashboard/brain/')
        assert resp.status_code == 200
        data = resp.json()
        assert data['mode'] == 'low_op'
        assert data['regions'] == []


@pytest.mark.django_db
class TestApiConversation:
    """Tests for api_conversation endpoint."""

    def test_no_messages_returns_absent(self, client: Client) -> None:
        resp = client.get('/api/dashboard/conversation/')
        assert resp.status_code == 200
        data = resp.json()
        assert data['conversation_state'] == 'absent'


@pytest.mark.django_db
class TestApiMessages:
    """Tests for api_messages endpoint."""

    def test_empty_messages(self, client: Client) -> None:
        from apps.brain.models import BusMessage
        BusMessage.objects.all().delete()
        resp = client.get('/api/dashboard/messages/')
        assert resp.status_code == 200
        assert resp.json()['messages'] == []

    def test_custom_limit(self, client: Client) -> None:
        resp = client.get('/api/dashboard/messages/?limit=5')
        assert resp.status_code == 200


@pytest.mark.django_db
class TestApiEscalations:
    """Tests for api_escalations endpoint."""

    def test_empty_escalations(self, client: Client) -> None:
        from apps.brain.models import Escalation
        Escalation.objects.all().delete()
        resp = client.get('/api/dashboard/escalations/')
        assert resp.status_code == 200
        assert resp.json()['escalations'] == []


@pytest.mark.django_db
class TestApiPulseState:
    """Tests for api_pulse_state endpoint."""

    def test_no_state_returns_not_started(self, client: Client) -> None:
        resp = client.get('/api/dashboard/pulse/')
        assert resp.status_code == 200
        data = resp.json()
        assert data['is_running'] is False
        assert data['mode'] == 'not_started'


@pytest.mark.django_db
class TestApiSms:
    """Tests for api_sms endpoint."""

    def test_empty_sms(self, client: Client) -> None:
        resp = client.get('/api/dashboard/sms/')
        assert resp.status_code == 200
        assert resp.json()['messages'] == []


@pytest.mark.django_db
class TestApiSessions:
    """Tests for api_sessions endpoint."""

    def test_empty_sessions(self, client: Client) -> None:
        resp = client.get('/api/dashboard/sessions/')
        assert resp.status_code == 200
        assert resp.json()['sessions'] == []


@pytest.mark.django_db
class TestApiTimelineActivity:
    """Tests for api_timeline_activity endpoint."""

    def test_returns_regions_as_dict_of_cell_arrays(self, client: Client) -> None:
        """Regression: regions must be a dict of {name: [{count, timestamp}, ...]},
        not a flat list of names. The JS buildHeatmap calls regions[name].forEach()."""
        resp = client.get('/api/dashboard/timeline/activity/')
        assert resp.status_code == 200
        data = resp.json()
        assert 'regions' in data
        regions = data['regions']
        # regions must be an object/dict, not an array
        assert isinstance(regions, dict), f'Expected dict, got {type(regions)}'
        # Each region value must be a list of cell objects with count and timestamp
        for name, cells in regions.items():
            assert isinstance(cells, list), f'{name}: expected list, got {type(cells)}'
            if cells:
                assert 'count' in cells[0], f'{name}: cell missing "count" key'
                assert 'timestamp' in cells[0], f'{name}: cell missing "timestamp" key'

    def test_empty_activity(self, client: Client) -> None:
        from apps.brain.models import BusMessage
        BusMessage.objects.all().delete()
        resp = client.get('/api/dashboard/timeline/activity/')
        assert resp.status_code == 200
        data = resp.json()
        # All regions should have zero counts
        for name, cells in data['regions'].items():
            assert all(c['count'] == 0 for c in cells)


class TestServeProject:
    """Tests for serve_project view."""

    def test_nonexistent_file_raises_404(self, rf: RequestFactory) -> None:
        from django.http import Http404
        request = rf.get('/projects/test.html')

        with patch('apps.dashboard.views.settings') as mock_settings:
            mock_settings.PYAGENTCRUX_FREE_TIME_DIR = Path('/nonexistent/dir')
            with pytest.raises(Http404):
                serve_project(request, 'test.html')

    def test_directory_traversal_raises_404(self, rf: RequestFactory, tmp_path: Path) -> None:
        from django.http import Http404
        request = rf.get('/projects/../../etc/passwd')
        projects_dir = tmp_path / 'projects'
        projects_dir.mkdir()

        with patch('apps.dashboard.views.settings') as mock_settings:
            mock_settings.PYAGENTCRUX_FREE_TIME_DIR = projects_dir
            with pytest.raises(Http404):
                serve_project(request, '../../etc/passwd')

    def test_non_html_raises_404(self, rf: RequestFactory, tmp_path: Path) -> None:
        from django.http import Http404
        projects_dir = tmp_path / 'projects'
        projects_dir.mkdir()
        (projects_dir / 'data.json').write_text('{}', encoding='utf-8')
        request = rf.get('/projects/data.json')

        with patch('apps.dashboard.views.settings') as mock_settings:
            mock_settings.PYAGENTCRUX_FREE_TIME_DIR = projects_dir
            with pytest.raises(Http404):
                serve_project(request, 'data.json')

    def test_serves_html_file(self, rf: RequestFactory, tmp_path: Path) -> None:
        projects_dir = tmp_path / 'projects'
        projects_dir.mkdir()
        (projects_dir / 'test.html').write_text('<h1>Hello</h1>', encoding='utf-8')
        request = rf.get('/projects/test.html')

        with patch('apps.dashboard.views.settings') as mock_settings:
            mock_settings.PYAGENTCRUX_FREE_TIME_DIR = projects_dir
            resp = serve_project(request, 'test.html')
            assert resp.status_code == 200
            assert b'Hello' in resp.content
