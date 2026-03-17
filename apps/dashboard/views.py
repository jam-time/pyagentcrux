"""Dashboard views -- main template views, helpers, and dashboard settings API."""
from __future__ import annotations

import hmac
import json
import logging
import time as _time
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path

from django.conf import settings
from django.http import Http404, HttpRequest, HttpResponse, JsonResponse
from django.utils import timezone
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_http_methods
from django.views.generic import TemplateView

from apps.brain.models import BrainMode, BusMessage, Escalation, RegionState
from apps.dashboard.models import (
    DEFAULT_THEME,
    DEFAULT_WIDGET_ORDER,
    DEFAULT_WIDGET_VISIBILITY,
    DashboardPreferences,
)
from apps.pulse.models import Message, PulseState, Session

__all__ = [
    'CallView',
    'ChatView',
    'DashboardView',
    'EcosystemView',
    'GalleryView',
    'ProjectsView',
    'RegionDetailView',
    'TimelineView',
    'api_brain_state',
    'api_conversation',
    'api_dashboard_settings',
    'api_escalations',
    'api_messages',
    'api_pulse_state',
    'api_sessions',
    'api_sms',
    'api_timeline_activity',
    'api_timeline_emotional',
    'serve_project',
]

logger = logging.getLogger(__name__)


def require_local_or_token(view_func):
    """Restrict dashboard API views to localhost or valid API token."""
    @wraps(view_func)
    def wrapper(request, *args, **kwargs):
        ip = request.META.get('REMOTE_ADDR', '')
        if ip in ('127.0.0.1', '::1'):
            return view_func(request, *args, **kwargs)
        token = request.headers.get('Authorization', '').replace('Token ', '')
        expected = getattr(settings, 'AGENT_API_TOKEN', '')
        if expected and hmac.compare_digest(token, expected):
            return view_func(request, *args, **kwargs)
        return JsonResponse({'error': 'Authentication required'}, status=401)
    return wrapper


# ---------------------------------------------------------------------------
# Template Views
# ---------------------------------------------------------------------------


class DashboardView(TemplateView):
    """Main dashboard view rendering the widget grid."""

    template_name = 'dashboard/index.html'

    @classmethod
    def as_view(cls, **initkwargs: object) -> object:
        """Wrap view with ensure_csrf_cookie so JS can read the token."""
        view = super().as_view(**initkwargs)
        return ensure_csrf_cookie(view)

    def get_context_data(self, **kwargs: object) -> dict[str, object]:
        """Gather data for all built-in dashboard widgets.

        Returns:
            Template context with widget data.
        """
        context = super().get_context_data(**kwargs)
        regions = RegionState.objects.all()
        context['region_states'] = regions
        context['healthy_count'] = sum(1 for r in regions if r.is_healthy)
        context['unhealthy_count'] = sum(1 for r in regions if not r.is_healthy)
        context['recent_messages'] = BusMessage.objects.order_by('-timestamp')[:20]
        context['brain_mode'] = BrainMode.objects.filter(is_current=True).first()
        context['pulse_state'] = PulseState.objects.first()
        context['recent_sms'] = Message.objects.order_by('-created_at')[:10]
        context['active_escalations'] = Escalation.objects.filter(consumed=False)
        context['recent_sessions'] = Session.objects.order_by('-started_at')[:5]
        context['prefs'] = DashboardPreferences.load()
        return context


class EcosystemView(TemplateView):
    """Ecosystem overview showing service health and status."""

    template_name = 'dashboard/ecosystem.html'


class CallView(TemplateView):
    """Placeholder page for the WebRTC call interface."""

    template_name = 'dashboard/call.html'


class ChatView(TemplateView):
    """Placeholder page for the web chat interface."""

    template_name = 'dashboard/chat.html'


class RegionDetailView(TemplateView):
    """Detail page for a specific brain region."""

    template_name = 'dashboard/region_detail.html'

    def get_context_data(self, **kwargs: object) -> dict[str, object]:
        """Load region state, recent bus messages, and tick history."""
        context = super().get_context_data(**kwargs)
        region_name = self.kwargs['region_name']
        context['region_name'] = region_name
        context['region_state'] = RegionState.objects.filter(region=region_name).first()
        context['recent_messages'] = (
            BusMessage.objects.filter(region=region_name).order_by('-timestamp')[:50]
        )
        return context


class TimelineView(TemplateView):
    """Brain timeline visualization page."""

    template_name = 'dashboard/timeline.html'


class GalleryView(TemplateView):
    """Identity gallery / mood board page."""

    template_name = 'dashboard/gallery.html'


class ProjectsView(TemplateView):
    """Free-time projects gallery."""

    template_name = 'dashboard/projects.html'

    def get_context_data(self, **kwargs: object) -> dict[str, object]:
        context = super().get_context_data(**kwargs)
        projects_dir: Path = settings.PYAGENTCRUX_FREE_TIME_DIR
        projects = []
        if projects_dir.is_dir():
            for f in sorted(projects_dir.glob('*.html')):
                projects.append({
                    'name': f.stem,
                    'label': f.stem.replace('_', ' ').replace('-', ' ').title(),
                    'filename': f.name,
                })
        context['projects'] = projects
        return context


def serve_project(request: HttpRequest, filename: str) -> HttpResponse:
    """Serve a free-time project HTML file.

    Validates path to prevent directory traversal.
    """
    projects_dir: Path = settings.PYAGENTCRUX_FREE_TIME_DIR
    filepath = projects_dir / filename

    try:
        filepath.resolve().relative_to(projects_dir.resolve())
    except ValueError as exc:
        raise Http404 from exc

    if not filepath.is_file() or filepath.suffix.lower() != '.html':
        raise Http404

    content = filepath.read_text(encoding='utf-8')
    return HttpResponse(content, content_type='text/html; charset=utf-8')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _format_datetime(dt: object) -> str | None:
    """Format a datetime for JSON output."""
    if dt is None:
        return None
    return dt.isoformat()


def _time_ago(dt: object) -> str:
    """Human-readable relative time string."""
    if dt is None:
        return 'never'
    now = timezone.now()
    delta = now - dt
    seconds = delta.total_seconds()
    if seconds < 60:
        return f'{int(seconds)}s ago'
    if seconds < 3600:
        return f'{int(seconds / 60)}m ago'
    if seconds < 86400:
        return f'{int(seconds / 3600)}h ago'
    return f'{delta.days}d ago'


# ---------------------------------------------------------------------------
# Dashboard Settings API
# ---------------------------------------------------------------------------

ALLOWED_THEME_KEYS = {'accent', 'background', 'card_color', 'text_color'}
VALID_WIDGET_IDS = set(DEFAULT_WIDGET_ORDER)


@require_local_or_token
@require_http_methods(['GET', 'POST', 'PATCH'])
def api_dashboard_settings(request: HttpRequest) -> JsonResponse:
    """GET/POST/PATCH endpoint for dashboard preferences.

    GET returns current preferences.
    POST/PATCH updates preferences (partial updates supported).
    """
    prefs = DashboardPreferences.load()

    if request.method == 'GET':
        return JsonResponse(_serialize_prefs(prefs))

    try:
        data = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({'error': 'Invalid JSON'}, status=400)

    if 'title' in data:
        prefs.title = str(data['title'])[:200]

    if 'subtitle' in data:
        prefs.subtitle = str(data['subtitle'])[:200]

    if 'theme' in data and isinstance(data['theme'], dict):
        theme = prefs.theme or DEFAULT_THEME.copy()
        for key in ALLOWED_THEME_KEYS:
            if key in data['theme']:
                theme[key] = str(data['theme'][key])[:50]
        prefs.theme = theme

    if 'widget_order' in data and isinstance(data['widget_order'], list):
        order = [str(w) for w in data['widget_order'] if str(w) in VALID_WIDGET_IDS]
        for w in DEFAULT_WIDGET_ORDER:
            if w not in order:
                order.append(w)
        prefs.widget_order = order

    if 'widget_visibility' in data and isinstance(data['widget_visibility'], dict):
        visibility = prefs.widget_visibility or DEFAULT_WIDGET_VISIBILITY.copy()
        for widget_id, visible in data['widget_visibility'].items():
            if str(widget_id) in VALID_WIDGET_IDS:
                visibility[str(widget_id)] = bool(visible)
        prefs.widget_visibility = visibility

    if 'polling_interval' in data:
        raw_interval = data['polling_interval']
        if isinstance(raw_interval, (int, float)) or isinstance(raw_interval, str) and raw_interval.isdigit():
            prefs.polling_interval = max(1, min(int(raw_interval), 60))

    prefs.save()
    return JsonResponse(_serialize_prefs(prefs))


def _serialize_prefs(prefs: DashboardPreferences) -> dict:
    """Serialize DashboardPreferences to a dict for JSON response."""
    return {
        'title': prefs.title,
        'subtitle': prefs.subtitle,
        'theme': prefs.theme or DEFAULT_THEME,
        'widget_order': prefs.widget_order or DEFAULT_WIDGET_ORDER,
        'widget_visibility': prefs.widget_visibility or DEFAULT_WIDGET_VISIBILITY,
        'polling_interval': prefs.polling_interval,
    }


# ---------------------------------------------------------------------------
# Polling Endpoints
# ---------------------------------------------------------------------------


@require_local_or_token
def api_brain_state(request: HttpRequest) -> JsonResponse:
    """JSON endpoint for brain state widget -- mode, region health summary."""
    current_mode = BrainMode.objects.filter(is_current=True).first()
    regions = RegionState.objects.all().order_by('region')

    region_data = [
        {
            'region': r.region,
            'is_healthy': r.is_healthy,
            'last_tick': _format_datetime(r.last_tick),
            'last_tick_ago': _time_ago(r.last_tick),
            'tick_count': r.tick_count,
            'error_count': r.error_count,
            'state': r.state,
        }
        for r in regions
    ]

    return JsonResponse({
        'mode': current_mode.mode if current_mode else 'low_op',
        'total_regions': len(region_data),
        'healthy_count': sum(1 for r in region_data if r['is_healthy']),
        'unhealthy_count': sum(1 for r in region_data if not r['is_healthy']),
        'regions': region_data,
    })


@require_local_or_token
def api_conversation(request: HttpRequest) -> JsonResponse:
    """JSON endpoint for conversation cortex state -- tone, topic, intimacy, valence."""
    msg = BusMessage.objects.filter(region='conversation_cortex').order_by('-timestamp').first()

    if not msg:
        return JsonResponse({
            'conversation_state': 'absent',
            'tone': '',
            'topic': '',
            'intimacy': 0.0,
            'operator_valence': 0.0,
            'seconds_since_message': None,
            'timestamp': None,
        })

    meta = msg.metadata or {}
    return JsonResponse({
        'conversation_state': meta.get('conversation_state', 'absent'),
        'tone': meta.get('tone', ''),
        'topic': meta.get('topic', ''),
        'intimacy': meta.get('intimacy', 0.0),
        'operator_valence': meta.get('operator_valence', 0.0),
        'seconds_since_message': meta.get('seconds_since_message'),
        'timestamp': msg.timestamp,
    })


@require_local_or_token
def api_messages(request: HttpRequest) -> JsonResponse:
    """JSON endpoint for message bus feed."""
    raw_limit = request.GET.get('limit', '20')
    limit = int(raw_limit) if isinstance(raw_limit, str) and raw_limit.isdigit() else 20
    limit = min(limit, 100)

    return JsonResponse({
        'messages': [
            {
                'id': m.id,
                'region': m.region,
                'content': m.content[:200],
                'timestamp': m.timestamp,
                'escalation_score': m.escalation_score,
            }
            for m in BusMessage.objects.order_by('-timestamp')[:limit]
        ],
    })


@require_local_or_token
def api_escalations(request: HttpRequest) -> JsonResponse:
    """JSON endpoint for active escalations."""
    return JsonResponse({
        'escalations': [
            {
                'id': e.id,
                'triggered_by': e.triggered_by,
                'score': e.escalation_score,
                'context': e.context_summary[:300],
                'created_at': _format_datetime(e.created_at),
            }
            for e in Escalation.objects.filter(consumed=False).order_by('-created_at')[:20]
        ],
    })


@require_local_or_token
def api_pulse_state(request: HttpRequest) -> JsonResponse:
    """JSON endpoint for pulse daemon status."""
    state = PulseState.objects.first()
    if not state:
        return JsonResponse({
            'is_running': False,
            'mode': 'not_started',
            'session_count': 0,
            'last_session_start': None,
            'last_session_end': None,
        })

    return JsonResponse({
        'is_running': state.is_running,
        'mode': state.mode,
        'session_count': state.session_count,
        'pid': state.pid,
        'last_session_start': _format_datetime(state.last_session_start),
        'last_session_end': _format_datetime(state.last_session_end),
    })


@require_local_or_token
def api_sms(request: HttpRequest) -> JsonResponse:
    """JSON endpoint for recent SMS messages."""
    raw_limit = request.GET.get('limit', '10')
    limit = int(raw_limit) if isinstance(raw_limit, str) and raw_limit.isdigit() else 10
    limit = min(limit, 50)

    return JsonResponse({
        'messages': [
            {
                'id': m.id,
                'direction': m.direction,
                'text': m.text[:300],
                'sender': m.sender,
                'processed': m.processed,
                'created_at': _format_datetime(m.created_at),
            }
            for m in Message.objects.order_by('-created_at')[:limit]
        ],
    })


@require_local_or_token
def api_sessions(request: HttpRequest) -> JsonResponse:
    """JSON endpoint for recent sessions."""
    raw_limit = request.GET.get('limit', '5')
    limit = int(raw_limit) if isinstance(raw_limit, str) and raw_limit.isdigit() else 5
    limit = min(limit, 20)

    return JsonResponse({
        'sessions': [
            {
                'id': s.id,
                'session_type': s.session_type,
                'model': s.model,
                'started_at': _format_datetime(s.started_at),
                'ended_at': _format_datetime(s.ended_at),
                'token_count': s.token_count,
            }
            for s in Session.objects.order_by('-started_at')[:limit]
        ],
    })


# ---------------------------------------------------------------------------
# Timeline Endpoints
# ---------------------------------------------------------------------------

_EMOTIONAL_DIMENSIONS = ('valence', 'arousal', 'curiosity', 'warmth', 'desire', 'creativity')

_ALL_REGIONS = [
    'amygdala', 'sensory', 'thalamus', 'hippocampus', 'social_cortex',
    'temporal_cortex', 'metacognition', 'conversation_cortex', 'prefrontal_cortex',
]


def _format_time(ts: float) -> str:
    """Format a UNIX timestamp as HH:MM local time."""
    return datetime.fromtimestamp(ts, tz=UTC).strftime('%H:%M')


def _format_relative(ts: float, now: float) -> str:
    """Format a UNIX timestamp as a human-readable relative string."""
    delta = now - ts
    if delta < 60:
        return f'{int(delta)}s ago'
    if delta < 3600:
        return f'{int(delta / 60)}m ago'
    if delta < 86400:
        return f'{int(delta / 3600)}h ago'
    return f'{int(delta / 86400)}d ago'


@require_local_or_token
@require_http_methods(['GET'])
def api_timeline_emotional(request: HttpRequest) -> JsonResponse:
    """Emotional timeline data -- 6D amygdala dimensions and conversation context over time."""
    raw_hours = request.GET.get('hours', '6')
    hours = int(raw_hours) if isinstance(raw_hours, str) and raw_hours.isdigit() else 6
    hours = min(hours, 48)

    now = _time.time()
    cutoff = now - (hours * 3600)

    amygdala_msgs = BusMessage.objects.filter(
        region='amygdala', timestamp__gte=cutoff,
    ).order_by('timestamp')

    points = [
        {
            'ts': msg.timestamp,
            'time': datetime.fromtimestamp(msg.timestamp, tz=UTC).strftime('%H:%M'),
            'relative': _format_relative(msg.timestamp, now),
            'label': (msg.metadata or {}).get('description', msg.content[:60]),
            **{dim: (msg.metadata or {}).get(dim, 0.0) for dim in _EMOTIONAL_DIMENSIONS},
        }
        for msg in amygdala_msgs
    ]

    conv_msgs = BusMessage.objects.filter(
        region='conversation_cortex', timestamp__gte=cutoff,
    ).order_by('timestamp')

    conversation_points = [
        {
            'ts': msg.timestamp,
            'time': datetime.fromtimestamp(msg.timestamp, tz=UTC).strftime('%H:%M'),
            'state': (msg.metadata or {}).get('conversation_state', 'absent'),
            'tone': (msg.metadata or {}).get('tone', ''),
            'topic': (msg.metadata or {}).get('topic', ''),
            'intimacy': (msg.metadata or {}).get('intimacy', 0.0),
            'operator_valence': (msg.metadata or {}).get('operator_valence', 0.0),
        }
        for msg in conv_msgs
    ]

    latest_amygdala = {}
    if points:
        last = points[-1]
        latest_amygdala = {dim: last.get(dim, 0.0) for dim in _EMOTIONAL_DIMENSIONS}
        latest_amygdala['description'] = last.get('label', '')

    latest_conversation = {}
    if conversation_points:
        latest_conversation = conversation_points[-1].copy()

    return JsonResponse({
        'points': points,
        'conversation_points': conversation_points,
        'latest_amygdala': latest_amygdala,
        'latest_conversation': latest_conversation,
        'earliest_ts': cutoff,
        'latest_ts': now,
        'total_messages': BusMessage.objects.count(),
    })


@require_local_or_token
@require_http_methods(['GET'])
def api_timeline_activity(request: HttpRequest) -> JsonResponse:
    """Region activity heatmap data -- message counts bucketed by 5-minute intervals."""
    raw_hours = request.GET.get('hours', '6')
    hours = int(raw_hours) if isinstance(raw_hours, str) and raw_hours.isdigit() else 6
    hours = min(hours, 48)

    now = _time.time()
    bucket_seconds = 300  # 5 minutes
    max_buckets = 200
    total_buckets = min(int(hours * 3600 / bucket_seconds), max_buckets)

    cutoff = now - (total_buckets * bucket_seconds)

    messages = BusMessage.objects.filter(timestamp__gte=cutoff).values_list('region', 'timestamp')

    counts: dict[str, list[int]] = {r: [0] * total_buckets for r in _ALL_REGIONS}
    timestamps = [
        cutoff + (i * bucket_seconds)
        for i in range(total_buckets)
    ]

    for region, ts in messages:
        if region not in counts:
            continue
        idx = int((ts - cutoff) / bucket_seconds)
        if 0 <= idx < total_buckets:
            counts[region][idx] += 1

    # Build regions dict in the format the JS expects: {name: [{count, timestamp}, ...]}
    regions: dict[str, list[dict]] = {}
    for name in _ALL_REGIONS:
        regions[name] = [
            {'count': counts[name][i], 'timestamp': timestamps[i]}
            for i in range(total_buckets)
        ]

    return JsonResponse({
        'regions': regions,
        'bucket_seconds': bucket_seconds,
    })
