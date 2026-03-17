"""Chat, voice, and outbox API endpoints for the dashboard.

Provides web chat (brain-injected), outbox message routing, and TTS
synthesis endpoints for the dashboard frontend. TTS supports emotional
styling via edge-tts SSML express-as tags (AriaNeural voice).
"""
from __future__ import annotations

import hmac
import io
import json
import logging
from functools import wraps
from pathlib import Path

from django.conf import settings
from django.http import FileResponse, HttpRequest, JsonResponse
from django.views.decorators.http import require_http_methods

from apps.dashboard.outbox import route_message
from apps.pulse.models import Message
from apps.voice.models import VoiceConfig

__all__ = [
    'api_chat_history',
    'api_chat_send',
    'api_outbox_send',
    'api_voice_tts',
    '_combine_offset',
]

logger = logging.getLogger(__name__)


def require_local_or_token(view_func):
    """Restrict dashboard views to localhost or valid API token."""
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


def _combine_offset(base: str, adj: str) -> str:
    """Combine two prosody offsets like '+0%' and '+10.5%'.

    Args:
        base: Base prosody value, e.g. '+0%' or '+2Hz'.
        adj: Adjustment value to add, e.g. '+10%' or '-3Hz'.

    Returns:
        Combined offset string with sign prefix and unit suffix.
        Falls back to *base* on parse errors.
    """
    try:
        base_val = float(base.replace('%', '').replace('Hz', ''))
        adj_val = float(adj.replace('%', '').replace('Hz', ''))
        unit = '%' if '%' in base else 'Hz'
        total = round(base_val + adj_val)
        return f'{total:+d}{unit}'
    except (ValueError, AttributeError):
        return base


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _inject_into_brain(text: str) -> bool:
    """Inject a tagged stimulus into the active brain session.

    Uses the unified injection pipeline. Falls back to the stimulus
    queue if no session is available.

    Args:
        text: Already-tagged text to inject.

    Returns:
        True if injection succeeded, False otherwise.
    """
    from apps.pulse.injection import inject_stimulus
    from apps.pulse.stimulus_queue import PRIORITY_WEB_CHAT

    return inject_stimulus(text, source='web_chat', priority=PRIORITY_WEB_CHAT)


def _get_tts_voice() -> tuple[str, str, str]:
    """Return (voice_name, rate, pitch) from VoiceConfig or defaults.

    Returns:
        Tuple of (voice_name, rate, pitch).
    """
    config = VoiceConfig.objects.filter(is_active=True).first()
    if config:
        return config.voice_name, config.rate, config.pitch
    return 'en-US-AriaNeural', '+10%', '+10Hz'


# ---------------------------------------------------------------------------
# TTS Emotion / Style Support
# ---------------------------------------------------------------------------

# Styles supported by en-US-AriaNeural
VALID_TTS_STYLES: frozenset[str] = frozenset({
    'cheerful', 'sad', 'angry', 'excited', 'friendly', 'hopeful',
    'shouting', 'terrified', 'unfriendly', 'whispering', 'empathetic',
    'calm', 'chat', 'newscast',
})

DEFAULT_TTS_STYLE = 'chat'

# Map amygdala description keywords -> TTS styles.
# Checked in order; first match wins.
_EMOTION_STYLE_MAP: list[tuple[list[str], str]] = [
    (['excited', 'thrilled', 'elated', 'ecstatic'], 'excited'),
    (['cheerful', 'happy', 'joyful', 'delighted', 'playful'], 'cheerful'),
    (['sad', 'melancholy', 'sorrowful', 'down'], 'sad'),
    (['angry', 'frustrated', 'irritated', 'furious'], 'angry'),
    (['hopeful', 'optimistic', 'encouraged'], 'hopeful'),
    (['calm', 'serene', 'peaceful', 'relaxed', 'content'], 'calm'),
    (['terrified', 'scared', 'afraid', 'anxious', 'fearful'], 'terrified'),
    (['empathetic', 'compassionate', 'sympathetic', 'caring'], 'empathetic'),
    (['friendly', 'warm', 'welcoming', 'affectionate'], 'friendly'),
    (['whispering', 'quiet', 'hushed'], 'whispering'),
]


def _read_amygdala_emotion() -> str | None:
    """Read the current amygdala emotional description from state file.

    Returns:
        The emotion description string, or None if unavailable.
    """
    state_dir: Path = getattr(settings, 'AGENT_STATE_DIR', Path())
    state_path = state_dir / 'amygdala_state.json'
    if not state_path.exists():
        return None

    try:
        data = json.loads(state_path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError) as e:
        logger.warning('Failed to read amygdala state for TTS: %s', e)
        return None

    description = data.get('description')
    if isinstance(description, str) and description.strip():
        return description.strip().lower()
    return None


def _map_emotion_to_style(description: str) -> str:
    """Map an amygdala emotion description to a valid TTS style.

    Args:
        description: Lowercase emotion description string.

    Returns:
        A valid TTS style name.
    """
    for keywords, style in _EMOTION_STYLE_MAP:
        for keyword in keywords:
            if keyword in description:
                return style
    return DEFAULT_TTS_STYLE


def _resolve_tts_style(requested_emotion: str | None) -> str:
    """Resolve the TTS style from request or amygdala state.

    Priority:
        1. Explicit emotion from request (if valid)
        2. Auto-detect from amygdala state
        3. Default to 'chat'

    Args:
        requested_emotion: Optional emotion string from the API request.

    Returns:
        A valid TTS style name.
    """
    # Explicit emotion from request
    if requested_emotion:
        cleaned = requested_emotion.strip().lower()
        if cleaned in VALID_TTS_STYLES:
            return cleaned
        logger.info('Requested TTS emotion %r not valid, trying amygdala', requested_emotion)

    # Auto-detect from amygdala
    amygdala_desc = _read_amygdala_emotion()
    if amygdala_desc:
        style = _map_emotion_to_style(amygdala_desc)
        logger.debug('Auto-detected TTS style %r from amygdala: %r', style, amygdala_desc)
        return style

    return DEFAULT_TTS_STYLE




# ---------------------------------------------------------------------------
# Chat Endpoints
# ---------------------------------------------------------------------------


@require_local_or_token
@require_http_methods(['POST'])
def api_chat_send(request: HttpRequest) -> JsonResponse:
    """Accept a web chat message and inject it into the brain.

    The brain processes the message asynchronously; the response will
    arrive via the outbox (polled by the frontend via chat history).

    Accepts JSON: {"message": "user text"}
    Returns JSON: {"status": "ok", "message_id": int}
    """
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({'error': 'Invalid JSON'}, status=400)

    user_text = body.get('message', '').strip()
    if not user_text:
        return JsonResponse({'error': 'Empty message'}, status=400)

    # Store inbound message
    inbound = Message.objects.create(
        direction='inbound',
        text=user_text,
        sender='web_chat',
        processed=True,
    )

    # Inject into the brain as a tagged stimulus
    tagged = f'[Web Chat] {user_text}'
    _inject_into_brain(tagged)

    return JsonResponse({
        'status': 'ok',
        'message_id': inbound.id,
    })


@require_local_or_token
@require_http_methods(['GET'])
def api_chat_history(request: HttpRequest) -> JsonResponse:
    """Return recent web chat messages.

    Query params:
        limit: Max messages to return (default 50, max 200).
        since_id: Only return messages with id > since_id (for polling).

    Returns JSON: {"messages": [{"id", "text", "direction", "created_at"}, ...]}
    """
    raw_limit = request.GET.get('limit', '50')
    limit = int(raw_limit) if isinstance(raw_limit, str) and raw_limit.isdigit() else 50
    limit = min(limit, 200)

    messages = Message.objects.filter(sender='web_chat')

    since_id = request.GET.get('since_id')
    if since_id and since_id.isdigit():
        messages = messages.filter(id__gt=int(since_id))

    messages = messages.order_by('-created_at', '-id')[:limit]

    # Reverse for chronological order in the response
    msgs = list(messages)
    msgs.reverse()

    return JsonResponse({
        'messages': [
            {
                'id': m.id,
                'text': m.text,
                'direction': m.direction,
                'created_at': m.created_at.isoformat() if m.created_at else None,
            }
            for m in msgs
        ],
    })


# ---------------------------------------------------------------------------
# Outbox Endpoint
# ---------------------------------------------------------------------------


@require_local_or_token
@require_http_methods(['POST'])
def api_outbox_send(request: HttpRequest) -> JsonResponse:
    """Route a message to the appropriate outbound channel.

    Accepts JSON: {"type": "web_chat|sms", "text": "...", "metadata": {}}
    Returns JSON: {"status": "ok", ...}
    """
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({'error': 'Invalid JSON'}, status=400)

    msg_type = body.get('type', '').strip()
    text = body.get('text', '').strip()

    if not msg_type:
        return JsonResponse({'error': 'Missing "type" field'}, status=400)
    if not text:
        return JsonResponse({'error': 'Missing "text" field'}, status=400)

    metadata = body.get('metadata') or {}

    try:
        result = route_message(msg_type, text, metadata)
    except ValueError as exc:
        logger.warning('Outbox rejected message: %s', exc)
        return JsonResponse({'error': str(exc)}, status=400)
    except Exception as exc:
        logger.error('Outbox send failed (type=%s): %s', msg_type, exc)
        return JsonResponse({'error': 'Internal error routing message'}, status=500)

    return JsonResponse(result)


# ---------------------------------------------------------------------------
# Voice / TTS Endpoint
# ---------------------------------------------------------------------------


@require_local_or_token
@require_http_methods(['POST'])
def api_voice_tts(request: HttpRequest) -> FileResponse | JsonResponse:
    """Synthesize text to speech using edge-tts with emotional styling.

    Accepts JSON: {"text": "text to speak", "emotion": "cheerful"}

    The ``emotion`` parameter is optional. If omitted, the current amygdala
    emotional state is used to auto-select a style. Falls back to ``"chat"``
    if neither is available.

    Valid emotions: cheerful, sad, angry, excited, friendly, hopeful,
    shouting, terrified, unfriendly, whispering, empathetic, calm, chat,
    newscast.

    Returns: audio/mpeg file response.
    """
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({'error': 'Invalid JSON'}, status=400)

    text = body.get('text', '').strip()
    if not text:
        return JsonResponse({'error': 'Empty text'}, status=400)

    if len(text) > 5000:
        return JsonResponse({'error': 'Text too long (max 5000 chars)'}, status=400)

    requested_emotion = body.get('emotion')
    style = _resolve_tts_style(requested_emotion)
    voice_name, rate, pitch = _get_tts_voice()
    logger.info('TTS request: style=%s, voice=%s, text_len=%d', style, voice_name, len(text))

    try:
        import asyncio

        import edge_tts

        # Map emotion styles to prosody adjustments (rate, pitch offsets)
        # This works on the free edge-tts tier without Azure express-as.
        _PROSODY_MAP: dict[str, tuple[str, str]] = {
            'cheerful': ('+10%', '+5Hz'),
            'excited': ('+15%', '+10Hz'),
            'friendly': ('+5%', '+2Hz'),
            'hopeful': ('+5%', '+3Hz'),
            'calm': ('-5%', '-3Hz'),
            'sad': ('-10%', '-5Hz'),
            'empathetic': ('-5%', '-2Hz'),
            'angry': ('+5%', '+8Hz'),
            'terrified': ('+10%', '+12Hz'),
            'shouting': ('+5%', '+5Hz'),
            'whispering': ('-15%', '-8Hz'),
            'chat': ('+0%', '+0Hz'),
            'newscast': ('+0%', '+0Hz'),
            'unfriendly': ('-5%', '+3Hz'),
        }
        rate_adj, pitch_adj = _PROSODY_MAP.get(style, ('+0%', '+0Hz'))

        # Combine base rate/pitch with emotion adjustments
        effective_rate = _combine_offset(rate, rate_adj)
        effective_pitch = _combine_offset(pitch, pitch_adj)

        async def _synthesize() -> bytes:
            """Synthesize speech with prosody-based emotion."""
            communicate = edge_tts.Communicate(
                text, voice_name, rate=effective_rate, pitch=effective_pitch,
            )
            audio_bytes = io.BytesIO()
            async for chunk in communicate.stream():
                if chunk['type'] == 'audio':
                    audio_bytes.write(chunk['data'])
            return audio_bytes.getvalue()

        # edge-tts is async; run in a fresh event loop if needed
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                audio_data = pool.submit(lambda: asyncio.run(_synthesize())).result(timeout=30)
        else:
            audio_data = asyncio.run(_synthesize())

    except ImportError:
        logger.error('edge-tts is not installed')
        return JsonResponse({'error': 'TTS not available (edge-tts not installed)'}, status=503)
    except Exception as exc:
        logger.error('TTS synthesis failed (style=%s): %s', style, exc)
        return JsonResponse({'error': 'TTS synthesis failed'}, status=500)

    if not audio_data:
        return JsonResponse({'error': 'TTS produced no audio'}, status=500)

    # Serve audio from an in-memory buffer -- no temp file needed
    audio_buffer = io.BytesIO(audio_data)
    response = FileResponse(
        audio_buffer,
        content_type='audio/mpeg',
        as_attachment=False,
        filename='speech.mp3',
    )
    response['Content-Disposition'] = 'inline; filename="speech.mp3"'

    return response
