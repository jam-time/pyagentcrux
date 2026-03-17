"""Gallery and avatar views for the dashboard.

Provides the identity gallery API (image listing, filtering, upload,
edit, delete), avatar selection based on emotional state, and image
file serving.
"""
from __future__ import annotations

import contextlib
import json
import logging
import mimetypes
import os
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from django.conf import settings
from django.http import FileResponse, Http404, HttpRequest, JsonResponse
from django.views.decorators.http import require_http_methods

from apps.brain.models import RegionState
from apps.dashboard.avatars import DEFAULT_AVATAR, search_avatar
from apps.dashboard.views import require_local_or_token

__all__ = [
    'api_avatar',
    'api_avatar_for_widget',
    'api_gallery',
    'api_gallery_image',
    'api_gallery_upload',
    'serve_avatar_image',
]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Gallery index loading and caching
# ---------------------------------------------------------------------------

# Subfolder display config: key -> (label, icon, sort_order)
_SUBFOLDER_GROUPS: dict[str, tuple[str, str, int]] = {
    'avatar':                  ('Avatar',        '\U0001f464', 0),
    'avatar/emotions':         ('Emotions',      '\U0001f49c', 1),
    'avatar/expressions':      ('Expressions',   '\u2728',     2),
    'avatar/outfits':          ('Outfits',       '\U0001f457', 3),
    'generated':               ('Generated',     '\U0001f3a8', 4),
}

_EMOTION_COLORS: dict[str, str] = {
    'neutral':    '#94a3b8',
    'cheerful':   '#facc15',
    'calm':       '#38bdf8',
    'focused':    '#f97316',
    'excited':    '#f43f5e',
    'crying':     '#60a5fa',
    'bored':      '#a1a1aa',
    'playful':    '#a78bfa',
    'thinking':   '#fb923c',
    'empathetic': '#f472b6',
    'surprised':  '#34d399',
    'warm':       '#fbbf24',
    'pleading':   '#c084fc',
    'sleeping':   '#818cf8',
    'waiting':    '#9ca3af',
    'mysterious': '#6366f1',
}

# In-memory cache for parsed image_index.json
_gallery_cache: dict[str, object] = {'mtime': 0.0, 'data': None}

_MAX_UPLOAD_SIZE = 20 * 1024 * 1024  # 20 MB
_ALLOWED_IMAGE_TYPES = {'image/jpeg', 'image/png', 'image/webp', 'image/gif'}


def _normalize_subfolder(sf: str) -> str:
    """Normalize a subfolder key for display grouping."""
    return sf


def _image_avatar_url(img: dict) -> str:
    """Map an image_index entry to a /avatar/ serve URL."""
    path = img.get('path', '')
    if path.startswith('avatar/'):
        return '/avatar/' + path.removeprefix('avatar/')
    return '/avatar/' + path


def _load_gallery_index() -> dict:
    """Load and cache image_index.json, reloading on file mtime change."""
    index_path = settings.PYAGENTCRUX_AVATAR_DIR.parent / 'image_index.json'

    try:
        mtime = os.path.getmtime(index_path)
    except OSError:
        return {'images': [], 'subfolder_tabs': [], 'emotions': [], 'total_count': 0}

    if _gallery_cache['data'] is not None and _gallery_cache['mtime'] == mtime:
        return _gallery_cache['data']

    try:
        with open(index_path, encoding='utf-8') as f:
            raw = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning('Failed to load image_index.json: %s', exc)
        return {'images': [], 'subfolder_tabs': [], 'emotions': [], 'total_count': 0}

    images_raw = raw.get('images', {})
    images = [
        {
            'key': key,
            'filename': img.get('filename', key.split('/')[-1]),
            'subfolder': img.get('subfolder', ''),
            'display_subfolder': _normalize_subfolder(img.get('subfolder', '')),
            'description': img.get('description', ''),
            'emotion': img.get('emotion', 'neutral'),
            'context': img.get('context', 'sfw'),
            'tags': img.get('tags', []),
            'avatar_url': _image_avatar_url(img),
        }
        for key, img in images_raw.items()
    ]

    sf_counts: dict[str, int] = Counter(img['display_subfolder'] for img in images)
    subfolder_tabs = [
        {
            'key': sf,
            'label': _SUBFOLDER_GROUPS.get(sf, (sf or 'Other', '\U0001f4c1', 99))[0],
            'icon': _SUBFOLDER_GROUPS.get(sf, (sf or 'Other', '\U0001f4c1', 99))[1],
            'count': sf_counts[sf],
        }
        for sf in sorted(sf_counts, key=lambda s: _SUBFOLDER_GROUPS.get(s, (s, '', 99))[2])
    ]

    emotion_counts = Counter(img['emotion'] for img in images)
    emotions = [
        {'name': em, 'count': c, 'color': _EMOTION_COLORS.get(em, '#00d4ff')}
        for em, c in emotion_counts.most_common()
    ]

    result = {
        'images': images,
        'subfolder_tabs': subfolder_tabs,
        'emotions': emotions,
        'total_count': len(images),
    }

    _gallery_cache['mtime'] = mtime
    _gallery_cache['data'] = result
    return result


def _save_gallery_index(index_path: Path, data: dict) -> None:
    """Atomically write image_index.json via tempfile + os.replace."""
    fd, tmp_path = tempfile.mkstemp(dir=str(index_path.parent), suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, str(index_path))
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def _load_raw_index(index_path: Path) -> dict:
    """Load the raw image_index.json from disk."""
    with open(index_path, encoding='utf-8') as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Gallery API endpoints
# ---------------------------------------------------------------------------


@require_local_or_token
@require_http_methods(['GET'])
def api_gallery(request: HttpRequest) -> JsonResponse:
    """JSON endpoint for the identity gallery -- images, subfolder tabs, emotion filters."""
    data = _load_gallery_index()

    subfolder_filter = request.GET.get('subfolder', '')
    emotion_filter = request.GET.get('emotion', '')
    query = request.GET.get('q', '').strip().lower()

    images = data['images']

    if subfolder_filter:
        images = [img for img in images if img['display_subfolder'] == subfolder_filter]
    if emotion_filter:
        images = [img for img in images if img['emotion'] == emotion_filter]
    if query:
        images = [
            img for img in images
            if query in img['description'].lower()
            or query in img['filename'].lower()
            or any(query in t.lower() for t in img['tags'])
        ]

    return JsonResponse({
        'images': images,
        'subfolder_tabs': data['subfolder_tabs'],
        'emotions': data['emotions'],
        'total_count': data['total_count'],
    })


@require_local_or_token
@require_http_methods(['PATCH', 'DELETE'])
def api_gallery_image(request: HttpRequest) -> JsonResponse:
    """Edit or delete an image entry in image_index.json.

    PATCH: Update metadata (description, tags, emotion) for an existing image.
    DELETE: Remove an image entry and delete the file from disk.
    """
    index_path = settings.PYAGENTCRUX_AVATAR_DIR.parent / 'image_index.json'

    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({'error': 'Invalid JSON'}, status=400)

    key = body.get('key', '')
    if not key or not isinstance(key, str):
        return JsonResponse({'error': 'Missing or invalid "key" field'}, status=400)

    try:
        raw = _load_raw_index(index_path)
    except (OSError, json.JSONDecodeError) as exc:
        logger.error('Failed to load image_index.json: %s', exc)
        return JsonResponse({'error': 'Could not load image index'}, status=500)

    images = raw.get('images', {})

    if key not in images:
        return JsonResponse({'error': f'Image not found: {key}'}, status=404)

    if request.method == 'PATCH':
        entry = images[key]
        if 'description' in body:
            entry['description'] = str(body['description'])
        if 'tags' in body and isinstance(body['tags'], list):
            entry['tags'] = [str(t) for t in body['tags']]
        if 'emotion' in body:
            entry['emotion'] = str(body['emotion'])
        images[key] = entry
        raw['images'] = images

        _save_gallery_index(index_path, raw)
        _gallery_cache['mtime'] = 0.0

        return JsonResponse(entry)

    # DELETE
    entry = images.pop(key)
    raw['images'] = images

    abs_path = entry.get('abs_path', '')
    if abs_path:
        file_path = Path(abs_path)
        allowed_roots = [
            settings.PYAGENTCRUX_AVATAR_DIR.resolve(),
            settings.PYAGENTCRUX_AVATAR_DIR.parent.resolve(),
        ]
        try:
            resolved = file_path.resolve()
            if any(resolved == root or root in resolved.parents for root in allowed_roots):
                file_path.unlink(missing_ok=True)
            else:
                logger.warning('Refusing to delete file outside allowed dirs: %s', resolved)
        except OSError as exc:
            logger.warning('Failed to delete image file %s: %s', abs_path, exc)

    _save_gallery_index(index_path, raw)
    _gallery_cache['mtime'] = 0.0

    return JsonResponse({'deleted': True, 'key': key})


@require_local_or_token
@require_http_methods(['POST'])
def api_gallery_upload(request: HttpRequest) -> JsonResponse:
    """Upload a new image and add it to image_index.json.

    Expects multipart form data with:
        image: The image file
        subfolder: Target subfolder (e.g. "avatar/emotions")
        description: Optional description
        emotion: Optional emotion tag
        tags: Optional comma-separated tags
    """
    index_path = settings.PYAGENTCRUX_AVATAR_DIR.parent / 'image_index.json'

    uploaded = request.FILES.get('image')
    if not uploaded:
        return JsonResponse({'error': 'No image file provided'}, status=400)

    content_type = uploaded.content_type or ''
    if content_type not in _ALLOWED_IMAGE_TYPES:
        return JsonResponse(
            {'error': f'Invalid image type: {content_type}. Allowed: jpeg, png, webp, gif'},
            status=400,
        )

    if uploaded.size > _MAX_UPLOAD_SIZE:
        return JsonResponse({'error': f'File too large. Maximum: {_MAX_UPLOAD_SIZE // (1024 * 1024)}MB'}, status=400)

    filename = Path(uploaded.name).name
    if not filename or filename.startswith('.') or '..' in filename:
        return JsonResponse({'error': 'Invalid filename'}, status=400)

    subfolder = request.POST.get('subfolder', '').strip().rstrip('/')
    if '..' in subfolder or subfolder.startswith('/'):
        return JsonResponse({'error': 'Invalid subfolder'}, status=400)

    description = request.POST.get('description', '').strip()
    emotion = request.POST.get('emotion', 'neutral').strip() or 'neutral'
    tags_raw = request.POST.get('tags', '').strip()
    tags = [t.strip() for t in tags_raw.split(',') if t.strip()] if tags_raw else []

    if subfolder.startswith('avatar'):
        rest = subfolder.removeprefix('avatar').strip('/')
        target_dir = settings.PYAGENTCRUX_AVATAR_DIR
        if rest:
            target_dir = target_dir / rest
    else:
        target_dir = settings.PYAGENTCRUX_AVATAR_DIR

    allowed_roots = [settings.PYAGENTCRUX_AVATAR_DIR.resolve()]
    resolved_target = (target_dir / filename).resolve()
    if not any(resolved_target == root or root in resolved_target.parents for root in allowed_roots):
        return JsonResponse({'error': 'Invalid target directory'}, status=400)

    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / filename
    with open(dest, 'wb') as f:
        for chunk in uploaded.chunks():
            f.write(chunk)

    key = f'{subfolder}/{filename}' if subfolder else filename
    entry = {
        'path': key,
        'abs_path': str(dest.resolve()),
        'thumb_path': '',
        'description': description,
        'subfolder': subfolder or 'avatar',
        'filename': filename,
        'tags': tags,
        'emotion': emotion,
        'indexed_at': datetime.now(UTC).isoformat(),
    }

    try:
        raw = _load_raw_index(index_path)
    except (OSError, json.JSONDecodeError):
        raw = {'version': 2, 'images': {}}

    raw.setdefault('images', {})[key] = entry
    _save_gallery_index(index_path, raw)
    _gallery_cache['mtime'] = 0.0

    return JsonResponse(entry)


# ---------------------------------------------------------------------------
# Avatar endpoints
# ---------------------------------------------------------------------------


@require_local_or_token
def api_avatar(request: HttpRequest) -> JsonResponse:
    """JSON endpoint returning the current avatar filename based on emotional state.

    Uses semantic search against the ChromaDB avatar_metadata collection to find
    the best matching avatar for the current amygdala emotional description.
    Falls back to the default avatar if the collection is empty or no match found.
    """
    avatar = DEFAULT_AVATAR
    description = 'neutral'
    dimensions = {}

    amygdala = RegionState.objects.filter(region='amygdala').first()
    if amygdala and amygdala.state:
        state = amygdala.state
        description = state.get('description', 'neutral')
        dimensions = {
            dim: state[dim]
            for dim in ('valence', 'arousal', 'curiosity', 'warmth', 'desire', 'creativity')
            if dim in state
        }

    if description and description != 'neutral':
        result = search_avatar(description=description)
        avatar = result['filename']
        avatar_path = result.get('relative_path', avatar)
    else:
        avatar = DEFAULT_AVATAR
        avatar_path = avatar

    return JsonResponse({
        'avatar': avatar,
        'avatar_url': f'/avatar/{avatar_path}',
        'description': description,
        'dimensions': dimensions,
    })


@require_local_or_token
def api_avatar_for_widget(request: HttpRequest) -> JsonResponse:
    """Return the best avatar URL for a widget context (tag-based lookup).

    Query params:
        tags: Comma-separated tag keywords (e.g. 'listening,phone').
    """
    tags_param = request.GET.get('tags', 'neutral')
    query = tags_param.replace(',', ' ')
    result = search_avatar(description=query)
    avatar_path = result.get('relative_path', DEFAULT_AVATAR)
    return JsonResponse({'avatar_url': f'/avatar/{avatar_path}'})


def serve_avatar_image(request: HttpRequest, filename: str) -> FileResponse:
    """Serve an avatar image from the identity directory.

    Tries PYAGENTCRUX_AVATAR_DIR first (for avatar/* paths where the avatar/
    prefix is stripped by _image_avatar_url), then falls back to identity_dir
    for paths like private/, selfies/, generated/ that live outside
    the avatar/ subdirectory.
    Prevents directory traversal attacks by validating resolved paths.
    """
    avatar_dir: Path = settings.PYAGENTCRUX_AVATAR_DIR
    identity_dir = avatar_dir.parent

    # Try avatar_dir first, then identity_dir
    filepath = avatar_dir / filename
    if not filepath.is_file():
        filepath = identity_dir / filename

    try:
        filepath.resolve().relative_to(identity_dir.resolve())
    except ValueError as exc:
        raise Http404 from exc

    if filepath.is_file():
        content_type = mimetypes.guess_type(str(filepath))[0] or 'image/png'
        fh = open(filepath, 'rb')  # noqa: SIM115
        response = FileResponse(fh, content_type=content_type)
        response['Cache-Control'] = 'public, max-age=300'
        return response

    raise Http404
