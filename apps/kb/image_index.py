"""Search and browse indexed identity images.

Provides keyword-based search over AI-generated image descriptions,
random image selection with optional filters, and folder listing.
"""
from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path

__all__ = ['search_images', 'get_random_image', 'list_subfolders', 'get_image_count']

logger = logging.getLogger(__name__)

_cached_index: dict | None = None
_cached_mtime: float = 0.0


def _get_index_path() -> Path:
    """Derive the image index path from Django settings."""
    from django.conf import settings
    # PYAGENTCRUX_AVATAR_DIR is agent_dir / identity / avatar
    # image_index.json is at agent_dir / identity / image_index.json
    return settings.PYAGENTCRUX_AVATAR_DIR.parent / 'image_index.json'


def _load_index() -> dict:
    """Load the image index, caching by file mtime."""
    global _cached_index, _cached_mtime

    index_path = _get_index_path()

    if not index_path.exists():
        logger.warning('Image index not found at %s', index_path)
        return {'version': 1, 'indexed_at': '', 'images': {}}

    current_mtime = index_path.stat().st_mtime
    if _cached_index is not None and current_mtime == _cached_mtime:
        return _cached_index

    try:
        _cached_index = json.loads(index_path.read_text(encoding='utf-8'))
        _cached_mtime = current_mtime
        return _cached_index
    except (json.JSONDecodeError, OSError) as e:
        logger.error('Failed to load image index: %s', e)
        return {'version': 1, 'indexed_at': '', 'images': {}}


def _tokenize(text: str) -> set[str]:
    """Split text into lowercase word tokens, handling underscores and paths."""
    normalized = text.lower().replace('_', ' ').replace('/', ' ').replace('\\', ' ')
    return set(re.findall(r'[a-z]+', normalized))


def _score_match(query_tokens: set[str], description: str) -> float:
    """Score an image description against query tokens."""
    desc_lower = description.lower()
    desc_tokens = _tokenize(description)

    matches = query_tokens & desc_tokens
    if not matches:
        return 0.0

    score = len(matches) / len(query_tokens)

    for token in query_tokens:
        if token in desc_lower:
            score += 0.1

    return score


def search_images(query: str, n: int = 5, subfolder: str | None = None) -> list[dict]:
    """Search images by keyword matching on descriptions."""
    index = _load_index()
    images = index.get('images', {})

    if not images:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    scored: list[tuple[float, str, dict]] = []
    for key, img in images.items():
        if subfolder is not None and img.get('subfolder', '') != subfolder:
            continue

        searchable = f'{img.get("description", "")} {img.get("filename", "")} {img.get("path", "")}'
        score = _score_match(query_tokens, searchable)
        if score > 0:
            scored.append((score, key, img))

    scored.sort(key=lambda x: x[0], reverse=True)

    results: list[dict] = []
    for score, _key, img in scored[:n]:
        results.append({
            'path': img['path'],
            'abs_path': img.get('abs_path', ''),
            'thumb_path': img.get('thumb_path', ''),
            'description': img.get('description', ''),
            'subfolder': img.get('subfolder', ''),
            'score': round(score, 3),
        })

    return results


def get_random_image(subfolder: str | None = None, mood: str | None = None) -> dict | None:
    """Get a random image, optionally filtered by subfolder or mood."""
    index = _load_index()
    images = index.get('images', {})

    if not images:
        return None

    candidates = list(images.values())

    if subfolder is not None:
        candidates = [img for img in candidates if img.get('subfolder', '') == subfolder]

    if mood is not None:
        mood_lower = mood.lower()
        candidates = [
            img for img in candidates
            if mood_lower in img.get('description', '').lower()
        ]

    if not candidates:
        return None

    img = random.choice(candidates)
    return {
        'path': img['path'],
        'abs_path': img.get('abs_path', ''),
        'thumb_path': img.get('thumb_path', ''),
        'description': img.get('description', ''),
        'subfolder': img.get('subfolder', ''),
    }


def list_subfolders() -> list[str]:
    """List available subfolders in the identity image index."""
    index = _load_index()
    images = index.get('images', {})
    subfolders = {img.get('subfolder', '') for img in images.values()}
    subfolders.discard('')
    return sorted(subfolders)


def get_image_count() -> int:
    """Return total number of indexed images."""
    index = _load_index()
    return len(index.get('images', {}))
