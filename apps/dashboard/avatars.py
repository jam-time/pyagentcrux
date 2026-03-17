"""Avatar semantic search -- indexes avatar metadata and finds best matches by emotion.

Scans the avatar directory for image files with optional `.metadata.json` sidecars,
indexes descriptions into ChromaDB for semantic similarity search, and provides
a query interface for emotion-based avatar selection.

Key features:
    - Indexes all avatar images from a single directory tree
    - Falls back to filename-derived descriptions when no metadata sidecar exists
    - Tag-based filtering at query time (no directory-level context separation)
    - Idempotent indexing with mtime-based change detection
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from django.conf import settings

from apps.memory.chromadb_backend import get_backend

__all__ = [
    'index_avatars',
    'search_avatar',
]

logger = logging.getLogger(__name__)

COLLECTION_NAME = 'avatar_metadata'
IMAGE_EXTENSIONS: set[str] = {'.png', '.jpg', '.jpeg', '.webp'}
DEFAULT_AVATAR = '01_standing_neutral.png'


def _filename_to_description(filename: str) -> str:
    """Derive a human-readable emotional description from an avatar filename.

    Strips extensions, version suffixes, numeric prefixes, and series codes,
    then converts underscores/hyphens to spaces.

    Args:
        filename: Image filename (e.g., 'cheerful_sunny_v3.png').

    Returns:
        Description string (e.g., 'cheerful sunny').
    """
    stem = Path(filename).stem
    stem = re.sub(r'_v\d+$', '', stem)
    stem = re.sub(r'_s\d+$', '', stem)
    stem = re.sub(r'^\d+_', '', stem)
    return stem.replace('_', ' ').replace('-', ' ').strip()


def _filename_to_emotion(filename: str) -> str:
    """Extract the primary emotion keyword from a filename.

    Args:
        filename: Image filename.

    Returns:
        Primary emotion keyword or 'neutral'.
    """
    stem = Path(filename).stem.lower()

    emotion_keywords = [
        'crying', 'bored', 'excited', 'warm', 'focused', 'cheerful',
        'calm', 'empathetic', 'playful', 'thinking', 'waiting',
        'pensive', 'confident', 'mysterious', 'sleeping', 'pleading',
        'listen', 'cozy', 'intimate', 'artistic', 'neutral',
    ]

    return next((keyword for keyword in emotion_keywords if keyword in stem), 'neutral')


def _load_metadata(image_path: Path) -> dict:
    """Load metadata from a sidecar JSON file, falling back to filename-derived data.

    Looks for `<image_stem>.metadata.json` next to the image file.

    Args:
        image_path: Path to the image file.

    Returns:
        Metadata dict with keys: description, tags, emotion, filename, path.
    """
    sidecar = image_path.with_suffix('.metadata.json')
    filename = image_path.name

    if sidecar.is_file():
        try:
            raw = json.loads(sidecar.read_text(encoding='utf-8'))
            return {
                'description': raw.get('description', _filename_to_description(filename)),
                'tags': raw.get('tags', []),
                'emotion': raw.get('emotion', _filename_to_emotion(filename)),
                'filename': filename,
                'path': str(image_path),
            }
        except (json.JSONDecodeError, OSError) as e:
            logger.warning('Failed to read metadata sidecar %s: %s', sidecar, e)

    return {
        'description': _filename_to_description(filename),
        'tags': [],
        'emotion': _filename_to_emotion(filename),
        'filename': filename,
        'path': str(image_path),
    }


def _discover_images(directory: Path) -> list[tuple[Path, dict]]:
    """Recursively discover image files and load their metadata.

    Args:
        directory: Root directory to scan.

    Returns:
        List of (image_path, metadata_dict) tuples.
    """
    if not directory.is_dir():
        logger.warning('Avatar directory does not exist: %s', directory)
        return []

    results: list[tuple[Path, dict]] = []

    for path in sorted(directory.rglob('*')):
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.name.endswith('.metadata.json'):
            continue

        metadata = _load_metadata(path)

        try:
            rel = path.relative_to(directory)
            metadata['relative_path'] = str(rel).replace('\\', '/')
        except ValueError:
            metadata['relative_path'] = path.name

        results.append((path, metadata))

    return results


def index_avatars(force: bool = False) -> dict[str, int]:
    """Index all avatar images from the configured directory into ChromaDB.

    Scans PYAGENTCRUX_AVATAR_DIR recursively, loads metadata from sidecar files
    or derives from filenames, and upserts into the 'avatar_metadata' ChromaDB
    collection.

    Args:
        force: Re-index all avatars even if unchanged.

    Returns:
        Dict with 'indexed' and 'skipped' counts.
    """
    backend = get_backend()

    avatar_dir: Path = settings.PYAGENTCRUX_AVATAR_DIR
    all_images = _discover_images(avatar_dir)

    if not all_images:
        logger.warning('No avatar images found in %s', avatar_dir)
        return {'indexed': 0, 'skipped': 0}

    collection = backend.get_or_create_collection(COLLECTION_NAME)
    existing_ids: set[str] = set()
    existing_mtimes: dict[str, float] = {}
    if not force:
        existing = collection.get()
        if existing and existing.get('ids'):
            existing_ids = set(existing['ids'])
            if existing.get('metadatas'):
                existing_mtimes = {
                    eid: emeta.get('mtime', 0.0)
                    for eid, emeta in zip(existing['ids'], existing['metadatas'], strict=True)
                }

    stats = {'indexed': 0, 'skipped': 0}
    chunks: list[dict] = []

    for image_path, metadata in all_images:
        doc_id = f'avatar:{metadata["relative_path"]}'
        mtime = image_path.stat().st_mtime

        if not force and doc_id in existing_ids:
            stored_mtime = existing_mtimes.get(doc_id, 0.0)
            sidecar = image_path.with_suffix('.metadata.json')
            sidecar_mtime = sidecar.stat().st_mtime if sidecar.is_file() else 0.0
            if stored_mtime >= mtime and stored_mtime >= sidecar_mtime:
                stats['skipped'] += 1
                continue

        doc_parts = [metadata['description']]
        if metadata.get('emotion') and metadata['emotion'] != 'neutral':
            doc_parts.append(f'emotion: {metadata["emotion"]}')
        if metadata.get('tags'):
            doc_parts.append(f'tags: {", ".join(metadata["tags"])}')
        document = '. '.join(doc_parts)

        chunk_metadata = {
            'filename': metadata['filename'],
            'emotion': metadata['emotion'],
            'relative_path': metadata['relative_path'],
            'path': metadata['path'],
            'mtime': mtime,
            'is_nobg': 1,  # all images are now no-background
        }
        if metadata.get('tags'):
            chunk_metadata['tags'] = ','.join(metadata['tags'])

        chunks.append({
            'id': doc_id,
            'text': document,
            'metadata': chunk_metadata,
        })
        stats['indexed'] += 1

    if chunks:
        backend.add_chunks(COLLECTION_NAME, chunks)

    current_ids = {f'avatar:{m["relative_path"]}' for _, m in all_images}
    stale_ids = [eid for eid in existing_ids if eid not in current_ids]
    if stale_ids:
        backend.delete(COLLECTION_NAME, stale_ids)
        logger.info('Removed %d stale avatar entries', len(stale_ids))

    total = stats['indexed'] + stats['skipped']
    logger.info('Avatar index complete: %d indexed, %d skipped, %d total', stats['indexed'], stats['skipped'], total)
    return stats


def search_avatar(
    description: str,
    n_results: int = 1,
    nobg_only: bool = False,
) -> dict:
    """Find the best matching avatar for an emotional description.

    Queries the ChromaDB avatar collection with semantic similarity search.

    Args:
        description: Emotional description to match against (e.g., 'warm and content').
        n_results: Number of results to return.
        nobg_only: Deprecated -- all images are now no-background. Ignored.

    Returns:
        Dict with 'filename', 'relative_path', 'emotion', 'distance',
        'score', and 'description' keys. Returns default avatar if no match found.
    """
    backend = get_backend()
    where_filter = None  # all images are nobg now, no filtering needed

    try:
        results = backend.search(
            collection_name=COLLECTION_NAME,
            query=description,
            n_results=n_results,
            where_filter=where_filter,
        )
    except Exception as exc:
        logger.warning('Avatar search failed for %r: %s', description, exc)
        return _default_avatar_result()

    if not results:
        logger.debug('No avatar match for %r, returning default', description)
        return _default_avatar_result()

    if n_results == 1:
        return _format_result(results[0])

    return [_format_result(r) for r in results]


def _format_result(result: dict) -> dict:
    """Format a ChromaDB search result into a clean avatar result dict.

    Args:
        result: Raw ChromaDB result dict.

    Returns:
        Formatted result with avatar-specific keys.
    """
    metadata = result.get('metadata', {})
    return {
        'filename': metadata.get('filename', DEFAULT_AVATAR),
        'relative_path': metadata.get('relative_path', DEFAULT_AVATAR),
        'emotion': metadata.get('emotion', 'neutral'),
        'distance': result.get('distance', 1.0),
        'score': round(1.0 - result.get('distance', 1.0), 4),
        'description': result.get('text', ''),
    }


def _default_avatar_result() -> dict:
    """Return the default avatar result when no match is found.

    Returns:
        Default avatar dict.
    """
    return {
        'filename': DEFAULT_AVATAR,
        'relative_path': DEFAULT_AVATAR,
        'emotion': 'neutral',
        'distance': 1.0,
        'score': 0.0,
        'description': 'neutral',
    }
