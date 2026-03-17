"""ChromaDB client, indexing, and search functions."""

import contextlib
import logging
import os
from pathlib import Path

import chromadb
import chromadb.errors

from apps.kb.chunker import chunk_code, chunk_markdown
from apps.kb.constants import (
    CODE_EXTENSIONS,
    MARKDOWN_EXTENSIONS,
    MEMORIES_COLLECTION,
    MEMORY_DIRS,
    PROJECT_COLLECTION_PREFIX,
    SKIP_DIRS,
)
from apps.kb.embeddings import SentenceTransformerEF

__all__ = [
    'get_chroma_client',
    'get_embedding_function',
    'index_memories',
    'index_project_files',
    'search_collection',
    'list_indexed_projects',
]

logger = logging.getLogger(__name__)

_EMOTION_KEYS = ('valence', 'arousal', 'desire', 'warmth', 'curiosity', 'creativity')


def _read_current_emotion() -> dict[str, float]:
    """Read current amygdala emotional state for memory metadata."""
    import json as _json

    from django.conf import settings as _settings

    state_path = Path(_settings.PYAGENTCRUX_MEMORY_DIR).parent / 'brain-state' / 'amygdala_state.json'
    if not state_path.exists():
        return {}
    try:
        state = _json.loads(state_path.read_text(encoding='utf-8'))
        return {
            k: round(float(state.get(k, 0.0)), 4)
            for k in _EMOTION_KEYS
        }
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning('Failed to read amygdala state from %s: %s', state_path, e)
        return {}

_chroma_client: chromadb.ClientAPI | None = None
_embedding_fn: SentenceTransformerEF | None = None


def get_chroma_client() -> chromadb.ClientAPI:
    """Get or create the persistent ChromaDB client using KB_DATA_DIR from Django settings."""
    global _chroma_client
    if _chroma_client is None:
        from django.conf import settings
        kb_data_dir: Path = settings.KB_DATA_DIR
        kb_data_dir.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(kb_data_dir))
        logger.info('ChromaDB client initialized at %s', kb_data_dir)
    return _chroma_client


def get_embedding_function() -> SentenceTransformerEF:
    """Get or create the shared embedding function."""
    global _embedding_fn
    if _embedding_fn is None:
        _embedding_fn = SentenceTransformerEF()
    return _embedding_fn


def index_memories() -> dict[str, int]:
    """Index all markdown files under the configured memory directories.

    Reads PYAGENTCRUX_MEMORY_DIR from Django settings. Idempotent — replaces existing data.

    Returns:
        Dict mapping directory names to number of chunks indexed.
    """
    from django.conf import settings
    memories_root: Path = settings.PYAGENTCRUX_MEMORY_DIR

    client = get_chroma_client()
    ef = get_embedding_function()

    with contextlib.suppress(ValueError, chromadb.errors.NotFoundError):
        client.delete_collection(MEMORIES_COLLECTION)

    collection = client.get_or_create_collection(name=MEMORIES_COLLECTION, embedding_function=ef)

    stats: dict[str, int] = {}
    all_ids: list[str] = []
    all_docs: list[str] = []
    all_meta: list[dict[str, str | int | float]] = []

    for dir_name in MEMORY_DIRS:
        dir_path = memories_root / dir_name
        if not dir_path.is_dir():
            logger.warning('Memory directory not found: %s', dir_path)
            stats[dir_name] = 0
            continue

        file_count = 0
        for md_file in sorted(dir_path.glob('*.md')):
            if md_file.name == 'SUMMARY.md':
                continue
            try:
                content = md_file.read_text(encoding='utf-8')
            except (OSError, UnicodeDecodeError) as e:
                logger.warning('Failed to read %s: %s', md_file, e)
                continue
            if not content.strip():
                continue

            chunks = chunk_markdown(content)
            mtime = md_file.stat().st_mtime
            emotion = _read_current_emotion()
            for chunk in chunks:
                chunk_id = f'{dir_name}/{md_file.name}#{chunk.chunk_index}'
                all_ids.append(chunk_id)
                all_docs.append(chunk.text)
                meta: dict[str, str | int | float] = {
                    'source_file': str(md_file),
                    'collection_name': dir_name,
                    'section_title': chunk.section_title,
                    'chunk_index': chunk.chunk_index,
                    'mtime': mtime,
                }
                meta.update(emotion)
                all_meta.append(meta)
                file_count += 1

        stats[dir_name] = file_count

    if all_ids:
        _batch_upsert(collection, all_ids, all_docs, all_meta)

    total = sum(stats.values())
    logger.info('Indexed %d memory chunks: %s', total, stats)
    return stats


def index_project_files(project_path: str) -> dict[str, int]:
    """Index files from a project directory into a project-specific collection.

    Args:
        project_path: Absolute path to the project root.

    Returns:
        Dict with 'files_found' and 'chunks_indexed' counts.

    Raises:
        FileNotFoundError: If project_path does not exist.
    """
    root = Path(project_path)
    if not root.is_dir():
        raise FileNotFoundError(f'Project directory not found: {project_path}')

    project_name = _project_name_from_path(root)
    collection_name = f'{PROJECT_COLLECTION_PREFIX}{project_name}'

    client = get_chroma_client()
    ef = get_embedding_function()

    with contextlib.suppress(ValueError, chromadb.errors.NotFoundError):
        client.delete_collection(collection_name)

    collection = client.get_or_create_collection(name=collection_name, embedding_function=ef)
    files = _discover_project_files(root)
    logger.info('Discovered %d files in %s', len(files), root)

    all_ids: list[str] = []
    all_docs: list[str] = []
    all_meta: list[dict[str, str | int | float]] = []

    for file_path in files:
        try:
            content = file_path.read_text(encoding='utf-8')
        except (OSError, UnicodeDecodeError) as e:
            logger.warning('Failed to read %s: %s', file_path, e)
            continue
        if not content.strip():
            continue

        ext = file_path.suffix.lower()
        chunks = chunk_code(content) if ext in CODE_EXTENSIONS else chunk_markdown(content)
        rel_path = file_path.relative_to(root)
        mtime = file_path.stat().st_mtime

        for chunk in chunks:
            chunk_id = f'{rel_path}#{chunk.chunk_index}'
            all_ids.append(chunk_id)
            all_docs.append(chunk.text)
            all_meta.append({
                'source_file': str(file_path),
                'relative_path': str(rel_path),
                'section_title': chunk.section_title,
                'chunk_index': chunk.chunk_index,
                'mtime': mtime,
            })

    if all_ids:
        _batch_upsert(collection, all_ids, all_docs, all_meta)

    result = {'files_found': len(files), 'chunks_indexed': len(all_ids)}
    logger.info('Indexed project %s: %s', project_name, result)
    return result


def search_collection(
    collection_name: str,
    query: str,
    n_results: int = 5,
    where_filter: dict | None = None,
) -> list[dict[str, str | float]]:
    """Search a ChromaDB collection by semantic similarity.

    Args:
        collection_name: Name of the ChromaDB collection.
        query: Search query text.
        n_results: Number of results to return.
        where_filter: Optional metadata filter dict for ChromaDB.

    Returns:
        List of result dicts with 'text', 'source_file', 'section_title', 'score' keys.
    """
    client = get_chroma_client()
    ef = get_embedding_function()

    try:
        collection = client.get_collection(name=collection_name, embedding_function=ef)
    except (ValueError, chromadb.errors.NotFoundError):
        return []

    if collection.count() == 0:
        return []

    actual_n = min(n_results, collection.count())
    query_args: dict = {'query_texts': [query], 'n_results': actual_n}
    if where_filter:
        query_args['where'] = where_filter

    results = collection.query(**query_args)
    output: list[dict[str, str | float]] = []
    if results['documents'] and results['metadatas'] and results['distances']:
        for doc, meta, dist in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0],
            strict=True,
        ):
            output.append({
                'text': doc,
                'source_file': meta.get('source_file', 'unknown'),
                'section_title': meta.get('section_title', ''),
                'score': round(1.0 - dist, 4),
            })

    return output


def list_indexed_projects() -> list[dict[str, str | int]]:
    """List all indexed project collections."""
    client = get_chroma_client()
    projects: list[dict[str, str | int]] = []
    for name in client.list_collections():
        if name.startswith(PROJECT_COLLECTION_PREFIX):
            display_name = name[len(PROJECT_COLLECTION_PREFIX):]
            col = client.get_collection(name=name)
            projects.append({'name': display_name, 'chunk_count': col.count()})
    return projects


def _project_name_from_path(path: Path) -> str:
    name = path.name.lower()
    sanitized = ''.join(c if c.isalnum() or c in '-_' else '_' for c in name)
    sanitized = sanitized.strip('_-')
    if len(sanitized) < 3:
        sanitized = sanitized + '_kb'
    return sanitized[:63]


def _discover_project_files(root: Path) -> list[Path]:
    valid_extensions = MARKDOWN_EXTENSIONS | CODE_EXTENSIONS
    files: list[Path] = []

    for special in ['README.md', 'CLAUDE.md']:
        for candidate in [root / special, root / '.claude' / special]:
            if candidate.is_file():
                files.append(candidate)

    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.endswith('.egg-info')]
        for fname in filenames:
            fpath = current / fname
            if fpath.suffix.lower() in valid_extensions and fpath not in files:
                files.append(fpath)

    return sorted(files)


def _batch_upsert(
    collection: chromadb.Collection,
    ids: list[str],
    documents: list[str],
    metadatas: list[dict],
    batch_size: int = 500,
) -> None:
    for i in range(0, len(ids), batch_size):
        end = i + batch_size
        collection.upsert(
            ids=ids[i:end],
            documents=documents[i:end],
            metadatas=metadatas[i:end],
        )
