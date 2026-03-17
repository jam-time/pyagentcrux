"""Indexing pipeline -- scans directories, chunks files, stores in Django ORM + ChromaDB.

Bridges the file system, Django models, and ChromaDB vector storage. Handles:
    - Directory scanning with configurable file patterns
    - Idempotent indexing via file modification time tracking
    - Chunk creation in both Django ORM and ChromaDB
    - Collection chunk_count bookkeeping
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from apps.kb.chunker import chunk_code, chunk_markdown, chunk_text
from apps.kb.constants import CODE_EXTENSIONS, MARKDOWN_EXTENSIONS, SKIP_DIRS
from apps.memory.chromadb_backend import get_backend
from apps.memory.models import Chunk as ChunkModel
from apps.memory.models import Collection, Memory

__all__ = ['index_directory', 'index_file', 'reindex_collection']

logger = logging.getLogger(__name__)

DEFAULT_FILE_PATTERNS: list[str] = ['*.md', '*.mdx', '*.py', '*.ts', '*.js', '*.tsx', '*.jsx']


def index_directory(
    directory: Path,
    collection_name: str,
    file_patterns: list[str] | None = None,
    force: bool = False,
) -> dict[str, int]:
    """Index all matching files in a directory into Django ORM + ChromaDB.

    Scans the directory tree, chunks each file, creates Memory and Chunk
    records in Django, and upserts embeddings into ChromaDB. Unchanged files
    (by mtime) are skipped unless force=True.

    Args:
        directory: Root directory to scan.
        collection_name: Name for the ChromaDB collection and Django Collection record.
        file_patterns: Glob patterns to match (default: common code + markdown).
        force: Re-index even if file mtime hasn't changed.

    Returns:
        Dict with 'indexed', 'skipped', and 'chunks' counts.

    Raises:
        FileNotFoundError: If directory does not exist.
    """
    if not directory.is_dir():
        raise FileNotFoundError(f'Directory not found: {directory}')

    if file_patterns is None:
        file_patterns = DEFAULT_FILE_PATTERNS

    db_collection, _ = Collection.objects.get_or_create(
        name=collection_name,
        defaults={'embedding_model': get_backend().embedding_function.model_name},
    )

    files = _discover_files(directory, file_patterns)
    logger.info('Discovered %d files in %s', len(files), directory)

    existing_memories = {
        m.source_file: m
        for m in Memory.objects.filter(collection=db_collection).only('id', 'source_file', 'file_mtime')
    }

    stats = {'indexed': 0, 'skipped': 0, 'chunks': 0}

    for file_path in files:
        source_key = str(file_path)
        mtime = file_path.stat().st_mtime

        if not force and source_key in existing_memories:
            existing = existing_memories[source_key]
            if existing.file_mtime >= mtime:
                stats['skipped'] += 1
                continue

        chunk_count = index_file(file_path, collection_name, db_collection=db_collection)
        stats['indexed'] += 1
        stats['chunks'] += chunk_count

    db_collection.chunk_count = db_collection.chunks.count()
    db_collection.save(update_fields=['chunk_count'])

    logger.info('Index complete for %r: %s', collection_name, stats)
    return stats


def index_file(
    file_path: Path,
    collection_name: str,
    db_collection: Collection | None = None,
) -> int:
    """Index a single file into Django ORM + ChromaDB.

    Creates or replaces the Memory record and all associated Chunks.

    Args:
        file_path: Path to the file to index.
        collection_name: ChromaDB collection name.
        db_collection: Optional pre-fetched Django Collection instance.

    Returns:
        Number of chunks created.
    """
    try:
        content = file_path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as e:
        logger.warning('Failed to read %s: %s', file_path, e)
        return 0

    if not content.strip():
        return 0

    backend = get_backend()

    if db_collection is None:
        db_collection, _ = Collection.objects.get_or_create(
            name=collection_name,
            defaults={'embedding_model': backend.embedding_function.model_name},
        )

    ext = file_path.suffix.lower()
    if ext in MARKDOWN_EXTENSIONS:
        chunks = chunk_markdown(content)
    elif ext in CODE_EXTENSIONS:
        chunks = chunk_code(content)
    else:
        chunks = chunk_text(content)

    if not chunks:
        return 0

    mtime = file_path.stat().st_mtime
    source_key = str(file_path)
    title = _extract_title(content, file_path)
    category = file_path.parent.name

    # Delete existing Memory + Chunks for this file (idempotent re-index)
    old_memories = Memory.objects.filter(collection=db_collection, source_file=source_key)
    old_chunk_ids = list(
        ChunkModel.objects.filter(memory__in=old_memories)
        .exclude(chromadb_id='')
        .values_list('chromadb_id', flat=True)
    )
    if old_chunk_ids:
        backend.delete(collection_name, list(old_chunk_ids))
    old_memories.delete()

    memory = Memory.objects.create(
        collection=db_collection,
        category=category,
        title=title,
        content=content,
        source_file=source_key,
        file_mtime=mtime,
    )

    chromadb_chunks: list[dict] = [
        {
            'id': f'{collection_name}/{file_path.name}#{chunk.chunk_index}',
            'text': chunk.text,
            'metadata': {
                'source_file': source_key,
                'section_title': chunk.section_title,
                'chunk_index': chunk.chunk_index,
                'category': category,
                'mtime': mtime,
            },
        }
        for chunk in chunks
    ]

    chromadb_ids = backend.add_chunks(collection_name, chromadb_chunks)

    ChunkModel.objects.bulk_create([
        ChunkModel(
            memory=memory,
            collection=db_collection,
            text=chunk.text,
            section_title=chunk.section_title,
            chunk_index=chunk.chunk_index,
            chromadb_id=chromadb_id,
        )
        for chunk, chromadb_id in zip(chunks, chromadb_ids, strict=True)
    ])

    logger.info('Indexed %s: %d chunks', file_path.name, len(chunks))
    return len(chunks)


def reindex_collection(collection_name: str) -> dict[str, int]:
    """Drop and re-index all files tracked in a Django Collection.

    Useful when the chunking strategy or embedding model has changed.

    Args:
        collection_name: Name of the collection to rebuild.

    Returns:
        Dict with 'indexed' and 'chunks' counts.

    Raises:
        ValueError: If collection doesn't exist in Django.
    """
    try:
        db_collection = Collection.objects.get(name=collection_name)
    except Collection.DoesNotExist:
        raise ValueError(f'Collection {collection_name!r} not found in Django') from None

    source_files = list(
        Memory.objects.filter(collection=db_collection)
        .values_list('source_file', flat=True)
        .distinct()
    )

    backend = get_backend()
    backend.delete_collection(collection_name)
    ChunkModel.objects.filter(collection=db_collection).delete()
    Memory.objects.filter(collection=db_collection).delete()

    stats = {'indexed': 0, 'chunks': 0}

    for source_file in source_files:
        path = Path(source_file)
        if not path.is_file():
            logger.warning('Source file no longer exists: %s', source_file)
            continue

        chunk_count = index_file(path, collection_name, db_collection=db_collection)
        stats['indexed'] += 1
        stats['chunks'] += chunk_count

    db_collection.chunk_count = db_collection.chunks.count()
    db_collection.save(update_fields=['chunk_count'])

    return stats


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _discover_files(root: Path, patterns: list[str]) -> list[Path]:
    """Walk a directory and collect files matching the given glob patterns.

    Args:
        root: Root directory to scan.
        patterns: List of glob patterns (e.g., ['*.md', '*.py']).

    Returns:
        Sorted list of matching file paths.
    """
    valid_extensions = {pat[1:] for pat in patterns if pat.startswith('*.')}

    files: list[Path] = []

    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)

        dirnames[:] = [
            d for d in dirnames
            if d not in SKIP_DIRS and not d.endswith('.egg-info')
        ]

        files.extend(
            current / fname
            for fname in filenames
            if Path(fname).suffix.lower() in valid_extensions
        )

    return sorted(files)


def _extract_title(content: str, file_path: Path) -> str:
    """Extract a title from markdown heading or fall back to filename.

    Args:
        content: File content text.
        file_path: Path to the file.

    Returns:
        Extracted title string.
    """
    title_match = re.search(r'^#\s+(.+?)$', content, re.MULTILINE)
    return title_match.group(1).strip() if title_match else file_path.stem
