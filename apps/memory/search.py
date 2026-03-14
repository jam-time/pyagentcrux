"""Search interface -- combines ChromaDB similarity search with Django ORM metadata.

Provides a clean search API that queries ChromaDB for semantic similarity
and enriches results with Django model data (titles, categories, memory IDs).
"""

from __future__ import annotations

import logging

from apps.memory.chromadb_backend import get_backend
from apps.memory.models import Chunk, Collection

__all__ = ['search_memories']

logger = logging.getLogger(__name__)


def search_memories(
    query: str,
    n_results: int = 5,
    collection_name: str | None = None,
    category: str | None = None,
) -> list[dict]:
    """Semantic search across memories, combining ChromaDB + Django ORM.

    Queries ChromaDB for vector similarity, then enriches each result
    with the full Django Memory metadata (title, category, source_file, etc.).

    Args:
        query: Natural language search query.
        n_results: Maximum number of results to return.
        collection_name: Limit search to a specific collection.
            If None, searches the default 'agent_memories' collection.
        category: Filter results to a specific category (e.g., 'journal').

    Returns:
        List of result dicts with keys: text, title, category, source_file,
        distance, score, memory_id, chunk_id, section_title.
    """
    backend = get_backend()

    collection_names = (
        [collection_name]
        if collection_name
        else list(Collection.objects.values_list('name', flat=True))
    )

    if not collection_names:
        return []

    where_filter: dict | None = {'category': category} if category else None

    all_results: list[dict] = []
    for col_name in collection_names:
        raw_results = backend.search(
            collection_name=col_name,
            query=query,
            n_results=n_results,
            where_filter=where_filter,
        )
        all_results.extend({**result, 'collection_name': col_name} for result in raw_results)

    all_results.sort(key=lambda r: r['distance'])
    all_results = all_results[:n_results]

    chromadb_ids = [r['id'] for r in all_results]
    chunk_map = {
        chunk.chromadb_id: chunk
        for chunk in Chunk.objects.filter(chromadb_id__in=chromadb_ids).select_related('memory')
    }

    output: list[dict] = []
    for result in all_results:
        chunk = chunk_map.get(result['id'])
        entry = {
            'text': result['text'],
            'distance': result['distance'],
            'score': round(1.0 - result['distance'], 4),
            'section_title': result.get('metadata', {}).get('section_title', ''),
            'source_file': result.get('metadata', {}).get('source_file', ''),
            'category': result.get('metadata', {}).get('category', ''),
            'collection_name': result['collection_name'],
        }

        if chunk:
            entry['memory_id'] = chunk.memory_id
            entry['chunk_id'] = chunk.id
            entry['title'] = chunk.memory.title
            entry['category'] = chunk.memory.category
            entry['source_file'] = chunk.memory.source_file

        output.append(entry)

    return output
