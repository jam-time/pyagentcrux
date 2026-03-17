"""ChromaDB wrapper for vector storage and similarity search.

Provides a clean interface over ChromaDB's persistent client with lazy-loaded
sentence-transformer embeddings. Designed to be used as a singleton within the
Django process -- call get_backend() for the shared instance.

Key features:
    - Lazy-loading embedding model (only loaded on first embed/search)
    - Batch upserts to handle ChromaDB size limits
    - Cosine similarity search with metadata filtering

The embedding function and ChromaDB client singleton are provided by apps.kb --
this module wraps them with Django ORM-aware operations.
"""

from __future__ import annotations

import logging
from pathlib import Path

import chromadb
import chromadb.errors

from apps.kb.embeddings import SentenceTransformerEF
from apps.kb.indexer import get_chroma_client

__all__ = [
    'ChromaDBBackend',
    'SentenceTransformerEF',
    'get_backend',
]

logger = logging.getLogger(__name__)

BATCH_SIZE = 500


class ChromaDBBackend:
    """Wrapper around ChromaDB for vector storage and similarity search.

    Uses the shared ChromaDB client from apps.kb.indexer and the shared
    embedding function from apps.kb.embeddings. Accepts optional overrides
    for testing.

    Args:
        persist_dir: Directory for ChromaDB's persistent storage.
            If provided, creates a standalone client instead of using the shared one.
        embedding_model: Deprecated -- embedding model is configured in apps.kb.constants.
    """

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        embedding_model: str | None = None,
    ) -> None:
        self._standalone_client: chromadb.ClientAPI | None = None
        self._persist_dir: Path | None = None

        if persist_dir is not None:
            self._persist_dir = Path(persist_dir)
            self._persist_dir.mkdir(parents=True, exist_ok=True)

        self._ef = SentenceTransformerEF()

    @property
    def client(self) -> chromadb.ClientAPI:
        """Return the shared ChromaDB client, or a standalone one if persist_dir was given."""
        if self._persist_dir is not None:
            if self._standalone_client is None:
                self._standalone_client = chromadb.PersistentClient(path=str(self._persist_dir))
                logger.info('ChromaDB standalone client initialized at %s', self._persist_dir)
            return self._standalone_client
        return get_chroma_client()

    @property
    def embedding_function(self) -> SentenceTransformerEF:
        """Return the shared embedding function."""
        return self._ef

    def get_or_create_collection(self, name: str) -> chromadb.Collection:
        """Get or create a ChromaDB collection with the configured embedding function.

        Args:
            name: Collection name (3-63 chars, alphanumeric/underscores/hyphens).

        Returns:
            ChromaDB Collection instance.
        """
        return self.client.get_or_create_collection(
            name=name,
            embedding_function=self._ef,
        )

    def add_chunks(self, collection_name: str, chunks: list[dict]) -> list[str]:
        """Add text chunks with auto-generated embeddings.

        Each chunk dict should have: 'id', 'text', and optionally 'metadata'.

        Args:
            collection_name: Target collection name.
            chunks: List of dicts with 'id', 'text', and optional 'metadata' keys.

        Returns:
            List of chromadb IDs that were added.
        """
        if not chunks:
            return []

        collection = self.get_or_create_collection(collection_name)

        ids = [c['id'] for c in chunks]
        documents = [c['text'] for c in chunks]
        metadatas = [c.get('metadata', {}) for c in chunks]

        self._batch_upsert(collection, ids, documents, metadatas)
        logger.info('Added %d chunks to collection %r', len(ids), collection_name)
        return ids

    def search(
        self,
        collection_name: str,
        query: str,
        n_results: int = 5,
        where_filter: dict | None = None,
    ) -> list[dict]:
        """Semantic search within a collection.

        Args:
            collection_name: Collection to search.
            query: Natural language query text.
            n_results: Maximum number of results to return.
            where_filter: Optional ChromaDB metadata filter dict.

        Returns:
            List of dicts with 'id', 'text', 'metadata', and 'distance' keys.
            Empty list if collection doesn't exist or has no documents.
        """
        try:
            collection = self.client.get_collection(
                name=collection_name,
                embedding_function=self._ef,
            )
        except (ValueError, chromadb.errors.NotFoundError):
            return []

        count = collection.count()
        if count == 0:
            return []

        query_args: dict = {
            'query_texts': [query],
            'n_results': min(n_results, count),
        }
        if where_filter:
            query_args['where'] = where_filter

        results = collection.query(**query_args)

        if not (results['documents'] and results['metadatas'] and results['distances'] and results['ids']):
            return []

        return [
            {
                'id': doc_id,
                'text': doc,
                'metadata': meta,
                'distance': dist,
            }
            for doc_id, doc, meta, dist in zip(
                results['ids'][0],
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0],
                strict=True,
            )
        ]

    def delete(self, collection_name: str, ids: list[str]) -> None:
        """Delete documents from a collection by ID.

        Args:
            collection_name: Collection to delete from.
            ids: List of document IDs to remove.
        """
        if not ids:
            return

        try:
            collection = self.client.get_collection(
                name=collection_name,
                embedding_function=self._ef,
            )
        except (ValueError, chromadb.errors.NotFoundError):
            logger.warning('Cannot delete from non-existent collection %r', collection_name)
            return

        collection.delete(ids=ids)
        logger.info('Deleted %d documents from collection %r', len(ids), collection_name)

    def delete_collection(self, name: str) -> None:
        """Delete an entire collection.

        Args:
            name: Collection name to delete.
        """
        try:
            self.client.delete_collection(name)
            logger.info('Deleted collection %r', name)
        except (ValueError, chromadb.errors.NotFoundError):
            logger.debug('Collection %r does not exist, nothing to delete', name)

    def collection_count(self, name: str) -> int:
        """Return the number of documents in a collection.

        Args:
            name: Collection name.

        Returns:
            Document count, or 0 if collection doesn't exist.
        """
        try:
            collection = self.client.get_collection(name=name, embedding_function=self._ef)
            return collection.count()
        except (ValueError, chromadb.errors.NotFoundError):
            return 0

    def _batch_upsert(
        self,
        collection: chromadb.Collection,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        """Upsert documents in batches to stay within ChromaDB limits.

        Args:
            collection: Target ChromaDB collection.
            ids: Document IDs.
            documents: Document texts.
            metadatas: Document metadata dicts.
        """
        for i in range(0, len(ids), BATCH_SIZE):
            end = i + BATCH_SIZE
            collection.upsert(
                ids=ids[i:end],
                documents=documents[i:end],
                metadatas=metadatas[i:end],
            )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_backend: ChromaDBBackend | None = None


def get_backend() -> ChromaDBBackend:
    """Get or create the shared ChromaDBBackend singleton.

    Lazy-initializes on first call to avoid connecting to ChromaDB at import time.

    Returns:
        Shared ChromaDBBackend instance.
    """
    global _backend  # noqa: PLW0603
    if _backend is None:
        _backend = ChromaDBBackend()
    return _backend
