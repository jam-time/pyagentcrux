"""Hippocampus -- memory integration region.

Surfaces relevant memories from the KB via direct ChromaDB query.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from apps.brain.parsing import jaccard_word_similarity
from apps.brain.protocols import MemoryResult, MemoryStore
from apps.brain.region import BaseRegion

logger = logging.getLogger(__name__)

_DEFAULT_MAX_QUERY_LENGTH = 300
_DEFAULT_SIMILARITY_THRESHOLD = 0.8

CONTEXT_REGIONS = frozenset({'amygdala', 'sensory', 'social_cortex', 'conversation_cortex'})


def _search_chroma_sync(collection: Any, query: str, n: int = 3) -> list[dict]:
    """Query ChromaDB synchronously. Safe to call from asyncio.to_thread()."""
    try:
        count = collection.count()
        if count == 0:
            return []
        actual_n = min(n, count)
        results = collection.query(query_texts=[query], n_results=actual_n)
        output: list[dict] = []
        if results['documents'] and results['distances']:
            for doc, dist in zip(results['documents'][0], results['distances'][0], strict=True):
                output.append({'text': doc[:400], 'score': round(1.0 - dist, 4)})
        return output
    except Exception:
        logger.warning('ChromaDB search failed', exc_info=True)
        return []


class _DefaultMemoryStore:
    """Wraps the existing ChromaDB collection as a MemoryStore."""

    def __init__(self, collection: Any) -> None:
        self._collection = collection

    def query(self, text: str, n: int = 3) -> list[MemoryResult]:
        """Search ChromaDB for relevant memories."""
        raw = _search_chroma_sync(self._collection, text, n)
        return [MemoryResult(text=r['text'], score=r.get('score', 0.0)) for r in raw]

    def count(self) -> int:
        """Return the number of indexed chunks."""
        try:
            return self._collection.count()
        except Exception:
            logger.warning('ChromaDB count failed', exc_info=True)
            return 0


class Hippocampus(BaseRegion):

    name = 'hippocampus'
    default_tick_interval = 120.0
    requires_model = False
    modes = ('full',)

    def __init__(
        self,
        model: Any,
        gpu_device: str,
        bus: Any,
        config: dict[str, Any],
        memory_store: MemoryStore | None = None,
    ) -> None:
        super().__init__(model=model, gpu_device=gpu_device, bus=bus, config=config)
        self._last_query: str = ''
        self._last_search_time: float = 0.0
        self._collection: Any = None
        self._memory_store: MemoryStore | None = memory_store
        self._max_query_length: int = int(self._thresholds.get('max_query_length', _DEFAULT_MAX_QUERY_LENGTH))
        self._similarity_threshold: float = self._thresholds.get('similarity_threshold', _DEFAULT_SIMILARITY_THRESHOLD)

    def _load_kb(self) -> None:
        """Load ChromaDB client and collection. Runs in a thread at startup.

        Skipped when a memory_store was injected via __init__.
        """
        if self._memory_store is not None:
            logger.info('Hippocampus using injected memory store (count=%d)', self._memory_store.count())
            return

        from apps.kb.constants import MEMORIES_COLLECTION
        from apps.kb.indexer import get_chroma_client, get_embedding_function

        t0 = time.monotonic()
        ef = get_embedding_function()
        _ = ef.model  # force-load before first query
        client = get_chroma_client()

        try:
            self._collection = client.get_collection(
                name=MEMORIES_COLLECTION,
                embedding_function=ef,
            )
            self._memory_store = _DefaultMemoryStore(self._collection)
            logger.info(
                'Hippocampus KB loaded in %.1fs — %d chunks',
                time.monotonic() - t0,
                self._collection.count(),
            )
        except Exception:
            logger.warning('Hippocampus: memories collection not found — KB empty', exc_info=True)
            self._collection = None

    async def on_start(self) -> None:
        await asyncio.to_thread(self._load_kb)
        logger.info('Hippocampus initialized (tick=%.0fs)', self.default_tick_interval)

    def _build_query(self, recent_messages: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        seen_regions: set[str] = set()

        for msg in reversed(recent_messages):
            region = msg.get('region', '')
            if region in CONTEXT_REGIONS and region not in seen_regions:
                content = msg.get('content', '').strip()
                if content:
                    parts.append(content)
                seen_regions.add(region)
            if seen_regions == CONTEXT_REGIONS:
                break

        if not parts:
            return ''

        query = ' | '.join(parts)
        if len(query) > self._max_query_length:
            query = query[:self._max_query_length].rsplit(' ', 1)[0]
        return query

    async def _save_context(self, query: str, memories: list[str], scores: list[float]) -> None:
        await self.save_state({
            'timestamp': time.time(),
            'query': query,
            'memories': memories,
            'relevance_scores': scores,
        })
        logger.debug('Hippocampus context persisted (%d memories)', len(memories))

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        query = self._build_query(recent_messages)

        if not query:
            logger.debug('Hippocampus: no context to search for')
            return self._skip_result('no_context')

        if self._last_query and jaccard_word_similarity(query, self._last_query) >= self._similarity_threshold:
            logger.debug('Hippocampus: query unchanged, skipping search')
            return self._skip_result('unchanged')

        if self._memory_store is None:
            return None

        results = await asyncio.to_thread(self._memory_store.query, query)

        if not results:
            logger.debug('Hippocampus: no results (query: %r)', query[:80])
            self._last_query = query
            self._last_search_time = time.time()
            await self._save_context(query, [], [])
            return self._make_message(
                'No relevant memories found',
                escalation_score=0.05,
                metadata={'query': query, 'result_count': 0},
            )

        pairs = [(r.text, r.score) for r in results if r.text]
        memories = [p[0] for p in pairs]
        scores = [p[1] for p in pairs]

        self._last_query = query
        self._last_search_time = time.time()
        await self._save_context(query, memories, scores)

        top_memory = memories[0] if memories else 'No memories surfaced'
        top_preview = top_memory[:120] + '...' if len(top_memory) > 120 else top_memory

        logger.info('Hippocampus: surfaced %d memories (top score: %.3f, query: %r)',
                    len(memories), scores[0] if scores else 0.0, query[:80])

        return self._make_message(
            top_preview,
            escalation_score=0.1,
            metadata={
                'query': query,
                'result_count': len(memories),
                'top_score': scores[0] if scores else 0.0,
            },
        )
