"""Tests for the Hippocampus brain region."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.brain.parsing import jaccard_word_similarity
from apps.brain.protocols import MemoryResult, MemoryStore
from regions.hippocampus import (
    CONTEXT_REGIONS,
    _DEFAULT_MAX_QUERY_LENGTH,
    _DEFAULT_SIMILARITY_THRESHOLD,
    Hippocampus,
    _DefaultMemoryStore,
    _search_chroma_sync,
)


class FakeMemoryStore:
    """Minimal MemoryStore implementation for testing."""

    def __init__(self, results: list[MemoryResult] | None = None, total: int = 0) -> None:
        self._results = results or []
        self._total = total

    def query(self, text: str, n: int = 3) -> list[MemoryResult]:
        return self._results[:n]

    def count(self) -> int:
        return self._total


def _make_hippocampus(
    agent_config: dict[str, Any],
    mock_bus: Any,
    mock_inference: AsyncMock,
    thresholds: dict[str, Any] | None = None,
    memory_store: MemoryStore | None = None,
) -> Hippocampus:
    """Build a Hippocampus with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['hippocampus'] = thresholds or {}
    return Hippocampus(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config, memory_store=memory_store)


def _bus_msg(region: str, content: str) -> dict[str, Any]:
    return {
        'region': region,
        'content': content,
        'timestamp': time.time(),
        'escalation_score': 0.1,
        'metadata': {},
    }


class TestSearchChromaSync:
    """Tests for the _search_chroma_sync standalone function."""

    def test_empty_collection_returns_empty(self):
        collection = MagicMock()
        collection.count.return_value = 0

        result = _search_chroma_sync(collection, 'test query')

        assert result == []
        collection.query.assert_not_called()

    def test_successful_query_returns_results(self):
        collection = MagicMock()
        collection.count.return_value = 5
        collection.query.return_value = {
            'documents': [['memory one', 'memory two']],
            'distances': [[0.2, 0.5]],
        }

        result = _search_chroma_sync(collection, 'test query', n=2)

        assert len(result) == 2
        assert result[0] == {'text': 'memory one', 'score': 0.8}
        assert result[1] == {'text': 'memory two', 'score': 0.5}
        collection.query.assert_called_once_with(query_texts=['test query'], n_results=2)

    def test_n_clamped_to_collection_count(self):
        collection = MagicMock()
        collection.count.return_value = 2
        collection.query.return_value = {
            'documents': [['only one']],
            'distances': [[0.1]],
        }

        _search_chroma_sync(collection, 'test', n=10)

        collection.query.assert_called_once_with(query_texts=['test'], n_results=2)

    def test_truncates_long_documents(self):
        collection = MagicMock()
        collection.count.return_value = 1
        long_text = 'x' * 500
        collection.query.return_value = {
            'documents': [[long_text]],
            'distances': [[0.0]],
        }

        result = _search_chroma_sync(collection, 'test', n=1)

        assert len(result[0]['text']) == 400

    def test_exception_returns_empty_and_logs(self, caplog):
        collection = MagicMock()
        collection.count.side_effect = RuntimeError('connection lost')

        with caplog.at_level(logging.WARNING, logger='regions.hippocampus'):
            result = _search_chroma_sync(collection, 'test')

        assert result == []
        assert 'ChromaDB search failed' in caplog.text

    def test_empty_documents_returns_empty(self):
        collection = MagicMock()
        collection.count.return_value = 1
        collection.query.return_value = {
            'documents': [],
            'distances': [],
        }

        result = _search_chroma_sync(collection, 'test', n=1)

        assert result == []


class TestDefaultMemoryStore:
    """Tests for the _DefaultMemoryStore wrapper class."""

    def test_query_delegates_to_search_chroma_sync(self):
        collection = MagicMock()
        collection.count.return_value = 2
        collection.query.return_value = {
            'documents': [['result one', 'result two']],
            'distances': [[0.1, 0.3]],
        }
        store = _DefaultMemoryStore(collection)

        results = store.query('hello', n=2)

        assert len(results) == 2
        assert isinstance(results[0], MemoryResult)
        assert results[0].text == 'result one'
        assert results[0].score == 0.9
        assert results[1].text == 'result two'
        assert results[1].score == 0.7

    def test_count_returns_collection_count(self):
        collection = MagicMock()
        collection.count.return_value = 42
        store = _DefaultMemoryStore(collection)

        assert store.count() == 42

    def test_count_returns_zero_on_exception(self, caplog):
        collection = MagicMock()
        collection.count.side_effect = RuntimeError('disconnected')
        store = _DefaultMemoryStore(collection)

        with caplog.at_level(logging.WARNING, logger='regions.hippocampus'):
            result = store.count()

        assert result == 0
        assert 'ChromaDB count failed' in caplog.text


@pytest.mark.django_db
class TestHippocampus:

    def test_memory_query_formatting(self, agent_config, mock_bus, mock_inference):
        """_build_query should combine context from relevant regions."""
        region = _make_hippocampus(agent_config, mock_bus, mock_inference)

        messages = [
            _bus_msg('amygdala', 'feeling curious'),
            _bus_msg('sensory', 'console active'),
            _bus_msg('conversation_cortex', 'discussing math'),
        ]

        query = region._build_query(messages)
        assert query  # Not empty
        assert 'math' in query or 'curious' in query or 'console' in query

    def test_similarity_threshold(self, agent_config, mock_bus, mock_inference):
        """Identical queries should be detected as similar."""
        assert jaccard_word_similarity('hello world test', 'hello world test') == 1.0
        assert jaccard_word_similarity('hello world', 'goodbye moon') == 0.0

        # Partial overlap
        sim = jaccard_word_similarity('the quick brown fox', 'the quick red fox')
        assert 0.5 < sim < 1.0

    def test_max_query_length(self, agent_config, mock_bus, mock_inference):
        """Query should be truncated to max_query_length."""
        region = _make_hippocampus(agent_config, mock_bus, mock_inference, thresholds={
            'max_query_length': 50,
        })

        messages = [
            _bus_msg('amygdala', 'a' * 100),
            _bus_msg('sensory', 'b' * 100),
        ]

        query = region._build_query(messages)
        assert len(query) <= 50

    def test_threshold_config_loading(self, agent_config, mock_bus, mock_inference):
        """Thresholds from config should override defaults."""
        thresholds = {
            'max_query_length': 500,
            'similarity_threshold': 0.9,
        }
        region = _make_hippocampus(agent_config, mock_bus, mock_inference, thresholds=thresholds)

        assert region._max_query_length == 500
        assert region._similarity_threshold == 0.9

    def test_default_thresholds(self, agent_config, mock_bus, mock_inference):
        """Default thresholds should be used when none are configured."""
        region = _make_hippocampus(agent_config, mock_bus, mock_inference)

        assert region._max_query_length == _DEFAULT_MAX_QUERY_LENGTH
        assert region._similarity_threshold == _DEFAULT_SIMILARITY_THRESHOLD


@pytest.mark.django_db
class TestHippocampusLoadKb:
    """Tests for _load_kb initialization logic."""

    def test_injected_memory_store_skips_chromadb(self, agent_config, mock_bus, mock_inference, caplog):
        """When memory_store is injected, ChromaDB loading is skipped."""
        store = FakeMemoryStore(total=10)
        region = _make_hippocampus(agent_config, mock_bus, mock_inference, memory_store=store)

        with caplog.at_level(logging.INFO, logger='regions.hippocampus'):
            region._load_kb()

        assert region._memory_store is store
        assert 'injected memory store' in caplog.text
        assert 'count=10' in caplog.text

    def test_load_kb_creates_default_memory_store(self, agent_config, mock_bus, mock_inference):
        """When no memory_store is injected, _load_kb creates _DefaultMemoryStore from ChromaDB."""
        region = _make_hippocampus(agent_config, mock_bus, mock_inference)

        mock_collection = MagicMock()
        mock_collection.count.return_value = 5
        mock_client = MagicMock()
        mock_client.get_collection.return_value = mock_collection
        mock_ef = MagicMock()

        with patch('apps.kb.indexer.get_chroma_client', return_value=mock_client), \
             patch('apps.kb.indexer.get_embedding_function', return_value=mock_ef), \
             patch('apps.kb.constants.MEMORIES_COLLECTION', 'test_memories'):
            region._load_kb()

        assert isinstance(region._memory_store, _DefaultMemoryStore)
        assert region._collection is mock_collection

    def test_load_kb_handles_missing_collection(self, agent_config, mock_bus, mock_inference, caplog):
        """When the ChromaDB collection doesn't exist, _load_kb logs a warning."""
        region = _make_hippocampus(agent_config, mock_bus, mock_inference)

        mock_client = MagicMock()
        mock_client.get_collection.side_effect = ValueError('Collection not found')
        mock_ef = MagicMock()

        with caplog.at_level(logging.WARNING, logger='regions.hippocampus'), \
             patch('apps.kb.indexer.get_chroma_client', return_value=mock_client), \
             patch('apps.kb.indexer.get_embedding_function', return_value=mock_ef), \
             patch('apps.kb.constants.MEMORIES_COLLECTION', 'missing'):
            region._load_kb()

        assert region._collection is None
        assert region._memory_store is None
        assert 'memories collection not found' in caplog.text


@pytest.mark.django_db
class TestHippocampusBuildQuery:
    """Tests for _build_query logic."""

    def test_empty_messages_returns_empty(self, agent_config, mock_bus, mock_inference):
        region = _make_hippocampus(agent_config, mock_bus, mock_inference)

        assert region._build_query([]) == ''

    def test_ignores_non_context_regions(self, agent_config, mock_bus, mock_inference):
        """Messages from regions not in CONTEXT_REGIONS should be ignored."""
        region = _make_hippocampus(agent_config, mock_bus, mock_inference)

        messages = [
            _bus_msg('hippocampus', 'should be ignored'),
            _bus_msg('prefrontal_cortex', 'also ignored'),
        ]

        assert region._build_query(messages) == ''

    def test_deduplicates_by_region(self, agent_config, mock_bus, mock_inference):
        """Only the last message from each region should be included (reversed iteration)."""
        region = _make_hippocampus(agent_config, mock_bus, mock_inference)

        messages = [
            _bus_msg('amygdala', 'old emotion'),
            _bus_msg('amygdala', 'new emotion'),
        ]

        query = region._build_query(messages)
        # Reversed iteration: 'new emotion' is seen first, 'old emotion' is a duplicate
        assert 'new emotion' in query
        assert 'old emotion' not in query

    def test_skips_empty_content(self, agent_config, mock_bus, mock_inference):
        """Messages with blank content should be skipped."""
        region = _make_hippocampus(agent_config, mock_bus, mock_inference)

        messages = [
            _bus_msg('amygdala', '   '),
            _bus_msg('sensory', 'real content'),
        ]

        query = region._build_query(messages)
        assert 'real content' in query

    def test_stops_after_all_context_regions_found(self, agent_config, mock_bus, mock_inference):
        """Once all CONTEXT_REGIONS are found, stop scanning."""
        region = _make_hippocampus(agent_config, mock_bus, mock_inference)

        messages = [
            _bus_msg('sensory', 'should not appear'),  # Earlier, won't be reached
            _bus_msg('amygdala', 'emo'),
            _bus_msg('sensory', 'sense'),
            _bus_msg('social_cortex', 'social'),
            _bus_msg('conversation_cortex', 'convo'),
        ]

        query = region._build_query(messages)
        # Reversed: convo, social, sense, emo — all 4 found, break
        assert 'convo' in query
        assert 'social' in query
        assert 'sense' in query
        assert 'emo' in query

    def test_joins_parts_with_pipe(self, agent_config, mock_bus, mock_inference):
        region = _make_hippocampus(agent_config, mock_bus, mock_inference)

        messages = [
            _bus_msg('amygdala', 'alpha'),
            _bus_msg('sensory', 'beta'),
        ]

        query = region._build_query(messages)
        assert ' | ' in query


@pytest.mark.django_db
class TestHippocampusProcess:
    """Tests for _process async method."""

    @pytest.mark.asyncio
    async def test_no_query_returns_skip(self, agent_config, mock_bus, mock_inference):
        """When no context regions have messages, _process returns skip."""
        region = _make_hippocampus(agent_config, mock_bus, mock_inference, memory_store=FakeMemoryStore())

        result = await region._process([])

        assert result is not None
        assert result['metadata']['skipped'] is True
        assert result['metadata']['reason'] == 'no_context'

    @pytest.mark.asyncio
    async def test_unchanged_query_returns_skip(self, agent_config, mock_bus, mock_inference):
        """When query is similar to last query, _process returns skip."""
        store = FakeMemoryStore(
            results=[MemoryResult(text='a memory', score=0.9)],
            total=1,
        )
        region = _make_hippocampus(agent_config, mock_bus, mock_inference, memory_store=store)
        # Set the last query to match exactly
        region._last_query = 'feeling curious'

        messages = [_bus_msg('amygdala', 'feeling curious')]

        result = await region._process(messages)

        assert result is not None
        assert result['metadata']['skipped'] is True
        assert result['metadata']['reason'] == 'unchanged'

    @pytest.mark.asyncio
    async def test_no_memory_store_returns_none(self, agent_config, mock_bus, mock_inference):
        """When memory_store is None, _process returns None."""
        region = _make_hippocampus(agent_config, mock_bus, mock_inference)
        # Ensure no memory store
        region._memory_store = None

        messages = [_bus_msg('amygdala', 'something new')]

        result = await region._process(messages)

        assert result is None

    @pytest.mark.asyncio
    async def test_no_results_returns_no_memories_message(self, agent_config, mock_bus, mock_inference):
        """When memory store returns no results, returns 'No relevant memories found'."""
        store = FakeMemoryStore(results=[], total=5)
        region = _make_hippocampus(agent_config, mock_bus, mock_inference, memory_store=store)
        region.save_state = AsyncMock()

        messages = [_bus_msg('amygdala', 'unique query content')]

        result = await region._process(messages)

        assert result is not None
        assert result['content'] == 'No relevant memories found'
        assert result['metadata']['result_count'] == 0
        assert result['escalation_score'] == 0.05
        assert region._last_query != ''
        region.save_state.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_results_found_returns_top_memory(self, agent_config, mock_bus, mock_inference):
        """When memories are found, returns the top memory preview."""
        store = FakeMemoryStore(
            results=[
                MemoryResult(text='Operator likes hiking in the mountains', score=0.92),
                MemoryResult(text='Operator enjoys coding Python', score=0.85),
            ],
            total=10,
        )
        region = _make_hippocampus(agent_config, mock_bus, mock_inference, memory_store=store)
        region.save_state = AsyncMock()

        messages = [_bus_msg('amygdala', 'totally new query')]

        result = await region._process(messages)

        assert result is not None
        assert 'Operator likes hiking' in result['content']
        assert result['escalation_score'] == 0.1
        assert result['metadata']['result_count'] == 2
        assert result['metadata']['top_score'] == 0.92
        assert region._last_query != ''
        region.save_state.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_long_memory_is_truncated_in_preview(self, agent_config, mock_bus, mock_inference):
        """Top memory longer than 120 chars should be truncated with ellipsis."""
        long_text = 'A' * 200
        store = FakeMemoryStore(
            results=[MemoryResult(text=long_text, score=0.9)],
            total=1,
        )
        region = _make_hippocampus(agent_config, mock_bus, mock_inference, memory_store=store)
        region.save_state = AsyncMock()

        messages = [_bus_msg('sensory', 'brand new query')]

        result = await region._process(messages)

        assert result is not None
        assert len(result['content']) == 123  # 120 + '...'
        assert result['content'].endswith('...')

    @pytest.mark.asyncio
    async def test_updates_last_query_and_time(self, agent_config, mock_bus, mock_inference):
        """_process should update _last_query and _last_search_time on success."""
        store = FakeMemoryStore(
            results=[MemoryResult(text='memory', score=0.8)],
            total=1,
        )
        region = _make_hippocampus(agent_config, mock_bus, mock_inference, memory_store=store)
        region.save_state = AsyncMock()

        before = time.time()
        messages = [_bus_msg('amygdala', 'fresh query here')]
        await region._process(messages)

        assert region._last_query != ''
        assert region._last_search_time >= before

    @pytest.mark.asyncio
    async def test_filters_empty_text_results(self, agent_config, mock_bus, mock_inference):
        """Results with empty text should be filtered out of the pairs."""
        store = FakeMemoryStore(
            results=[
                MemoryResult(text='', score=0.9),
                MemoryResult(text='real memory', score=0.8),
            ],
            total=2,
        )
        region = _make_hippocampus(agent_config, mock_bus, mock_inference, memory_store=store)
        region.save_state = AsyncMock()

        messages = [_bus_msg('conversation_cortex', 'another new query')]

        result = await region._process(messages)

        assert result is not None
        assert result['metadata']['result_count'] == 1
        assert 'real memory' in result['content']


@pytest.mark.django_db
class TestHippocampusOnStart:
    """Tests for the on_start lifecycle method."""

    @pytest.mark.asyncio
    async def test_on_start_calls_load_kb(self, agent_config, mock_bus, mock_inference):
        """on_start should call _load_kb in a thread."""
        store = FakeMemoryStore(total=3)
        region = _make_hippocampus(agent_config, mock_bus, mock_inference, memory_store=store)

        await region.on_start()

        # If injected store was used, _memory_store should still be the same store
        assert region._memory_store is store
