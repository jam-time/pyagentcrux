"""Tests for apps.memory.search -- semantic search interface."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from apps.memory.models import Chunk, Collection, Memory


@pytest.fixture()
def mock_backend():
    """Patch get_backend to return a mock ChromaDBBackend."""
    mock = MagicMock()
    with patch('apps.memory.search.get_backend', return_value=mock):
        yield mock


@pytest.mark.django_db
class TestSearch:
    """Tests for search_memories()."""

    def test_semantic_search(self, mock_backend) -> None:
        from apps.memory.search import search_memories

        col = Collection.objects.create(name='test_memories', description='test')
        mem = Memory.objects.create(
            collection=col,
            category='journal',
            title='Test Entry',
            content='Some content',
            source_file='test.md',
        )
        chunk = Chunk.objects.create(
            memory=mem,
            collection=col,
            text='Some content',
            section_title='Test Entry',
            chunk_index=0,
            chromadb_id='chunk-001',
        )

        mock_backend.search.return_value = [
            {
                'id': 'chunk-001',
                'text': 'Some content',
                'metadata': {'section_title': 'Test Entry', 'source_file': 'test.md'},
                'distance': 0.2,
            },
        ]

        results = search_memories('content', n_results=5, collection_name='test_memories')

        assert len(results) == 1
        assert results[0]['text'] == 'Some content'
        assert results[0]['score'] == 0.8
        assert results[0]['memory_id'] == mem.pk
        assert results[0]['title'] == 'Test Entry'

    def test_filter_by_collection_name(self, mock_backend) -> None:
        from apps.memory.search import search_memories

        col_a = Collection.objects.create(name='col_a')
        col_b = Collection.objects.create(name='col_b')

        mock_backend.search.return_value = []

        results = search_memories('query', collection_name='col_a')

        # Should only search col_a, not col_b
        mock_backend.search.assert_called_once()
        call_kwargs = mock_backend.search.call_args[1]
        assert call_kwargs['collection_name'] == 'col_a'

    def test_empty_collections_returns_empty(self, mock_backend) -> None:
        from apps.memory.search import search_memories

        # No collections in DB, no collection_name specified
        results = search_memories('query')
        assert results == []
        mock_backend.search.assert_not_called()

    def test_category_filter_passed_to_backend(self, mock_backend) -> None:
        from apps.memory.search import search_memories

        Collection.objects.create(name='mem_col')
        mock_backend.search.return_value = []

        search_memories('query', collection_name='mem_col', category='journal')

        call_kwargs = mock_backend.search.call_args[1]
        assert call_kwargs['where_filter'] == {'category': 'journal'}
