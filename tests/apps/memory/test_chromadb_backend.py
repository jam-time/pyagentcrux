"""Tests for apps.memory.chromadb_backend -- ChromaDB vector storage wrapper."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from apps.memory.chromadb_backend import ChromaDBBackend


@pytest.fixture()
def backend(tmp_path) -> ChromaDBBackend:
    """Create a ChromaDBBackend with mocked ChromaDB client."""
    mock_client = MagicMock()
    with patch('chromadb.PersistentClient', return_value=mock_client):
        b = ChromaDBBackend(persist_dir=tmp_path / 'chroma')
        # Pre-initialize the client so tests can access mock_client
        _ = b.client
        b._mock_client = mock_client
        yield b


class TestChromaDBBackend:
    """Tests for add, search, and collection operations."""

    def test_add_documents(self, backend) -> None:
        mock_collection = MagicMock()
        backend._mock_client.get_or_create_collection.return_value = mock_collection

        chunks = [
            {'id': 'doc1', 'text': 'Hello world', 'metadata': {'source': 'test'}},
            {'id': 'doc2', 'text': 'Goodbye world', 'metadata': {'source': 'test'}},
        ]
        result = backend.add_chunks('test_collection', chunks)

        assert result == ['doc1', 'doc2']
        mock_collection.upsert.assert_called_once()
        call_kwargs = mock_collection.upsert.call_args[1]
        assert call_kwargs['ids'] == ['doc1', 'doc2']
        assert call_kwargs['documents'] == ['Hello world', 'Goodbye world']

    def test_add_empty_chunks_returns_empty(self, backend) -> None:
        result = backend.add_chunks('test_collection', [])
        assert result == []

    def test_query_returns_results(self, backend) -> None:
        mock_collection = MagicMock()
        mock_collection.count.return_value = 2
        mock_collection.query.return_value = {
            'ids': [['doc1', 'doc2']],
            'documents': [['Hello world', 'Goodbye']],
            'metadatas': [[{'source': 'a'}, {'source': 'b'}]],
            'distances': [[0.1, 0.5]],
        }
        backend._mock_client.get_collection.return_value = mock_collection

        results = backend.search('test_collection', 'hello', n_results=5)

        assert len(results) == 2
        assert results[0]['id'] == 'doc1'
        assert results[0]['text'] == 'Hello world'
        assert results[0]['distance'] == 0.1

    def test_query_nonexistent_collection_returns_empty(self, backend) -> None:
        backend._mock_client.get_collection.side_effect = ValueError('Collection not found')

        results = backend.search('missing_collection', 'query')
        assert results == []

    def test_collection_operations(self, backend) -> None:
        """get_or_create_collection, delete_collection, collection_count."""
        mock_collection = MagicMock()
        mock_collection.count.return_value = 42
        backend._mock_client.get_or_create_collection.return_value = mock_collection
        backend._mock_client.get_collection.return_value = mock_collection

        col = backend.get_or_create_collection('my_col')
        assert col is mock_collection

        count = backend.collection_count('my_col')
        assert count == 42

        backend.delete_collection('my_col')
        backend._mock_client.delete_collection.assert_called_once_with('my_col')

    def test_delete_documents(self, backend) -> None:
        mock_collection = MagicMock()
        backend._mock_client.get_collection.return_value = mock_collection

        backend.delete('my_col', ['id1', 'id2'])
        mock_collection.delete.assert_called_once_with(ids=['id1', 'id2'])

    def test_delete_empty_ids_is_noop(self, backend) -> None:
        backend.delete('my_col', [])
        backend._mock_client.get_collection.assert_not_called()
