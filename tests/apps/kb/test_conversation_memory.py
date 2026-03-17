"""Tests for apps.kb.conversation_memory -- EDU extraction, search, and digests."""
from __future__ import annotations

import json
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from apps.kb.conversation_memory import (
    ConversationMemory,
    _build_where_filter,
    _iso_week,
    _parse_extraction_json,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_memory(edu_docs: list[str] | None = None, summary_docs: list[str] | None = None) -> ConversationMemory:
    """Build a ConversationMemory with mock ChromaDB collections."""
    client = MagicMock()
    ef = MagicMock()

    edu_col = MagicMock()
    edu_col.count.return_value = len(edu_docs) if edu_docs else 0

    summary_col = MagicMock()
    summary_col.count.return_value = len(summary_docs) if summary_docs else 0

    client.get_or_create_collection.side_effect = [edu_col, summary_col]

    mem = ConversationMemory(client, ef)
    mem._edu_collection = edu_col
    mem._summary_collection = summary_col
    return mem


# ---------------------------------------------------------------------------
# _iso_week
# ---------------------------------------------------------------------------


class TestIsoWeek:
    """Tests for _iso_week helper."""

    def test_format(self) -> None:
        dt = datetime(2026, 3, 13)
        result = _iso_week(dt)
        assert result.startswith('2026-W')
        assert len(result) == 8  # e.g. 2026-W11

    def test_week_number_padded(self) -> None:
        dt = datetime(2026, 1, 5)  # early January
        result = _iso_week(dt)
        parts = result.split('-W')
        assert len(parts[1]) == 2


# ---------------------------------------------------------------------------
# _parse_extraction_json
# ---------------------------------------------------------------------------


class TestParseExtractionJson:
    """Tests for the JSON parser helper."""

    def test_valid_json(self) -> None:
        raw = json.dumps({'topics': [{'topic': 'test', 'edus': ['edu1']}], 'session_summary': 'summary'})
        result = _parse_extraction_json(raw)
        assert result is not None
        assert result['topics'][0]['topic'] == 'test'

    def test_json_with_code_fences(self) -> None:
        raw = '```json\n{"topics": [], "session_summary": "hi"}\n```'
        result = _parse_extraction_json(raw)
        assert result is not None
        assert result['session_summary'] == 'hi'

    def test_trailing_commas_cleaned(self) -> None:
        raw = '{"topics": [{"topic": "a", "edus": ["b",],},], "session_summary": "c",}'
        result = _parse_extraction_json(raw)
        assert result is not None

    def test_invalid_json_returns_none(self) -> None:
        assert _parse_extraction_json('not json at all') is None

    def test_non_dict_returns_none(self) -> None:
        assert _parse_extraction_json('[1, 2, 3]') is None

    def test_missing_keys_returns_none(self) -> None:
        assert _parse_extraction_json('{"topics": []}') is None


# ---------------------------------------------------------------------------
# _build_where_filter
# ---------------------------------------------------------------------------


class TestBuildWhereFilter:
    """Tests for ChromaDB where-filter construction."""

    def test_no_filters_returns_none(self) -> None:
        assert _build_where_filter(None, None) is None

    def test_layer_only(self) -> None:
        result = _build_where_filter('edu', None)
        assert result == {'layer': 'edu'}

    def test_since_only(self) -> None:
        result = _build_where_filter(None, '2026-01-01')
        assert result == {'timestamp': {'$gte': '2026-01-01'}}

    def test_both_filters(self) -> None:
        result = _build_where_filter('session', '2026-01-01')
        assert '$and' in result
        assert len(result['$and']) == 2


# ---------------------------------------------------------------------------
# ConversationMemory
# ---------------------------------------------------------------------------


class TestConversationMemory:
    """Tests for ConversationMemory methods."""

    @patch('apps.kb.conversation_memory._names', return_value=('Agent', 'Operator'))
    def test_ingest_empty_session(self, _mock_names) -> None:
        mem = _make_memory()
        result = mem.ingest_session('')
        assert result['edu_count'] == 0
        assert result['summary_stored'] is False
        assert 'error' in result

    @patch('apps.kb.conversation_memory._names', return_value=('Agent', 'Operator'))
    @patch('apps.kb.conversation_memory._batch_upsert')
    def test_ingest_session_fallback(self, mock_upsert, _mock_names) -> None:
        """When API is unavailable, fallback chunking should work."""
        mem = _make_memory()
        mem._anthropic = None  # Force no API

        text = 'Hello this is a conversation. ' * 20
        result = mem.ingest_session(text, session_id='test-session')

        assert result['method'] == 'fallback'
        assert result['edu_count'] > 0
        assert result['summary_stored'] is True
        assert result['session_id'] == 'test-session'

    @patch('apps.kb.conversation_memory._names', return_value=('Agent', 'Operator'))
    @patch('apps.kb.conversation_memory._batch_upsert')
    def test_ingest_session_api_success(self, mock_upsert, _mock_names) -> None:
        """When API returns valid JSON, method should be 'api'."""
        mem = _make_memory()
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text=json.dumps({
            'topics': [{'topic': 'greeting', 'edus': ['Agent said hello.']}],
            'session_summary': 'A short conversation.',
        }))]
        mock_client.messages.create.return_value = mock_response
        mem._anthropic = mock_client

        result = mem.ingest_session('Hello!', session_id='api-test')
        assert result['method'] == 'api'
        assert result['edu_count'] == 1

    def test_fallback_extraction_chunks_text(self) -> None:
        text = 'word ' * 600
        result = ConversationMemory._fallback_extraction(text.strip())
        assert 'topics' in result
        assert 'session_summary' in result
        assert len(result['topics'][0]['edus']) >= 2

    def test_fallback_extraction_short_summary(self) -> None:
        text = 'Short conversation.'
        result = ConversationMemory._fallback_extraction(text)
        assert result['session_summary'] == text

    def test_fallback_extraction_long_summary_truncated(self) -> None:
        text = 'x' * 600
        result = ConversationMemory._fallback_extraction(text)
        assert result['session_summary'].endswith('...')

    def test_search_empty_collections(self) -> None:
        mem = _make_memory()
        result = mem.search('test query')
        assert result == {'results': []}

    def test_search_with_results(self) -> None:
        mem = _make_memory(edu_docs=['doc1'])
        mem._edu_collection.count.return_value = 1
        mem._edu_collection.query.return_value = {
            'documents': [['found edu']],
            'metadatas': [[{'layer': 'edu', 'session_id': 's1', 'topic': 't1', 'timestamp': '2026-01-01'}]],
            'distances': [[0.3]],
        }
        result = mem.search('test', layer='edu')
        assert len(result['results']) == 1
        assert result['results'][0]['score'] == 0.7

    def test_get_recent_context_empty(self) -> None:
        mem = _make_memory()
        mem._summary_collection.count.return_value = 0
        result = mem.get_recent_context()
        assert 'No conversation history' in result

    def test_get_recent_context_with_sessions(self) -> None:
        mem = _make_memory(summary_docs=['summary1'])
        mem._summary_collection.count.return_value = 1
        mem._summary_collection.get.side_effect = [
            {
                'documents': ['A great session.'],
                'metadatas': [{'session_id': 's1', 'session_type': 'interactive', 'timestamp': '2026-03-13T10:00:00'}],
            },
            {'documents': []},  # weekly digest lookup
        ]
        result = mem.get_recent_context(n_sessions=1)
        assert '2026-03-13' in result
        assert 'A great session.' in result
