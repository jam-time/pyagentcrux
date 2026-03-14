"""Tests for apps.kb.embeddings -- SentenceTransformerEF."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from apps.kb.embeddings import SentenceTransformerEF


class TestSentenceTransformerEF:
    """Tests for the lazy-loading embedding function."""

    def test_model_initially_none(self) -> None:
        ef = SentenceTransformerEF()
        assert ef._model is None

    @patch('sentence_transformers.SentenceTransformer')
    def test_model_lazy_loads(self, mock_st_class) -> None:
        mock_model = MagicMock()
        mock_st_class.return_value = mock_model

        ef = SentenceTransformerEF()
        ef._model = None  # ensure clean state
        result = ef.model
        assert result is mock_model
        mock_st_class.assert_called_once()

    @patch('sentence_transformers.SentenceTransformer')
    def test_model_cached_after_load(self, mock_st_class) -> None:
        mock_st_class.return_value = MagicMock()
        ef = SentenceTransformerEF()
        ef._model = None
        _ = ef.model
        _ = ef.model
        mock_st_class.assert_called_once()

    def test_call_invokes_encode_and_tolist(self) -> None:
        expected = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        mock_encode_result = MagicMock()
        mock_encode_result.tolist.return_value = expected
        mock_model = MagicMock()
        mock_model.encode.return_value = mock_encode_result

        ef = SentenceTransformerEF()
        ef._model = mock_model
        result = ef(['doc1', 'doc2'])
        mock_model.encode.assert_called_once_with(['doc1', 'doc2'])
        mock_encode_result.tolist.assert_called_once()
        # Result passes through ChromaDB validation, so check structure
        assert len(result) == 2
