"""Tests for apps.memory.indexer -- directory/file indexing pipeline."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from apps.memory.indexer import (
    _discover_files,
    _extract_title,
    index_directory,
    index_file,
)


# ---------------------------------------------------------------------------
# _discover_files
# ---------------------------------------------------------------------------


class TestDiscoverFiles:
    """Tests for the file discovery helper."""

    def test_finds_matching_files(self, tmp_path) -> None:
        (tmp_path / 'readme.md').write_text('hello', encoding='utf-8')
        (tmp_path / 'script.py').write_text('pass', encoding='utf-8')
        (tmp_path / 'data.txt').write_text('data', encoding='utf-8')

        files = _discover_files(tmp_path, ['*.md', '*.py'])
        names = {f.name for f in files}
        assert 'readme.md' in names
        assert 'script.py' in names
        assert 'data.txt' not in names

    def test_skips_excluded_dirs(self, tmp_path) -> None:
        pycache = tmp_path / '__pycache__'
        pycache.mkdir()
        (pycache / 'cached.py').write_text('pass', encoding='utf-8')

        files = _discover_files(tmp_path, ['*.py'])
        assert len(files) == 0

    def test_recursive_discovery(self, tmp_path) -> None:
        sub = tmp_path / 'subdir'
        sub.mkdir()
        (sub / 'nested.md').write_text('nested', encoding='utf-8')

        files = _discover_files(tmp_path, ['*.md'])
        assert len(files) == 1
        assert files[0].name == 'nested.md'

    def test_empty_directory(self, tmp_path) -> None:
        assert _discover_files(tmp_path, ['*.md']) == []


# ---------------------------------------------------------------------------
# _extract_title
# ---------------------------------------------------------------------------


class TestExtractTitle:
    """Tests for title extraction."""

    def test_extracts_markdown_heading(self) -> None:
        assert _extract_title('# My Title\n\nContent.', Path('file.md')) == 'My Title'

    def test_falls_back_to_stem(self) -> None:
        assert _extract_title('No heading here.', Path('my_file.md')) == 'my_file'

    def test_strips_whitespace(self) -> None:
        assert _extract_title('#   Spaced Title  \n\nContent.', Path('f.md')) == 'Spaced Title'


# ---------------------------------------------------------------------------
# index_file
# ---------------------------------------------------------------------------


class TestIndexFile:
    """Tests for single-file indexing."""

    @pytest.mark.django_db
    @patch('apps.memory.indexer.get_backend')
    def test_indexes_markdown_file(self, mock_backend, tmp_path) -> None:
        from apps.memory.models import Collection

        md_file = tmp_path / 'test.md'
        md_file.write_text('# Test\n\nSome content here.', encoding='utf-8')

        mock_be = MagicMock()
        mock_be.embedding_function.model_name = 'test-model'
        mock_be.add_chunks.return_value = ['chunk-id-0']
        mock_be.delete.return_value = None
        mock_backend.return_value = mock_be

        count = index_file(md_file, 'test_collection')
        assert count >= 1
        mock_be.add_chunks.assert_called_once()

        # Verify Django records created
        col = Collection.objects.get(name='test_collection')
        assert col.memories.count() == 1

    @patch('apps.memory.indexer.get_backend')
    def test_empty_file_returns_zero(self, mock_backend, tmp_path) -> None:
        empty = tmp_path / 'empty.md'
        empty.write_text('', encoding='utf-8')
        assert index_file(empty, 'test_collection') == 0

    @patch('apps.memory.indexer.get_backend')
    def test_unreadable_file_returns_zero(self, mock_backend, tmp_path) -> None:
        missing = tmp_path / 'nonexistent.md'
        assert index_file(missing, 'test_collection') == 0


# ---------------------------------------------------------------------------
# index_directory
# ---------------------------------------------------------------------------


class TestIndexDirectory:
    """Tests for directory-level indexing."""

    def test_nonexistent_directory_raises(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            index_directory(tmp_path / 'nope', 'test')

    @patch('apps.memory.indexer.index_file', return_value=3)
    @patch('apps.memory.indexer.get_backend')
    @patch('apps.memory.indexer.Collection.objects')
    @patch('apps.memory.indexer.Memory.objects')
    def test_indexes_files_in_directory(
        self, mock_mem_objs, mock_col_objs, mock_backend, mock_index_file, tmp_path,
    ) -> None:
        (tmp_path / 'doc.md').write_text('# Doc', encoding='utf-8')

        mock_be = MagicMock()
        mock_be.embedding_function.model_name = 'test-model'
        mock_backend.return_value = mock_be

        mock_collection = MagicMock()
        mock_collection.chunks.count.return_value = 3
        mock_col_objs.get_or_create.return_value = (mock_collection, True)
        mock_mem_objs.filter.return_value.only.return_value = []

        stats = index_directory(tmp_path, 'test_col')
        assert stats['indexed'] == 1
        assert stats['chunks'] == 3
