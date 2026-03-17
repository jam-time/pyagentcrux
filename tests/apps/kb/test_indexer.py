"""Tests for apps.kb.indexer -- ChromaDB indexing and file discovery."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from apps.kb import indexer


class TestIndexer:
    """Tests for file discovery, exclusion, and chunking pipeline."""

    def test_file_discovery(self, tmp_path) -> None:
        """_discover_project_files finds .py, .md, .ts files."""
        (tmp_path / 'main.py').write_text('print("hi")', encoding='utf-8')
        (tmp_path / 'README.md').write_text('# Readme', encoding='utf-8')
        (tmp_path / 'index.ts').write_text('export {}', encoding='utf-8')
        (tmp_path / 'data.csv').write_text('a,b,c', encoding='utf-8')

        files = indexer._discover_project_files(tmp_path)
        names = {f.name for f in files}

        assert 'main.py' in names
        assert 'README.md' in names
        assert 'index.ts' in names
        assert 'data.csv' not in names

    def test_exclusion_patterns(self, tmp_path) -> None:
        """Directories in SKIP_DIRS are excluded from discovery."""
        src = tmp_path / 'src'
        src.mkdir()
        (src / 'app.py').write_text('code', encoding='utf-8')

        venv = tmp_path / '.venv'
        venv.mkdir()
        (venv / 'lib.py').write_text('code', encoding='utf-8')

        pycache = tmp_path / '__pycache__'
        pycache.mkdir()
        (pycache / 'mod.py').write_text('code', encoding='utf-8')

        files = indexer._discover_project_files(tmp_path)
        names = {f.name for f in files}

        assert 'app.py' in names
        assert 'lib.py' not in names
        assert 'mod.py' not in names

    def test_chunking_pipeline(self, tmp_path) -> None:
        """index_project_files chunks discovered files and calls batch_upsert."""
        (tmp_path / 'module.py').write_text(
            'def hello():\n    return "world"\n\ndef goodbye():\n    return "bye"\n',
            encoding='utf-8',
        )

        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection

        with (
            patch.object(indexer, 'get_chroma_client', return_value=mock_client),
            patch.object(indexer, 'get_embedding_function', return_value=MagicMock()),
            patch.object(indexer, '_batch_upsert') as mock_upsert,
        ):
            result = indexer.index_project_files(str(tmp_path))

        assert result['files_found'] >= 1
        assert result['chunks_indexed'] >= 1
        mock_upsert.assert_called_once()

    def test_index_project_files_missing_dir_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            indexer.index_project_files('/nonexistent/path/abc123')

    def test_readme_prioritized(self, tmp_path) -> None:
        """README.md appears in results even if no src directory."""
        (tmp_path / 'README.md').write_text('# Project', encoding='utf-8')

        files = indexer._discover_project_files(tmp_path)
        assert any(f.name == 'README.md' for f in files)
