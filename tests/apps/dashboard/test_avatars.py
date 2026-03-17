"""Tests for apps.dashboard.avatars -- avatar semantic search and indexing."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from apps.dashboard.avatars import (
    DEFAULT_AVATAR,
    _default_avatar_result,
    _discover_images,
    _filename_to_description,
    _filename_to_emotion,
    _format_result,
    _load_metadata,
    index_avatars,
    search_avatar,
)


class TestFilenameToDescription:
    """Tests for _filename_to_description helper."""

    def test_basic_underscore_name(self) -> None:
        assert _filename_to_description('cheerful_sunny.png') == 'cheerful sunny'

    def test_strips_version_suffix(self) -> None:
        assert _filename_to_description('calm_v3.png') == 'calm'

    def test_strips_series_suffix(self) -> None:
        assert _filename_to_description('excited_s2.png') == 'excited'

    def test_strips_numeric_prefix(self) -> None:
        assert _filename_to_description('01_standing_neutral.png') == 'standing neutral'

    def test_hyphens_replaced(self) -> None:
        assert _filename_to_description('warm-tender.png') == 'warm tender'

    def test_combined_stripping(self) -> None:
        assert _filename_to_description('05_playful_bounce_v2.png') == 'playful bounce'


class TestFilenameToEmotion:
    """Tests for _filename_to_emotion helper."""

    def test_known_emotion(self) -> None:
        assert _filename_to_emotion('cheerful_sunny.png') == 'cheerful'

    def test_crying_detected(self) -> None:
        assert _filename_to_emotion('03_crying_soft.png') == 'crying'

    def test_no_match_returns_neutral(self) -> None:
        assert _filename_to_emotion('random_stuff.png') == 'neutral'

    def test_case_insensitive(self) -> None:
        assert _filename_to_emotion('EXCITED_bounce.PNG') == 'excited'

    def test_priority_order(self) -> None:
        # 'crying' appears before 'bored' in the keyword list
        assert _filename_to_emotion('crying_bored.png') == 'crying'


class TestLoadMetadata:
    """Tests for _load_metadata -- sidecar loading with fallback."""

    def test_no_sidecar_uses_filename(self, tmp_path: Path) -> None:
        img = tmp_path / 'cheerful_sunny.png'
        img.write_bytes(b'fake')

        meta = _load_metadata(img)
        assert meta['description'] == 'cheerful sunny'
        assert meta['emotion'] == 'cheerful'
        assert meta['tags'] == []
        assert meta['filename'] == 'cheerful_sunny.png'

    def test_sidecar_overrides(self, tmp_path: Path) -> None:
        img = tmp_path / 'test.png'
        img.write_bytes(b'fake')
        sidecar = tmp_path / 'test.metadata.json'
        sidecar.write_text(json.dumps({
            'description': 'custom desc',
            'tags': ['happy', 'bright'],
            'emotion': 'joyful',
        }), encoding='utf-8')

        meta = _load_metadata(img)
        assert meta['description'] == 'custom desc'
        assert meta['tags'] == ['happy', 'bright']
        assert meta['emotion'] == 'joyful'

    def test_malformed_sidecar_falls_back(self, tmp_path: Path) -> None:
        img = tmp_path / 'calm.png'
        img.write_bytes(b'fake')
        sidecar = tmp_path / 'calm.metadata.json'
        sidecar.write_text('not valid json', encoding='utf-8')

        meta = _load_metadata(img)
        assert meta['description'] == 'calm'
        assert meta['emotion'] == 'calm'


class TestDiscoverImages:
    """Tests for _discover_images directory scanning."""

    def test_empty_directory(self, tmp_path: Path) -> None:
        assert _discover_images(tmp_path) == []

    def test_nonexistent_directory(self, tmp_path: Path) -> None:
        assert _discover_images(tmp_path / 'nope') == []

    def test_finds_images(self, tmp_path: Path) -> None:
        (tmp_path / 'a.png').write_bytes(b'fake')
        (tmp_path / 'b.jpg').write_bytes(b'fake')
        (tmp_path / 'c.txt').write_bytes(b'not an image')

        results = _discover_images(tmp_path)
        filenames = [m['filename'] for _, m in results]
        assert 'a.png' in filenames
        assert 'b.jpg' in filenames
        assert 'c.txt' not in filenames

    def test_skips_metadata_json(self, tmp_path: Path) -> None:
        (tmp_path / 'a.png').write_bytes(b'fake')
        (tmp_path / 'a.metadata.json').write_text('{}', encoding='utf-8')

        results = _discover_images(tmp_path)
        assert len(results) == 1

    def test_relative_path_set(self, tmp_path: Path) -> None:
        sub = tmp_path / 'emotions'
        sub.mkdir()
        (sub / 'happy.png').write_bytes(b'fake')

        results = _discover_images(tmp_path)
        assert results[0][1]['relative_path'] == 'emotions/happy.png'


class TestFormatResult:
    """Tests for _format_result helper."""

    def test_formats_chromadb_result(self) -> None:
        result = {
            'metadata': {
                'filename': 'cheerful.png',
                'relative_path': 'emotions/cheerful.png',
                'emotion': 'cheerful',
            },
            'distance': 0.3,
            'text': 'cheerful sunny',
        }
        formatted = _format_result(result)
        assert formatted['filename'] == 'cheerful.png'
        assert formatted['score'] == round(1.0 - 0.3, 4)
        assert formatted['description'] == 'cheerful sunny'

    def test_defaults_on_missing_keys(self) -> None:
        formatted = _format_result({})
        assert formatted['filename'] == DEFAULT_AVATAR
        assert formatted['score'] == 0.0


class TestDefaultAvatarResult:
    """Tests for _default_avatar_result."""

    def test_returns_neutral_default(self) -> None:
        result = _default_avatar_result()
        assert result['filename'] == DEFAULT_AVATAR
        assert result['emotion'] == 'neutral'
        assert result['score'] == 0.0
        assert result['distance'] == 1.0


class TestIndexAvatars:
    """Tests for index_avatars -- ChromaDB indexing."""

    @patch('apps.dashboard.avatars.get_backend')
    @patch('apps.dashboard.avatars.settings')
    def test_no_images_returns_zero(self, mock_settings, mock_get_backend, tmp_path: Path) -> None:
        mock_settings.PYAGENTCRUX_AVATAR_DIR = tmp_path / 'empty'
        result = index_avatars()
        assert result == {'indexed': 0, 'skipped': 0}

    @patch('apps.dashboard.avatars.get_backend')
    @patch('apps.dashboard.avatars.settings')
    def test_indexes_new_images(self, mock_settings, mock_get_backend, tmp_path: Path) -> None:
        mock_settings.PYAGENTCRUX_AVATAR_DIR = tmp_path
        (tmp_path / 'happy.png').write_bytes(b'fake')
        (tmp_path / 'sad.png').write_bytes(b'fake')

        mock_backend = MagicMock()
        mock_get_backend.return_value = mock_backend
        mock_collection = MagicMock()
        mock_backend.get_or_create_collection.return_value = mock_collection
        mock_collection.get.return_value = {'ids': [], 'metadatas': []}

        result = index_avatars()
        assert result['indexed'] == 2
        assert result['skipped'] == 0
        mock_backend.add_chunks.assert_called_once()

    @patch('apps.dashboard.avatars.get_backend')
    @patch('apps.dashboard.avatars.settings')
    def test_force_reindexes_all(self, mock_settings, mock_get_backend, tmp_path: Path) -> None:
        mock_settings.PYAGENTCRUX_AVATAR_DIR = tmp_path
        (tmp_path / 'a.png').write_bytes(b'fake')

        mock_backend = MagicMock()
        mock_get_backend.return_value = mock_backend

        result = index_avatars(force=True)
        assert result['indexed'] == 1


class TestSearchAvatar:
    """Tests for search_avatar -- ChromaDB query wrapper."""

    @patch('apps.dashboard.avatars.get_backend')
    def test_returns_match(self, mock_get_backend) -> None:
        mock_backend = MagicMock()
        mock_get_backend.return_value = mock_backend
        mock_backend.search.return_value = [{
            'metadata': {
                'filename': 'cheerful.png',
                'relative_path': 'cheerful.png',
                'emotion': 'cheerful',
            },
            'distance': 0.2,
            'text': 'cheerful sunny',
        }]

        result = search_avatar('happy and cheerful')
        assert result['filename'] == 'cheerful.png'
        assert result['score'] == round(1.0 - 0.2, 4)

    @patch('apps.dashboard.avatars.get_backend')
    def test_no_results_returns_default(self, mock_get_backend) -> None:
        mock_backend = MagicMock()
        mock_get_backend.return_value = mock_backend
        mock_backend.search.return_value = []

        result = search_avatar('nonexistent mood')
        assert result['filename'] == DEFAULT_AVATAR

    @patch('apps.dashboard.avatars.get_backend')
    def test_exception_returns_default(self, mock_get_backend) -> None:
        mock_backend = MagicMock()
        mock_get_backend.return_value = mock_backend
        mock_backend.search.side_effect = RuntimeError('chromadb down')

        result = search_avatar('anything')
        assert result['filename'] == DEFAULT_AVATAR

    @patch('apps.dashboard.avatars.get_backend')
    def test_multiple_results(self, mock_get_backend) -> None:
        mock_backend = MagicMock()
        mock_get_backend.return_value = mock_backend
        mock_backend.search.return_value = [
            {'metadata': {'filename': 'a.png', 'relative_path': 'a.png', 'emotion': 'happy'}, 'distance': 0.1, 'text': 'a'},
            {'metadata': {'filename': 'b.png', 'relative_path': 'b.png', 'emotion': 'calm'}, 'distance': 0.3, 'text': 'b'},
        ]

        result = search_avatar('test', n_results=2)
        assert isinstance(result, list)
        assert len(result) == 2
