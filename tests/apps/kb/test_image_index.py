"""Tests for apps.kb.image_index -- image search and browsing."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from apps.kb import image_index
from apps.kb.image_index import (
    _score_match,
    _tokenize,
    get_image_count,
    get_random_image,
    list_subfolders,
    search_images,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_INDEX = {
    'version': 1,
    'indexed_at': '2026-03-13',
    'images': {
        'img1': {
            'path': 'avatars/happy.png',
            'abs_path': '/data/avatars/happy.png',
            'thumb_path': '/data/avatars/happy_thumb.png',
            'description': 'A cheerful anime girl with purple hair smiling',
            'subfolder': 'avatars',
            'filename': 'happy.png',
        },
        'img2': {
            'path': 'portraits/serious.png',
            'abs_path': '/data/portraits/serious.png',
            'thumb_path': '',
            'description': 'A serious expression with dark background',
            'subfolder': 'portraits',
            'filename': 'serious.png',
        },
        'img3': {
            'path': 'avatars/wink.png',
            'abs_path': '/data/avatars/wink.png',
            'thumb_path': '',
            'description': 'Playful winking anime character with purple hair',
            'subfolder': 'avatars',
            'filename': 'wink.png',
        },
    },
}


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    """Reset the module-level cache before each test."""
    image_index._cached_index = None
    image_index._cached_mtime = 0.0


@pytest.fixture()
def index_file(tmp_path) -> Path:
    """Write a sample index file and patch _get_index_path to return it."""
    p = tmp_path / 'image_index.json'
    p.write_text(json.dumps(SAMPLE_INDEX), encoding='utf-8')
    return p


def _patch_index(index_path: Path):
    """Return a context manager that patches _get_index_path."""
    return patch('apps.kb.image_index._get_index_path', return_value=index_path)


# ---------------------------------------------------------------------------
# _tokenize
# ---------------------------------------------------------------------------


class TestTokenize:
    """Tests for the _tokenize helper."""

    def test_basic_words(self) -> None:
        assert _tokenize('Hello World') == {'hello', 'world'}

    def test_underscores_and_slashes(self) -> None:
        tokens = _tokenize('some_path/to/file_name')
        assert 'some' in tokens
        assert 'file' in tokens
        assert 'name' in tokens

    def test_empty_string(self) -> None:
        assert _tokenize('') == set()


# ---------------------------------------------------------------------------
# _score_match
# ---------------------------------------------------------------------------


class TestScoreMatch:
    """Tests for the scoring function."""

    def test_no_match_returns_zero(self) -> None:
        assert _score_match({'xyz'}, 'hello world') == 0.0

    def test_partial_match(self) -> None:
        score = _score_match({'hello', 'xyz'}, 'hello world')
        assert score > 0.0

    def test_full_match_higher_score(self) -> None:
        partial = _score_match({'hello', 'xyz'}, 'hello world')
        full = _score_match({'hello', 'world'}, 'hello world')
        assert full > partial


# ---------------------------------------------------------------------------
# search_images
# ---------------------------------------------------------------------------


class TestSearchImages:
    """Tests for search_images."""

    def test_search_finds_matching_images(self, index_file) -> None:
        with _patch_index(index_file):
            results = search_images('purple hair')
        assert len(results) >= 1
        assert all('purple' in r['description'].lower() or 'hair' in r['description'].lower() for r in results)

    def test_search_respects_subfolder(self, index_file) -> None:
        with _patch_index(index_file):
            results = search_images('anime', subfolder='portraits')
        for r in results:
            assert r['subfolder'] == 'portraits'

    def test_search_empty_query_returns_empty(self, index_file) -> None:
        with _patch_index(index_file):
            results = search_images('')
        assert results == []

    def test_search_n_limits_results(self, index_file) -> None:
        with _patch_index(index_file):
            results = search_images('anime', n=1)
        assert len(results) <= 1

    def test_search_missing_index_returns_empty(self, tmp_path) -> None:
        missing = tmp_path / 'nonexistent.json'
        with _patch_index(missing):
            results = search_images('anything')
        assert results == []


# ---------------------------------------------------------------------------
# get_random_image
# ---------------------------------------------------------------------------


class TestGetRandomImage:
    """Tests for get_random_image."""

    def test_returns_image_dict(self, index_file) -> None:
        with _patch_index(index_file):
            result = get_random_image()
        assert result is not None
        assert 'path' in result
        assert 'description' in result

    def test_subfolder_filter(self, index_file) -> None:
        with _patch_index(index_file):
            result = get_random_image(subfolder='portraits')
        assert result is not None
        assert result['subfolder'] == 'portraits'

    def test_mood_filter(self, index_file) -> None:
        with _patch_index(index_file):
            result = get_random_image(mood='cheerful')
        assert result is not None
        assert 'cheerful' in result['description'].lower()

    def test_no_match_returns_none(self, index_file) -> None:
        with _patch_index(index_file):
            result = get_random_image(subfolder='nonexistent')
        assert result is None

    def test_empty_index_returns_none(self, tmp_path) -> None:
        p = tmp_path / 'image_index.json'
        p.write_text(json.dumps({'version': 1, 'images': {}}), encoding='utf-8')
        with _patch_index(p):
            result = get_random_image()
        assert result is None


# ---------------------------------------------------------------------------
# list_subfolders / get_image_count
# ---------------------------------------------------------------------------


class TestListSubfolders:
    """Tests for list_subfolders."""

    def test_returns_sorted_subfolders(self, index_file) -> None:
        with _patch_index(index_file):
            result = list_subfolders()
        assert result == ['avatars', 'portraits']


class TestGetImageCount:
    """Tests for get_image_count."""

    def test_returns_correct_count(self, index_file) -> None:
        with _patch_index(index_file):
            assert get_image_count() == 3

    def test_empty_index(self, tmp_path) -> None:
        p = tmp_path / 'image_index.json'
        p.write_text(json.dumps({'version': 1, 'images': {}}), encoding='utf-8')
        with _patch_index(p):
            assert get_image_count() == 0
