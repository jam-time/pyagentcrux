"""Integration tests for the KB emotional metadata system.

Verifies that emotional state from amygdala_state.json is attached to ChromaDB
chunks during indexing, that indexing works without emotional state, and that
emotional metadata can be used as a search filter.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import chromadb
import pytest

from tests.integration.conftest import FakeEmbedder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_amygdala_state(state_dir: Path, state: dict[str, Any]) -> Path:
    """Write an amygdala_state.json file and return its path."""
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / 'amygdala_state.json'
    path.write_text(json.dumps(state, indent=2), encoding='utf-8')
    return path


def _create_memory_file(memory_dir: Path, subdir: str, filename: str, content: str) -> Path:
    """Create a markdown memory file in the given subdirectory."""
    target_dir = memory_dir / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / filename
    path.write_text(content, encoding='utf-8')
    return path


def _index_memories_with_patches(
    memory_dir: Path,
    brain_state_dir: Path,
    chroma_client: chromadb.ClientAPI,
    embedder: FakeEmbedder,
    collection_name: str = 'test_memories',
    memory_dirs: list[str] | None = None,
) -> dict[str, int]:
    """Run the indexer with all external deps patched to use test fixtures."""
    from apps.kb.indexer import index_memories

    dirs = memory_dirs or ['journal']

    with (
        patch('apps.kb.indexer.get_chroma_client', return_value=chroma_client),
        patch('apps.kb.indexer.get_embedding_function', return_value=embedder),
        patch('apps.kb.constants.MEMORIES_COLLECTION', collection_name),
        patch('apps.kb.indexer.MEMORIES_COLLECTION', collection_name),
        patch('apps.kb.indexer.MEMORY_DIRS', dirs),
        patch('django.conf.settings.PYAGENTCRUX_MEMORY_DIR', memory_dir),
        patch(
            'apps.kb.indexer._read_current_emotion',
            side_effect=lambda: _read_emotion_from_path(brain_state_dir),
        ),
    ):
        return index_memories()


def _read_emotion_from_path(brain_state_dir: Path) -> dict[str, float]:
    """Read emotion from a specific brain-state dir (test helper)."""
    state_path = brain_state_dir / 'amygdala_state.json'
    if not state_path.exists():
        return {}
    try:
        state = json.loads(state_path.read_text(encoding='utf-8'))
        keys = ('valence', 'arousal', 'desire', 'warmth', 'curiosity', 'creativity')
        return {k: round(float(state.get(k, 0.0)), 4) for k in keys}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestIndexWithEmotion:
    """Index memories with amygdala state present -> verify emotional metadata on chunks."""

    def test_index_with_emotion(
        self,
        tmp_path: Path,
        inmemory_chromadb: chromadb.ClientAPI,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Write amygdala state -> index memory -> verify emotional metadata attached to ChromaDB chunk."""
        memory_dir = tmp_path / 'memories'
        brain_state_dir = tmp_path / 'brain-state'

        # Create emotional state
        _write_amygdala_state(brain_state_dir, {
            'emotion': 'excited curiosity',
            'valence': 0.85,
            'arousal': 0.7,
            'desire': 0.3,
            'warmth': 0.6,
            'curiosity': 0.9,
            'creativity': 0.5,
        })

        # Create a memory file
        _create_memory_file(
            memory_dir, 'journal', 'test_entry.md',
            '# Today\n\nI learned something fascinating about neural networks.\n',
        )

        collection_name = 'test_emotion_memories'
        stats = _index_memories_with_patches(
            memory_dir, brain_state_dir, inmemory_chromadb, fake_embedder,
            collection_name=collection_name,
        )

        assert stats.get('journal', 0) > 0, f'No journal chunks indexed: {stats}'

        # Retrieve the collection and check metadata
        collection = inmemory_chromadb.get_collection(name=collection_name, embedding_function=fake_embedder)
        results = collection.get(include=['metadatas', 'documents'])

        assert len(results['ids']) > 0, 'No documents in collection'

        # Verify emotional metadata is present on each chunk
        for meta in results['metadatas']:
            assert 'valence' in meta, f'valence missing from metadata: {meta}'
            assert 'arousal' in meta, f'arousal missing from metadata: {meta}'
            assert 'curiosity' in meta, f'curiosity missing from metadata: {meta}'
            assert meta['valence'] == 0.85, f'Expected valence=0.85, got {meta["valence"]}'
            assert meta['arousal'] == 0.7, f'Expected arousal=0.7, got {meta["arousal"]}'
            assert meta['curiosity'] == 0.9, f'Expected curiosity=0.9, got {meta["curiosity"]}'


@pytest.mark.integration
class TestIndexWithoutEmotion:
    """Index memories without amygdala state -> verify chunks still created."""

    def test_index_without_emotion(
        self,
        tmp_path: Path,
        inmemory_chromadb: chromadb.ClientAPI,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """No amygdala state file -> index -> verify chunks created with no emotion metadata."""
        memory_dir = tmp_path / 'memories'
        brain_state_dir = tmp_path / 'brain-state'
        # Intentionally do NOT create amygdala_state.json

        _create_memory_file(
            memory_dir, 'journal', 'neutral_entry.md',
            '# Quiet Day\n\nNothing much happened. Just coding.\n',
        )

        collection_name = 'test_no_emotion_memories'
        stats = _index_memories_with_patches(
            memory_dir, brain_state_dir, inmemory_chromadb, fake_embedder,
            collection_name=collection_name,
        )

        assert stats.get('journal', 0) > 0, f'No journal chunks indexed: {stats}'

        collection = inmemory_chromadb.get_collection(name=collection_name, embedding_function=fake_embedder)
        results = collection.get(include=['metadatas', 'documents'])

        assert len(results['ids']) > 0, 'No documents in collection'

        # Verify structural metadata is present but emotional metadata is absent
        for meta in results['metadatas']:
            assert 'source_file' in meta, 'source_file missing from metadata'
            assert 'collection_name' in meta, 'collection_name missing from metadata'
            # Emotional keys should NOT be present when no amygdala state exists
            assert 'valence' not in meta, f'Unexpected valence in metadata without emotion: {meta}'
            assert 'arousal' not in meta, f'Unexpected arousal in metadata without emotion: {meta}'


@pytest.mark.integration
class TestSearchByEmotion:
    """Index memories with different emotional states -> search with where_filter on arousal."""

    def test_search_by_emotion(
        self,
        tmp_path: Path,
        inmemory_chromadb: chromadb.ClientAPI,
        fake_embedder: FakeEmbedder,
    ) -> None:
        """Index with different arousal levels -> filter by arousal -> verify filtering works."""
        collection_name = 'test_emotion_filter'

        # Manually create a collection and insert documents with different arousal levels
        collection = inmemory_chromadb.get_or_create_collection(
            name=collection_name, embedding_function=fake_embedder,
        )

        # Insert high-arousal memory
        collection.upsert(
            ids=['high_arousal_1'],
            documents=['An incredibly exciting discovery about quantum computing!'],
            metadatas=[{
                'source_file': 'journal/exciting.md',
                'collection_name': 'journal',
                'section_title': 'Exciting',
                'chunk_index': 0,
                'mtime': 1000.0,
                'valence': 0.9,
                'arousal': 0.95,
                'curiosity': 0.8,
            }],
        )

        # Insert low-arousal memory
        collection.upsert(
            ids=['low_arousal_1'],
            documents=['A quiet afternoon reading about trees and soil composition.'],
            metadatas=[{
                'source_file': 'journal/quiet.md',
                'collection_name': 'journal',
                'section_title': 'Quiet',
                'chunk_index': 0,
                'mtime': 1001.0,
                'valence': 0.5,
                'arousal': 0.2,
                'curiosity': 0.3,
            }],
        )

        # Insert medium-arousal memory
        collection.upsert(
            ids=['mid_arousal_1'],
            documents=['Working through a moderately interesting coding challenge.'],
            metadatas=[{
                'source_file': 'journal/medium.md',
                'collection_name': 'journal',
                'section_title': 'Medium',
                'chunk_index': 0,
                'mtime': 1002.0,
                'valence': 0.6,
                'arousal': 0.5,
                'curiosity': 0.6,
            }],
        )

        # Search with where_filter for high arousal (> 0.8)
        from apps.kb.indexer import search_collection

        with (
            patch('apps.kb.indexer.get_chroma_client', return_value=inmemory_chromadb),
            patch('apps.kb.indexer.get_embedding_function', return_value=fake_embedder),
        ):
            high_arousal_results = search_collection(
                collection_name,
                query='exciting discovery',
                n_results=5,
                where_filter={'arousal': {'$gt': 0.8}},
            )

        # Only the high-arousal memory should match the filter
        assert len(high_arousal_results) == 1, (
            f'Expected 1 high-arousal result, got {len(high_arousal_results)}: {high_arousal_results}'
        )
        assert 'quantum computing' in high_arousal_results[0]['text']

        # Search with where_filter for low arousal (< 0.3)
        with (
            patch('apps.kb.indexer.get_chroma_client', return_value=inmemory_chromadb),
            patch('apps.kb.indexer.get_embedding_function', return_value=fake_embedder),
        ):
            low_arousal_results = search_collection(
                collection_name,
                query='quiet reading',
                n_results=5,
                where_filter={'arousal': {'$lt': 0.3}},
            )

        assert len(low_arousal_results) == 1, (
            f'Expected 1 low-arousal result, got {len(low_arousal_results)}: {low_arousal_results}'
        )
        assert 'trees and soil' in low_arousal_results[0]['text']

        # Search without filter should return all 3
        with (
            patch('apps.kb.indexer.get_chroma_client', return_value=inmemory_chromadb),
            patch('apps.kb.indexer.get_embedding_function', return_value=fake_embedder),
        ):
            all_results = search_collection(
                collection_name,
                query='memory',
                n_results=10,
            )

        assert len(all_results) == 3, f'Expected 3 total results, got {len(all_results)}'
