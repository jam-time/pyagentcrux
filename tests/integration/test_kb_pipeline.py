"""Integration tests for the KB pipeline: chunking → indexing → search.

Uses real ChromaDB (in-memory client), real chunker, real indexer logic.
Only the embedding model is mocked (fake_embedder fixture).
"""
from __future__ import annotations

import textwrap

import pytest

from apps.kb.chunker import chunk_markdown
from apps.kb.constants import MAX_CHUNK_SIZE, CHUNK_OVERLAP
from apps.kb.conversation_memory import ConversationMemory


pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _index_file(
    client,
    embedding_fn,
    collection_name: str,
    file_path: str,
    content: str,
) -> int:
    """Index a single file's content into a named ChromaDB collection.

    Mirrors the core loop inside ``indexer.index_project_files`` but accepts
    an explicit client/embedding_fn so we can inject test fixtures.

    Returns:
        Number of chunks indexed.
    """
    from apps.kb.chunker import chunk_markdown as _chunk_md

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
    )

    chunks = _chunk_md(content)
    if not chunks:
        return 0

    ids = [f'{file_path}#{c.chunk_index}' for c in chunks]
    docs = [c.text for c in chunks]
    metas = [
        {
            'source_file': file_path,
            'collection_name': collection_name,
            'section_title': c.section_title,
            'chunk_index': c.chunk_index,
        }
        for c in chunks
    ]

    collection.upsert(ids=ids, documents=docs, metadatas=metas)
    return len(chunks)


def _search(client, embedding_fn, collection_name: str, query: str, n: int = 5, where: dict | None = None):
    """Search a collection, returning list of result dicts."""
    try:
        collection = client.get_collection(name=collection_name, embedding_function=embedding_fn)
    except Exception:
        return []

    if collection.count() == 0:
        return []

    actual_n = min(n, collection.count())
    query_args: dict = {'query_texts': [query], 'n_results': actual_n}
    if where:
        query_args['where'] = where

    results = collection.query(**query_args)
    output: list[dict] = []
    if results['documents'] and results['metadatas'] and results['distances']:
        for doc, meta, dist in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0],
        ):
            output.append({
                'text': doc,
                'source_file': meta.get('source_file', 'unknown'),
                'section_title': meta.get('section_title', ''),
                'collection_name': meta.get('collection_name', ''),
                'score': round(1.0 - dist, 4),
            })
    return output


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestKBPipeline:
    """Full pipeline: create file → chunk → index → search → verify."""

    def test_index_markdown_file_and_search(self, inmemory_chromadb, fake_embedder, tmp_path) -> None:
        """Create a temp .md file, index through full pipeline, search, verify retrievable."""
        md_content = textwrap.dedent("""\
            ## Getting Started

            This guide explains how to install and configure the agent runtime.
            Follow the steps below to get up and running quickly.

            ## Configuration

            Edit the agent_config.yaml file to set your preferred models and paths.
            The config file supports hot-reloading on change.
        """)

        md_file = tmp_path / 'guide.md'
        md_file.write_text(md_content, encoding='utf-8')

        count = _index_file(inmemory_chromadb, fake_embedder, 'test_docs', str(md_file), md_content)
        assert count == 2, f'Expected 2 chunks (two ## sections), got {count}'

        results = _search(inmemory_chromadb, fake_embedder, 'test_docs', 'install agent runtime')
        assert len(results) > 0, 'Search returned no results'
        assert any('install' in r['text'].lower() or 'configure' in r['text'].lower() for r in results)

    def test_index_multiple_files_with_metadata(self, inmemory_chromadb, fake_embedder, tmp_path) -> None:
        """Index files into different collections, verify filtered search works."""
        notes_content = textwrap.dedent("""\
            ## Project Notes

            The dashboard uses WebSocket connections for real-time updates.
            Each client subscribes to a stimulus feed on connect.
        """)

        guide_content = textwrap.dedent("""\
            ## Deployment Guide

            Deploy the application using Docker Compose.
            The compose file includes Redis, PostgreSQL, and the agent service.
        """)

        _index_file(inmemory_chromadb, fake_embedder, 'notes_collection', str(tmp_path / 'notes.md'), notes_content)
        _index_file(inmemory_chromadb, fake_embedder, 'guides_collection', str(tmp_path / 'guide.md'), guide_content)

        notes_results = _search(inmemory_chromadb, fake_embedder, 'notes_collection', 'WebSocket real-time')
        assert len(notes_results) > 0
        assert all(r['collection_name'] == 'notes_collection' for r in notes_results)

        guides_results = _search(inmemory_chromadb, fake_embedder, 'guides_collection', 'Docker deploy')
        assert len(guides_results) > 0
        assert all(r['collection_name'] == 'guides_collection' for r in guides_results)

        # Cross-collection isolation: searching notes should not return guide content
        notes_texts = ' '.join(r['text'] for r in notes_results)
        assert 'Docker Compose' not in notes_texts

    def test_chunk_size_boundaries(self, inmemory_chromadb, fake_embedder) -> None:
        """Index a large file, verify chunks respect size limits and overlap."""
        # Build content that exceeds MAX_CHUNK_SIZE with clear section breaks
        sections = []
        for i in range(15):
            section_body = f'Detail paragraph {i}. ' + ('Lorem ipsum dolor sit amet. ' * 40)
            sections.append(f'## Section {i}\n\n{section_body}')
        large_content = '\n\n'.join(sections)

        assert len(large_content) > MAX_CHUNK_SIZE, 'Test content must exceed MAX_CHUNK_SIZE'

        chunks = chunk_markdown(large_content)
        assert len(chunks) >= 2, f'Expected multiple chunks, got {len(chunks)}'

        for chunk in chunks:
            assert len(chunk.text) <= MAX_CHUNK_SIZE, (
                f'Chunk {chunk.chunk_index} exceeds MAX_CHUNK_SIZE: {len(chunk.text)} > {MAX_CHUNK_SIZE}'
            )

        # Verify sequential chunk indices
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

        # Index and verify all chunks are searchable
        collection = inmemory_chromadb.get_or_create_collection(
            name='large_doc', embedding_function=fake_embedder,
        )
        ids = [f'large#{c.chunk_index}' for c in chunks]
        docs = [c.text for c in chunks]
        metas = [{'chunk_index': c.chunk_index, 'section_title': c.section_title} for c in chunks]
        collection.upsert(ids=ids, documents=docs, metadatas=metas)

        assert collection.count() == len(chunks)

    def test_conversation_memory_write_and_search(self, inmemory_chromadb, fake_embedder) -> None:
        """Write a conversation session, search, verify retrieval."""
        cm = ConversationMemory(client=inmemory_chromadb, embedding_fn=fake_embedder)

        session_text = textwrap.dedent("""\
            Operator: Can you help me debug the WebSocket connection dropping?
            Agent: Sure! Let me check the heartbeat configuration.
            Operator: It seems like the keepalive interval is too long.
            Agent: I found it — the default is 60 seconds but the proxy timeout is 30.
            Operator: That explains the drops. Let's set it to 15 seconds.
            Agent: Done. I've updated the config and restarted the service.
        """)

        result = cm.ingest_session(
            session_text=session_text,
            session_id='test_session_001',
            session_type='interactive',
        )

        assert result['session_id'] == 'test_session_001'
        assert result['edu_count'] > 0, 'Expected at least one EDU from fallback extraction'
        assert result['summary_stored'] is True
        # API won't be available in tests, so fallback is expected
        assert result['method'] == 'fallback'

        search_result = cm.search(query='WebSocket connection dropping', n_results=5)
        assert 'results' in search_result
        assert len(search_result['results']) > 0, 'Search should find conversation content'

        # Verify the results contain relevant content
        all_text = ' '.join(r['text'] for r in search_result['results'])
        assert any(
            keyword in all_text.lower()
            for keyword in ['websocket', 'heartbeat', 'keepalive', 'connection']
        ), f'Expected conversation keywords in results, got: {all_text[:200]}'

    def test_reindex_updates_existing(self, inmemory_chromadb, fake_embedder, tmp_path) -> None:
        """Index a file, modify it, reindex, verify search returns updated content."""
        original_content = textwrap.dedent("""\
            ## Database Setup

            Use PostgreSQL 15 for the primary datastore.
            Run migrations with manage.py migrate.
        """)

        file_path = str(tmp_path / 'setup.md')
        collection_name = 'reindex_test'

        # First index
        count1 = _index_file(inmemory_chromadb, fake_embedder, collection_name, file_path, original_content)
        assert count1 > 0

        results_v1 = _search(inmemory_chromadb, fake_embedder, collection_name, 'database setup')
        assert len(results_v1) > 0
        v1_text = ' '.join(r['text'] for r in results_v1)
        assert 'PostgreSQL 15' in v1_text

        # Update content — change database version
        updated_content = textwrap.dedent("""\
            ## Database Setup

            Use PostgreSQL 16 with pgvector extension for the primary datastore.
            Run migrations with manage.py migrate after installing pgvector.
        """)

        # Reindex with same file_path — upsert should replace
        count2 = _index_file(inmemory_chromadb, fake_embedder, collection_name, file_path, updated_content)
        assert count2 > 0

        results_v2 = _search(inmemory_chromadb, fake_embedder, collection_name, 'database setup')
        assert len(results_v2) > 0
        v2_text = ' '.join(r['text'] for r in results_v2)
        assert 'PostgreSQL 16' in v2_text, f'Expected updated content, got: {v2_text[:200]}'
        assert 'pgvector' in v2_text, f'Expected pgvector in updated content, got: {v2_text[:200]}'
