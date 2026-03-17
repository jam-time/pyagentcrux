"""Tests for apps.memory.models -- Collection, Memory, Chunk Django models."""
from __future__ import annotations

import pytest

from apps.memory.models import Chunk, Collection, Memory


@pytest.mark.django_db
class TestCollection:
    """Tests for the Collection model."""

    def test_create_and_str(self) -> None:
        col = Collection.objects.create(name='test_col', embedding_model='test-model')
        assert str(col) == 'test_col'
        assert col.chunk_count == 0

    def test_unique_name(self) -> None:
        Collection.objects.create(name='unique_col')
        with pytest.raises(Exception):
            Collection.objects.create(name='unique_col')

    def test_timestamps_populated(self) -> None:
        col = Collection.objects.create(name='ts_col')
        assert col.created_at is not None
        assert col.updated_at is not None


@pytest.mark.django_db
class TestMemory:
    """Tests for the Memory model."""

    def test_create_and_str_with_title(self) -> None:
        col = Collection.objects.create(name='mem_col')
        mem = Memory.objects.create(collection=col, category='journal', title='My Entry', content='Content.')
        assert str(mem) == 'My Entry'

    def test_str_without_title(self) -> None:
        col = Collection.objects.create(name='mem_col2')
        mem = Memory.objects.create(collection=col, category='observations', content='Some obs.')
        assert 'observations' in str(mem)

    def test_cascade_delete(self) -> None:
        col = Collection.objects.create(name='cascade_col')
        Memory.objects.create(collection=col, category='test', content='content')
        assert Memory.objects.filter(collection=col).count() == 1
        col.delete()
        assert Memory.objects.count() == 0


@pytest.mark.django_db
class TestChunk:
    """Tests for the Chunk model."""

    def test_create_and_str(self) -> None:
        col = Collection.objects.create(name='chunk_col')
        mem = Memory.objects.create(collection=col, category='test', content='text')
        chunk = Chunk.objects.create(
            memory=mem, collection=col, text='chunk text',
            section_title='intro', chunk_index=0, chromadb_id='abc-123',
        )
        assert 'intro' in str(chunk)
        assert '#0' in str(chunk)

    def test_str_without_title(self) -> None:
        col = Collection.objects.create(name='chunk_col2')
        mem = Memory.objects.create(collection=col, category='test', content='text')
        chunk = Chunk.objects.create(memory=mem, collection=col, text='text', chunk_index=5)
        assert 'chunk' in str(chunk)
        assert '#5' in str(chunk)

    def test_cascade_from_memory(self) -> None:
        col = Collection.objects.create(name='chunk_cascade')
        mem = Memory.objects.create(collection=col, category='test', content='text')
        Chunk.objects.create(memory=mem, collection=col, text='text', chunk_index=0)
        mem.delete()
        assert Chunk.objects.filter(collection=col).count() == 0
