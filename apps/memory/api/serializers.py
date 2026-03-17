"""DRF serializers for memory models and search results."""
from __future__ import annotations

from rest_framework import serializers

from apps.memory.models import Chunk, Collection, Memory

__all__ = [
    'ChunkSerializer',
    'CollectionSerializer',
    'IndexRequestSerializer',
    'MemorySerializer',
    'SearchResultSerializer',
]


class CollectionSerializer(serializers.ModelSerializer):
    """Serializer for memory collections."""

    class Meta:
        model = Collection
        fields = ['id', 'name', 'description', 'embedding_model', 'chunk_count', 'created_at', 'updated_at']
        read_only_fields = fields


class MemorySerializer(serializers.ModelSerializer):
    """Serializer for memory entries."""

    class Meta:
        model = Memory
        fields = ['id', 'collection', 'category', 'title', 'source_file', 'file_mtime', 'created_at', 'updated_at']
        read_only_fields = fields


class ChunkSerializer(serializers.ModelSerializer):
    """Serializer for memory chunks."""

    class Meta:
        model = Chunk
        fields = ['id', 'memory', 'section_title', 'chunk_index', 'chromadb_id', 'created_at', 'updated_at']
        read_only_fields = fields


class SearchResultSerializer(serializers.Serializer):
    """Serializer for semantic search results."""

    text = serializers.CharField()
    distance = serializers.FloatField()
    score = serializers.FloatField()
    section_title = serializers.CharField(allow_blank=True, default='')
    source_file = serializers.CharField(allow_blank=True, default='')
    category = serializers.CharField(allow_blank=True, default='')
    collection_name = serializers.CharField()
    memory_id = serializers.IntegerField(required=False)
    chunk_id = serializers.IntegerField(required=False)
    title = serializers.CharField(required=False)


class IndexRequestSerializer(serializers.Serializer):
    """Serializer for reindex requests."""

    collection = serializers.CharField(
        required=False, help_text='Collection name to reindex. If omitted, reindexes all.',
    )
