"""Memory admin — rich admin views for collections, memories, and chunks."""
from django.contrib import admin

from apps.memory.models import Chunk, Collection, Memory


@admin.register(Collection)
class CollectionAdmin(admin.ModelAdmin):
    """Admin for Collection with chunk counts and model info."""

    list_display = ('name', 'chunk_count', 'embedding_model', 'created_at')
    search_fields = ('name', 'description')
    readonly_fields = ('created_at', 'updated_at', 'chunk_count')


@admin.register(Memory)
class MemoryAdmin(admin.ModelAdmin):
    """Admin for Memory with category filtering and search."""

    list_display = ('title', 'category', 'collection', 'source_file', 'created_at')
    list_filter = ('category', 'collection')
    search_fields = ('title', 'content', 'source_file')
    readonly_fields = ('created_at', 'updated_at', 'file_mtime')
    raw_id_fields = ('collection',)


@admin.register(Chunk)
class ChunkAdmin(admin.ModelAdmin):
    """Admin for Chunk with collection filtering and chromadb_id visibility."""

    list_display = ('section_title', 'chunk_index', 'memory', 'chromadb_id')
    list_filter = ('collection',)
    search_fields = ('text', 'section_title', 'chromadb_id')
    readonly_fields = ('created_at', 'updated_at')
    raw_id_fields = ('memory', 'collection')
