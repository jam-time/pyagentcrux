"""Memory models — metadata for ChromaDB-backed knowledge storage."""
from django.db import models

from apps.core.models import TimestampedModel


class Collection(TimestampedModel):
    """A named collection of memories (mirrors a ChromaDB collection)."""

    name = models.CharField(max_length=100, unique=True)
    description = models.TextField(blank=True)
    embedding_model = models.CharField(max_length=200, default='all-MiniLM-L6-v2')
    chunk_count = models.PositiveIntegerField(default=0)

    def __str__(self) -> str:
        return self.name


class Memory(TimestampedModel):
    """A document or knowledge entry within a collection."""

    collection = models.ForeignKey(Collection, on_delete=models.CASCADE, related_name='memories')
    category = models.CharField(max_length=50, db_index=True)
    title = models.CharField(max_length=300, blank=True)
    content = models.TextField()
    source_file = models.CharField(max_length=500, blank=True)
    file_mtime = models.FloatField(default=0)

    class Meta:
        verbose_name_plural = 'memories'

    def __str__(self) -> str:
        return self.title or f'{self.category} ({self.id})'


class Chunk(TimestampedModel):
    """Metadata for an embedded chunk. Actual embeddings live in ChromaDB."""

    memory = models.ForeignKey(Memory, on_delete=models.CASCADE, related_name='chunks')
    collection = models.ForeignKey(Collection, on_delete=models.CASCADE, related_name='chunks')
    text = models.TextField()
    section_title = models.CharField(max_length=300, blank=True)
    chunk_index = models.PositiveIntegerField(default=0)
    # Embeddings stored in ChromaDB, not in Django DB
    chromadb_id = models.CharField(max_length=200, blank=True, db_index=True)

    def __str__(self) -> str:
        return f'{self.section_title or "chunk"} #{self.chunk_index}'
