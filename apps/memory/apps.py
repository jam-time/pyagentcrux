"""Memory app configuration.

ChromaDB backend is lazy-initialized — no connection is made at Django startup.
The backend singleton is created on first access via chromadb_backend.get_backend().
"""
from django.apps import AppConfig


class MemoryConfig(AppConfig):
    """Vector-backed memory storage and retrieval."""

    default_auto_field = 'django.db.models.BigAutoField'
    name = 'apps.memory'
    verbose_name = 'Memory'
