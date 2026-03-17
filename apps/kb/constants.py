"""Knowledge base constants — collection names, embedding config, chunking params.

Collection names are derived from KB_COLLECTION_PREFIX in Django settings,
which itself comes from the agent config file. No agent-specific values
are hardcoded here.
"""

from django.conf import settings

__all__ = [
    'EMBEDDING_MODEL',
    'MAX_CHUNK_SIZE',
    'CHUNK_OVERLAP',
    'MEMORIES_COLLECTION',
    'CONVERSATION_EDUS_COLLECTION',
    'CONVERSATION_SUMMARIES_COLLECTION',
    'PROJECT_COLLECTION_PREFIX',
    'MEMORY_DIRS',
    'SKIP_DIRS',
    'CODE_EXTENSIONS',
    'MARKDOWN_EXTENSIONS',
]

# Embedding
EMBEDDING_MODEL: str = 'all-MiniLM-L6-v2'

# Chunking
MAX_CHUNK_SIZE: int = 4000
CHUNK_OVERLAP: int = 200

# ChromaDB collection names — derived from agent config
_prefix: str = getattr(settings, 'KB_COLLECTION_PREFIX', 'agent')
MEMORIES_COLLECTION: str = f'{_prefix}_memories'
CONVERSATION_EDUS_COLLECTION: str = f'{_prefix}_conversation_edus'
CONVERSATION_SUMMARIES_COLLECTION: str = f'{_prefix}_conversation_summaries'
PROJECT_COLLECTION_PREFIX: str = 'project_'

# Memory directory names under PYAGENTCRUX_MEMORY_DIR
MEMORY_DIRS: list[str] = [
    'journal', 'moments', 'observations', 'preferences', 'emotions', 'hobbies', 'learning', 'dreams',
]

# File discovery
SKIP_DIRS: set[str] = {
    'node_modules', '__pycache__', '.git', 'venv', '.venv', 'env',
    '.env', '.tox', '.mypy_cache', '.pytest_cache', '.ruff_cache',
    'dist', 'build', '.eggs', '*.egg-info', 'site-packages',
}

CODE_EXTENSIONS: set[str] = {'.py', '.ts', '.js', '.tsx', '.jsx'}
MARKDOWN_EXTENSIONS: set[str] = {'.md', '.mdx'}
