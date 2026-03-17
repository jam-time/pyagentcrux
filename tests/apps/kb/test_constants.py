"""Tests for apps.kb.constants -- collection names, embedding config, chunking params."""
from __future__ import annotations

import pytest

from apps.kb import constants


class TestConstants:
    """Verify KB constants are well-formed and consistent."""

    def test_embedding_model_is_string(self) -> None:
        assert isinstance(constants.EMBEDDING_MODEL, str)
        assert len(constants.EMBEDDING_MODEL) > 0

    def test_chunk_sizes_are_positive(self) -> None:
        assert constants.MAX_CHUNK_SIZE > 0
        assert constants.CHUNK_OVERLAP > 0
        assert constants.CHUNK_OVERLAP < constants.MAX_CHUNK_SIZE

    def test_collection_names_contain_prefix(self) -> None:
        """Collection names should start with the settings prefix."""
        assert constants.MEMORIES_COLLECTION.endswith('_memories')
        assert constants.CONVERSATION_EDUS_COLLECTION.endswith('_conversation_edus')
        assert constants.CONVERSATION_SUMMARIES_COLLECTION.endswith('_conversation_summaries')

    def test_project_collection_prefix(self) -> None:
        assert constants.PROJECT_COLLECTION_PREFIX == 'project_'

    def test_memory_dirs_is_nonempty_list(self) -> None:
        assert isinstance(constants.MEMORY_DIRS, list)
        assert len(constants.MEMORY_DIRS) > 0
        for d in constants.MEMORY_DIRS:
            assert isinstance(d, str)

    def test_skip_dirs_is_set(self) -> None:
        assert isinstance(constants.SKIP_DIRS, set)
        assert '__pycache__' in constants.SKIP_DIRS
        assert '.git' in constants.SKIP_DIRS

    def test_code_extensions_are_dotted(self) -> None:
        for ext in constants.CODE_EXTENSIONS:
            assert ext.startswith('.')

    def test_markdown_extensions_are_dotted(self) -> None:
        for ext in constants.MARKDOWN_EXTENSIONS:
            assert ext.startswith('.')

    def test_exports_match_module_attrs(self) -> None:
        for name in constants.__all__:
            assert hasattr(constants, name), f'{name} in __all__ but not in module'
