"""Tests for text chunking -- validates apps.kb.chunker used by apps.memory."""
from __future__ import annotations

import pytest

from apps.kb.chunker import Chunk, chunk_code, chunk_markdown, chunk_text
from apps.kb.constants import MAX_CHUNK_SIZE


# ---------------------------------------------------------------------------
# chunk_markdown
# ---------------------------------------------------------------------------


class TestChunkMarkdown:
    """Tests for markdown-aware chunking."""

    def test_single_section(self) -> None:
        content = '## Section One\n\nSome text here.'
        result = chunk_markdown(content)
        assert len(result) == 1
        assert result[0].section_title == 'Section One'

    def test_multiple_sections(self) -> None:
        content = '## First\n\nContent 1.\n\n## Second\n\nContent 2.'
        result = chunk_markdown(content)
        assert len(result) == 2
        assert result[0].section_title == 'First'
        assert result[1].section_title == 'Second'

    def test_horizontal_rule_splits(self) -> None:
        content = 'Part one.\n\n---\n\nPart two.'
        result = chunk_markdown(content)
        assert len(result) >= 2

    def test_no_headings_single_chunk(self) -> None:
        content = 'Just plain text without headings.'
        result = chunk_markdown(content)
        assert len(result) == 1
        assert result[0].section_title == 'untitled'

    def test_empty_content(self) -> None:
        assert chunk_markdown('') == []
        assert chunk_markdown('   ') == []

    def test_oversized_section_split(self) -> None:
        content = '## Big Section\n\n' + 'x' * (MAX_CHUNK_SIZE * 2)
        result = chunk_markdown(content)
        assert len(result) >= 2
        for chunk in result:
            assert len(chunk.text) <= MAX_CHUNK_SIZE

    def test_chunk_indices_sequential(self) -> None:
        content = '## A\n\nText.\n\n## B\n\nMore.\n\n## C\n\nEven more.'
        result = chunk_markdown(content)
        for i, chunk in enumerate(result):
            assert chunk.chunk_index == i


# ---------------------------------------------------------------------------
# chunk_code
# ---------------------------------------------------------------------------


class TestChunkCode:
    """Tests for code-aware chunking."""

    def test_python_functions(self) -> None:
        content = 'def foo():\n    pass\n\ndef bar():\n    pass\n'
        result = chunk_code(content)
        assert len(result) == 2
        assert result[0].section_title == 'foo'
        assert result[1].section_title == 'bar'

    def test_python_async_def(self) -> None:
        content = 'async def fetch():\n    pass\n'
        result = chunk_code(content)
        assert len(result) == 1
        assert result[0].section_title == 'fetch'

    def test_python_class(self) -> None:
        content = 'class MyClass:\n    pass\n'
        result = chunk_code(content)
        assert len(result) == 1
        assert result[0].section_title == 'MyClass'

    def test_js_function(self) -> None:
        content = 'function greet() {\n  return "hi";\n}\n'
        result = chunk_code(content)
        assert len(result) == 1
        assert result[0].section_title == 'greet'

    def test_js_export_const(self) -> None:
        content = 'export const myConst = 42;\n'
        result = chunk_code(content)
        assert len(result) == 1
        assert result[0].section_title == 'myConst'

    def test_no_definitions_falls_back_to_text_chunking(self) -> None:
        content = '# just a comment\nsome random text\nmore text'
        result = chunk_code(content)
        assert len(result) >= 1
        # Falls back to chunk_text which uses 'text' as section_title
        assert result[0].section_title in ('text', 'unknown')

    def test_empty_content(self) -> None:
        assert chunk_code('') == []


# ---------------------------------------------------------------------------
# chunk_text
# ---------------------------------------------------------------------------


class TestChunkText:
    """Tests for generic text chunking."""

    def test_short_text_single_chunk(self) -> None:
        result = chunk_text('Hello, world!')
        assert len(result) == 1
        assert result[0].section_title == 'text'
        assert result[0].chunk_index == 0

    def test_long_text_splits(self) -> None:
        text = 'word ' * (MAX_CHUNK_SIZE // 2)
        result = chunk_text(text.strip())
        assert len(result) >= 2
        for chunk in result:
            assert len(chunk.text) <= MAX_CHUNK_SIZE

    def test_empty_content(self) -> None:
        # chunk_text strips then splits; whitespace-only -> single empty-ish chunk
        result = chunk_text('')
        assert len(result) <= 1

    def test_whitespace_only(self) -> None:
        result = chunk_text('   ')
        assert len(result) <= 1


# ---------------------------------------------------------------------------
# Chunk dataclass
# ---------------------------------------------------------------------------


class TestChunk:
    """Tests for the Chunk dataclass."""

    def test_slots(self) -> None:
        assert hasattr(Chunk, '__slots__')

    def test_fields(self) -> None:
        c = Chunk(text='hello', section_title='title', chunk_index=0)
        assert c.text == 'hello'
        assert c.section_title == 'title'
        assert c.chunk_index == 0
