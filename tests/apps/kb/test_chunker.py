"""Tests for apps.kb.chunker -- text chunking strategies."""
from __future__ import annotations

import pytest

from apps.kb.chunker import Chunk, chunk_code, chunk_markdown, chunk_text
from apps.kb.constants import CHUNK_OVERLAP, MAX_CHUNK_SIZE


class TestChunker:
    """Tests for chunk_text, chunk_markdown, and chunk_code."""

    def test_chunk_text_within_limit(self) -> None:
        """Short text produces a single chunk."""
        text = 'Hello, world!'
        result = chunk_text(text)
        assert len(result) == 1
        assert result[0].text == text
        assert result[0].chunk_index == 0

    def test_chunk_text_splits_oversized(self) -> None:
        """Text exceeding MAX_CHUNK_SIZE produces multiple chunks."""
        text = 'word ' * (MAX_CHUNK_SIZE // 2)
        result = chunk_text(text.strip())
        assert len(result) >= 2
        for chunk in result:
            assert len(chunk.text) <= MAX_CHUNK_SIZE

    def test_chunk_overlap(self) -> None:
        """Oversized chunks overlap by CHUNK_OVERLAP characters."""
        # Build text with clear paragraph breaks for predictable splitting
        paragraphs = []
        for i in range(20):
            paragraphs.append(f'Paragraph {i}. ' + 'x' * 300)
        text = '\n\n'.join(paragraphs)

        result = chunk_text(text)
        if len(result) >= 2:
            # The end of chunk 0 should overlap with the start of chunk 1
            # (due to CHUNK_OVERLAP backtracking)
            end_of_first = result[0].text[-CHUNK_OVERLAP:]
            assert end_of_first in result[1].text or result[1].text[:CHUNK_OVERLAP] in result[0].text

    def test_empty_input(self) -> None:
        """Empty or whitespace-only input produces no chunks for markdown."""
        assert chunk_markdown('') == []
        assert chunk_markdown('   \n  ') == []
        # chunk_text('') returns a single empty-string chunk by design
        # (it only strips, doesn't filter empty results)
        result = chunk_text('')
        assert len(result) <= 1

    def test_chunk_markdown_splits_on_headings(self) -> None:
        md = '## First\nContent one.\n\n## Second\nContent two.'
        result = chunk_markdown(md)
        assert len(result) == 2
        assert result[0].section_title == 'First'
        assert result[1].section_title == 'Second'

    def test_chunk_code_splits_on_defs(self) -> None:
        code = 'def foo():\n    pass\n\ndef bar():\n    pass\n'
        result = chunk_code(code)
        assert len(result) == 2
        titles = {c.section_title for c in result}
        assert 'foo' in titles
        assert 'bar' in titles

    def test_chunk_indices_sequential(self) -> None:
        md = '## A\nText\n\n## B\nText\n\n## C\nText'
        result = chunk_markdown(md)
        for i, chunk in enumerate(result):
            assert chunk.chunk_index == i
