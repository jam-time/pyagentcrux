"""Text chunking strategies for markdown and code files."""

import logging
import re
from dataclasses import dataclass

from apps.kb.constants import CHUNK_OVERLAP, MAX_CHUNK_SIZE

__all__ = ['Chunk', 'chunk_markdown', 'chunk_code', 'chunk_text']

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Chunk:
    """A text chunk with metadata."""

    text: str
    section_title: str
    chunk_index: int


def chunk_markdown(content: str) -> list[Chunk]:
    """Split markdown content on ## headings or --- dividers."""
    pattern = re.compile(r'^(?=## |\-{3,})', re.MULTILINE)
    raw_sections = pattern.split(content)

    chunks: list[Chunk] = []
    for section in raw_sections:
        section = section.strip()
        if not section:
            continue
        title_match = re.match(r'^## (.+?)$', section, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else 'untitled'
        for sub in _split_oversized(section):
            chunks.append(Chunk(text=sub, section_title=title, chunk_index=len(chunks)))

    if not chunks and content.strip():
        for i, sub in enumerate(_split_oversized(content.strip())):
            chunks.append(Chunk(text=sub, section_title='untitled', chunk_index=i))

    return chunks


def chunk_code(content: str) -> list[Chunk]:
    """Split code content on top-level function/class definitions."""
    pattern = re.compile(
        r'^(?='
        r'(?:def |async def |class )'
        r'|(?:(?:export\s+)?(?:function|class|const|let|var)\s+)'
        r'|(?:(?:export\s+)?(?:async\s+)?function\s+)'
        r')',
        re.MULTILINE,
    )
    raw_sections = pattern.split(content)

    chunks: list[Chunk] = []
    for section in raw_sections:
        section = section.strip()
        if not section:
            continue
        symbol = _extract_symbol_name(section)
        for sub in _split_oversized(section):
            chunks.append(Chunk(text=sub, section_title=symbol, chunk_index=len(chunks)))

    if not chunks and content.strip():
        return chunk_text(content)

    return chunks


def chunk_text(content: str) -> list[Chunk]:
    """Generic text chunking by size with overlap."""
    chunks: list[Chunk] = []
    for i, sub in enumerate(_split_oversized(content.strip())):
        chunks.append(Chunk(text=sub, section_title='text', chunk_index=i))
    return chunks


def _extract_symbol_name(section: str) -> str:
    first_line = section.split('\n', 1)[0]
    m = re.match(r'(?:async\s+)?(?:def|class)\s+(\w+)', first_line)
    if m:
        return m.group(1)
    m = re.match(r'(?:export\s+)?(?:async\s+)?function\s+(\w+)', first_line)
    if m:
        return m.group(1)
    m = re.match(r'(?:export\s+)?class\s+(\w+)', first_line)
    if m:
        return m.group(1)
    m = re.match(r'(?:export\s+)?(?:const|let|var)\s+(\w+)', first_line)
    if m:
        return m.group(1)
    return 'unknown'


def _split_oversized(text: str) -> list[str]:
    if len(text) <= MAX_CHUNK_SIZE:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + MAX_CHUNK_SIZE
        if end >= len(text):
            chunks.append(text[start:])
            break
        break_at = text.rfind('\n\n', start, end)
        if break_at == -1 or break_at <= start:
            break_at = text.rfind('\n', start, end)
        if break_at == -1 or break_at <= start:
            break_at = end
        chunks.append(text[start:break_at])
        start = max(start + 1, break_at - CHUNK_OVERLAP)

    return chunks
