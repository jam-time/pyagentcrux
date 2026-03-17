"""Shared parsing utilities for brain regions."""
from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def parse_json_response(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from an LLM response.

    Handles markdown fences, preamble text, trailing commentary, and nested
    objects/arrays. Uses brace-depth counting to find the outermost ``{...}``
    block, respecting JSON string literals so that braces inside quoted strings
    are ignored.

    Returns None on any parse failure.
    """
    stripped = text.strip()

    # Find the first '{' and walk forward counting brace depth.
    start = stripped.find('{')
    if start == -1:
        try:
            return json.loads(stripped)
        except (json.JSONDecodeError, ValueError, TypeError):
            return None

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(stripped)):
        ch = stripped[i]
        if escape:
            escape = False
            continue
        if ch == '\\' and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                candidate = stripped[start:i + 1]
                try:
                    return json.loads(candidate)
                except (json.JSONDecodeError, ValueError, TypeError):
                    return None

    # Unbalanced braces — fall through
    try:
        return json.loads(stripped)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def coerce_float(val: Any, default: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Safely coerce a value to float, clamped to [lo, hi]."""
    try:
        return max(lo, min(hi, float(val)))
    except (ValueError, TypeError):
        return default


def jaccard_word_similarity(a: str, b: str) -> float:
    """Jaccard similarity between two strings by word set."""
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)
