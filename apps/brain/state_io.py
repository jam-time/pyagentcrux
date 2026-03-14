"""Atomic JSON file write utility for brain state persistence.

Writes JSON data to disk via a temporary file and atomic rename,
preventing partial/corrupt reads if the process crashes mid-write.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

__all__ = ['save_json_atomic']

logger = logging.getLogger(__name__)


def save_json_atomic(path: Path, data: dict[str, Any], *, indent: int | None = None) -> None:
    """Write JSON to *path* atomically via tmp + rename.

    Args:
        path: Destination file path.
        data: JSON-serializable dict to write.
        indent: JSON indentation level (None for compact).

    Raises:
        OSError: If the write or rename fails (caller decides how to handle).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=indent), encoding='utf-8')
    tmp.replace(path)
