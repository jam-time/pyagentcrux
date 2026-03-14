"""Protocol interfaces for brain app OS/network/hardware boundaries.

Abstracts external dependencies (Hubitat API, ChromaDB) so that
region business logic can be tested with lightweight fakes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

__all__ = [
    'HubitatPoller',
    'MemoryResult',
    'MemoryStore',
]


@runtime_checkable
class HubitatPoller(Protocol):
    """Polls Hubitat smart home devices for current state."""

    def poll_devices(self) -> list[dict]:
        """Fetch all device states from the Hubitat hub.

        Returns:
            List of device dicts as returned by the Hubitat API.
        """
        ...


@dataclass(slots=True)
class MemoryResult:
    """A single memory search result with relevance score."""

    text: str
    score: float


@runtime_checkable
class MemoryStore(Protocol):
    """Queries a vector memory store (e.g. ChromaDB) for relevant memories."""

    def query(self, text: str, n: int = 3) -> list[MemoryResult]:
        """Search for memories relevant to the given text.

        Args:
            text: The query string.
            n: Maximum number of results to return.

        Returns:
            List of MemoryResult ordered by relevance.
        """
        ...

    def count(self) -> int:
        """Return the total number of stored memories.

        Returns:
            Count of indexed memory chunks.
        """
        ...
