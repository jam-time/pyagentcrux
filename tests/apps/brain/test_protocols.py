"""Tests for apps.brain.protocols — protocol interfaces and data containers."""
from __future__ import annotations

from apps.brain.protocols import HubitatPoller, MemoryResult, MemoryStore


class TestMemoryResult:
    """Tests for the MemoryResult dataclass."""

    def test_fields(self) -> None:
        """MemoryResult has text and score fields."""
        result = MemoryResult(text='remembered something', score=0.95)
        assert result.text == 'remembered something'
        assert result.score == 0.95

    def test_slots(self) -> None:
        """MemoryResult uses __slots__ for memory efficiency."""
        assert hasattr(MemoryResult, '__slots__')


class TestMemoryStoreProtocol:
    """Tests for the MemoryStore protocol — structural subtyping."""

    def test_compliant_class_is_instance(self) -> None:
        """A class implementing query() and count() satisfies MemoryStore."""

        class _FakeStore:
            def query(self, text: str, n: int = 3) -> list[MemoryResult]:
                return []

            def count(self) -> int:
                return 0

        assert isinstance(_FakeStore(), MemoryStore)

    def test_hippocampus_default_store_is_compliant(self) -> None:
        """The real _DefaultMemoryStore from hippocampus satisfies MemoryStore."""
        from unittest.mock import MagicMock

        from regions.hippocampus import _DefaultMemoryStore

        fake_collection = MagicMock()
        store = _DefaultMemoryStore(fake_collection)
        assert isinstance(store, MemoryStore)

    def test_non_compliant_class_is_not_instance(self) -> None:
        """A class missing required methods does not satisfy MemoryStore."""

        class _Incomplete:
            def query(self, text: str) -> list:
                return []
            # missing count()

        assert not isinstance(_Incomplete(), MemoryStore)


class TestHubitatPollerProtocol:
    """Tests for the HubitatPoller protocol."""

    def test_runtime_checkable(self) -> None:
        """HubitatPoller is runtime-checkable."""

        class _FakePoller:
            def poll_devices(self) -> list[dict]:
                return []

        assert isinstance(_FakePoller(), HubitatPoller)

    def test_non_compliant_rejected(self) -> None:
        """An object without poll_devices is not a HubitatPoller."""
        assert not isinstance(object(), HubitatPoller)
