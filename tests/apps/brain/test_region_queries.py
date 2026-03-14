"""Tests for apps.brain.region_queries — async DB query helpers."""
from __future__ import annotations

import time
from datetime import datetime, timezone

import pytest
from asgiref.sync import sync_to_async

from apps.brain.region_queries import get_console_recency_seconds, get_hours_since_last_session


@pytest.mark.django_db(transaction=True)
class TestGetHoursSinceLastSession:
    """Tests for get_hours_since_last_session — pulse session recency."""

    @pytest.mark.asyncio
    async def test_with_pulse_state_record(self) -> None:
        """Returns hours since last_session_end when a PulseState exists."""
        from apps.pulse.models import PulseState

        two_hours_ago = datetime.fromtimestamp(time.time() - 7200, tz=timezone.utc)
        await sync_to_async(PulseState.objects.create)(last_session_end=two_hours_ago)

        result = await get_hours_since_last_session()
        assert result is not None
        assert result == pytest.approx(2.0, abs=0.05)

    @pytest.mark.asyncio
    async def test_without_pulse_state_record(self) -> None:
        """Returns None when no PulseState exists."""
        result = await get_hours_since_last_session()
        assert result is None

    @pytest.mark.asyncio
    async def test_with_none_last_session_end(self) -> None:
        """Returns None when PulseState exists but last_session_end is None."""
        from apps.pulse.models import PulseState

        await sync_to_async(PulseState.objects.create)(last_session_end=None)

        result = await get_hours_since_last_session()
        assert result is None


@pytest.mark.django_db(transaction=True)
class TestGetConsoleRecencySeconds:
    """Tests for get_console_recency_seconds — console activity recency."""

    @pytest.mark.asyncio
    async def test_with_console_state_record(self) -> None:
        """Returns seconds since last_activity when a ConsoleState exists."""
        from apps.pulse.models import ConsoleState

        thirty_seconds_ago = datetime.fromtimestamp(time.time() - 30, tz=timezone.utc)
        await sync_to_async(ConsoleState.objects.create)(last_activity=thirty_seconds_ago)

        result = await get_console_recency_seconds()
        assert result is not None
        assert result == pytest.approx(30.0, abs=1.0)

    @pytest.mark.asyncio
    async def test_without_console_state_record(self) -> None:
        """Returns None when no ConsoleState exists."""
        result = await get_console_recency_seconds()
        assert result is None

    # NOTE: ConsoleState.last_activity is NOT NULL at the DB level, so the
    # defensive `if not state.last_activity` branch in get_console_recency_seconds
    # is unreachable with the current schema. No test for that path.
