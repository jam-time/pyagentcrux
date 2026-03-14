"""Tests for apps.pulse.services."""
from __future__ import annotations

from datetime import timedelta

import pytest
from django.utils import timezone

from apps.pulse.models import ConsoleState, Message, PulseState
from apps.pulse.services import (
    get_console_activity_status,
    get_latest_inbox_id,
    get_new_inbound_messages,
    get_pulse_status_summary,
)


class TestGetLatestInboxId:
    """Tests for get_latest_inbox_id."""

    @pytest.mark.django_db(transaction=True)
    async def test_returns_zero_when_no_messages(self) -> None:
        result = await get_latest_inbox_id()
        assert result == 0

    @pytest.mark.django_db(transaction=True)
    async def test_returns_latest_inbound_id(self) -> None:
        await Message.objects.acreate(direction='inbound', text='first')
        msg2 = await Message.objects.acreate(direction='inbound', text='second')

        result = await get_latest_inbox_id()
        assert result == msg2.id

    @pytest.mark.django_db(transaction=True)
    async def test_ignores_outbound_messages(self) -> None:
        inbound = await Message.objects.acreate(direction='inbound', text='inbound msg')
        await Message.objects.acreate(direction='outbound', text='outbound msg')

        result = await get_latest_inbox_id()
        assert result == inbound.id


class TestGetNewInboundMessages:
    """Tests for get_new_inbound_messages."""

    @pytest.mark.django_db(transaction=True)
    async def test_returns_empty_when_no_new(self) -> None:
        texts, latest_id = await get_new_inbound_messages(since_id=0)
        assert texts == []
        assert latest_id == 0

    @pytest.mark.django_db(transaction=True)
    async def test_returns_messages_after_since_id(self) -> None:
        msg1 = await Message.objects.acreate(direction='inbound', text='old')
        await Message.objects.acreate(direction='inbound', text='new one')
        msg3 = await Message.objects.acreate(direction='inbound', text='newest')

        texts, latest_id = await get_new_inbound_messages(since_id=msg1.id)
        assert texts == ['new one', 'newest']
        assert latest_id == msg3.id

    @pytest.mark.django_db(transaction=True)
    async def test_ignores_outbound(self) -> None:
        msg1 = await Message.objects.acreate(direction='inbound', text='inbound')
        await Message.objects.acreate(direction='outbound', text='outbound')

        texts, latest_id = await get_new_inbound_messages(since_id=0)
        assert texts == ['inbound']
        assert latest_id == msg1.id


class TestGetConsoleActivityStatus:
    """Tests for get_console_activity_status."""

    @pytest.mark.django_db(transaction=True)
    async def test_returns_none_when_no_state(self) -> None:
        result = await get_console_activity_status()
        assert result is None

    @pytest.mark.django_db(transaction=True)
    async def test_returns_active_when_recent(self) -> None:
        await ConsoleState.objects.acreate(
            last_activity=timezone.now(),
            is_active=True,
        )
        result = await get_console_activity_status()
        assert result == 'active'

    @pytest.mark.django_db(transaction=True)
    async def test_returns_recent_when_within_5_min(self) -> None:
        activity_time = timezone.now() - timedelta(seconds=120)
        await ConsoleState.objects.acreate(
            last_activity=activity_time,
            is_active=True,
        )
        result = await get_console_activity_status()
        assert result == 'recent'

    @pytest.mark.django_db(transaction=True)
    async def test_returns_none_when_stale(self) -> None:
        old_time = timezone.now() - timedelta(hours=1)
        await ConsoleState.objects.acreate(
            last_activity=old_time,
            is_active=False,
        )
        result = await get_console_activity_status()
        assert result is None


class TestGetPulseStatusSummary:
    """Tests for get_pulse_status_summary."""

    @pytest.mark.django_db(transaction=True)
    async def test_returns_none_when_no_state(self) -> None:
        result = await get_pulse_status_summary()
        assert result is None

    @pytest.mark.django_db(transaction=True)
    async def test_returns_session_count(self) -> None:
        await PulseState.objects.acreate(session_count=5, mode='idle')

        result = await get_pulse_status_summary()
        assert result is not None
        assert 'sessions=5' in result

    @pytest.mark.django_db(transaction=True)
    async def test_includes_recent_session_time(self) -> None:
        recent_end = timezone.now() - timedelta(minutes=10)
        await PulseState.objects.acreate(
            session_count=3,
            mode='idle',
            last_session_end=recent_end,
        )

        result = await get_pulse_status_summary()
        assert result is not None
        assert 'last_session=' in result
        assert 's ago' in result

    @pytest.mark.django_db(transaction=True)
    async def test_shows_hours_for_old_sessions(self) -> None:
        old_end = timezone.now() - timedelta(hours=3)
        await PulseState.objects.acreate(
            session_count=10,
            mode='idle',
            last_session_end=old_end,
        )

        result = await get_pulse_status_summary()
        assert result is not None
        assert 'h ago' in result
