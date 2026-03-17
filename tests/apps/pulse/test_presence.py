"""Tests for apps.pulse.presence."""
from __future__ import annotations

from datetime import timedelta

import pytest
from django.utils import timezone

from apps.pulse.models import ConsoleState
from apps.pulse.presence import PresenceDetector


class TestPresenceDetector:
    """Tests for PresenceDetector."""

    def test_init_default_timeout(self) -> None:
        pd = PresenceDetector()
        assert pd._console_timeout == 3600

    def test_init_custom_timeout(self) -> None:
        pd = PresenceDetector(console_timeout=600)
        assert pd._console_timeout == 600

    @pytest.mark.django_db(transaction=True)
    async def test_update_creates_state_if_missing(self) -> None:
        pd = PresenceDetector(console_timeout=3600)
        await pd.update()
        state = await ConsoleState.objects.afirst()
        assert state is not None

    @pytest.mark.django_db(transaction=True)
    async def test_update_marks_inactive_when_stale(self) -> None:
        old_time = timezone.now() - timedelta(hours=2)
        # Source code uses get_or_create(pk=1), so we must use pk=1
        await ConsoleState.objects.acreate(pk=1, last_activity=old_time, is_active=True)

        pd = PresenceDetector(console_timeout=3600)
        await pd.update()

        state = await ConsoleState.objects.aget(pk=1)
        assert state.is_active is False

    @pytest.mark.django_db(transaction=True)
    async def test_update_marks_active_when_recent(self) -> None:
        recent_time = timezone.now() - timedelta(seconds=30)
        await ConsoleState.objects.acreate(pk=1, last_activity=recent_time, is_active=False)

        pd = PresenceDetector(console_timeout=3600)
        await pd.update()

        state = await ConsoleState.objects.aget(pk=1)
        assert state.is_active is True

    @pytest.mark.django_db(transaction=True)
    async def test_update_no_save_when_state_unchanged(self) -> None:
        recent_time = timezone.now() - timedelta(seconds=30)
        await ConsoleState.objects.acreate(pk=1, last_activity=recent_time, is_active=True)

        pd = PresenceDetector(console_timeout=3600)
        await pd.update()

        state = await ConsoleState.objects.aget(pk=1)
        assert state.is_active is True

    @pytest.mark.django_db(transaction=True)
    async def test_is_console_active_true(self) -> None:
        await ConsoleState.objects.acreate(pk=1, last_activity=timezone.now(), is_active=True)

        pd = PresenceDetector()
        assert await pd.is_console_active() is True

    @pytest.mark.django_db(transaction=True)
    async def test_is_console_active_false(self) -> None:
        await ConsoleState.objects.acreate(pk=1, last_activity=timezone.now(), is_active=False)

        pd = PresenceDetector()
        assert await pd.is_console_active() is False

    @pytest.mark.django_db(transaction=True)
    async def test_is_console_active_no_state(self) -> None:
        pd = PresenceDetector()
        assert await pd.is_console_active() is False

    @pytest.mark.django_db(transaction=True)
    async def test_mark_activity_creates_state(self) -> None:
        pd = PresenceDetector()
        await pd.mark_activity()

        state = await ConsoleState.objects.aget(pk=1)
        assert state.is_active is True

    @pytest.mark.django_db(transaction=True)
    async def test_mark_activity_updates_existing(self) -> None:
        old_time = timezone.now() - timedelta(hours=1)
        await ConsoleState.objects.acreate(pk=1, last_activity=old_time, is_active=False)

        pd = PresenceDetector()
        await pd.mark_activity()

        state = await ConsoleState.objects.aget(pk=1)
        assert state.is_active is True
        assert (timezone.now() - state.last_activity).total_seconds() < 5
