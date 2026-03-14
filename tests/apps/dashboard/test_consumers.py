"""Tests for apps.dashboard.consumers -- WebSocket consumer."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from apps.dashboard.consumers import DASHBOARD_GROUP, DashboardConsumer


@pytest.fixture()
def consumer() -> DashboardConsumer:
    """Create a DashboardConsumer with mocked channel layer."""
    c = DashboardConsumer()
    c.channel_name = 'test-channel-123'
    c.channel_layer = AsyncMock()
    c.accept = AsyncMock()
    c.send = AsyncMock()
    return c


class TestDashboardConsumer:
    """Tests for DashboardConsumer WebSocket lifecycle."""

    @pytest.mark.asyncio
    async def test_connect_joins_group_and_accepts(self, consumer: DashboardConsumer) -> None:
        await consumer.connect()

        consumer.channel_layer.group_add.assert_awaited_once_with(
            DASHBOARD_GROUP, 'test-channel-123',
        )
        consumer.accept.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_disconnect_leaves_group(self, consumer: DashboardConsumer) -> None:
        await consumer.disconnect(close_code=1000)

        consumer.channel_layer.group_discard.assert_awaited_once_with(
            DASHBOARD_GROUP, 'test-channel-123',
        )

    @pytest.mark.asyncio
    async def test_dashboard_update_sends_json(self, consumer: DashboardConsumer) -> None:
        event = {'data': {'mode': 'active', 'healthy': 9}}

        await consumer.dashboard_update(event)

        consumer.send.assert_awaited_once()
        sent_text = consumer.send.call_args.kwargs.get('text_data') or consumer.send.call_args[1].get('text_data') or consumer.send.call_args[0][0]
        parsed = json.loads(sent_text)
        assert parsed['mode'] == 'active'
        assert parsed['healthy'] == 9
