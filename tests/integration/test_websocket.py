"""Integration tests for dashboard WebSocket consumer.

Tests WebSocket connect/receive and disconnect cleanup using Django
Channels testing utilities with the in-memory channel layer.
"""
from __future__ import annotations

import json

import pytest
from channels.db import database_sync_to_async
from channels.layers import get_channel_layer
from channels.testing import WebsocketCommunicator

from apps.dashboard.consumers import DASHBOARD_GROUP, DashboardConsumer


pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


# ---------------------------------------------------------------------------
# Connect and receive
# ---------------------------------------------------------------------------


@pytest.mark.django_db(transaction=True)
async def test_websocket_connect_and_receive() -> None:
    """Connect WebSocket, send a group message, verify client receives it."""
    communicator = WebsocketCommunicator(DashboardConsumer.as_asgi(), '/ws/dashboard/')

    connected, _ = await communicator.connect()
    assert connected, 'WebSocket connection should succeed'

    # Send a brain state update via the channel layer (simulating what the brain engine does)
    channel_layer = get_channel_layer()
    update_data = {
        'mode': 'active',
        'healthy_count': 9,
        'unhealthy_count': 0,
        'description': 'all regions healthy',
    }
    await channel_layer.group_send(DASHBOARD_GROUP, {
        'type': 'dashboard.update',
        'data': update_data,
    })

    # Client should receive the update as JSON
    response = await communicator.receive_from(timeout=5)
    parsed = json.loads(response)
    assert parsed['mode'] == 'active'
    assert parsed['healthy_count'] == 9
    assert parsed['unhealthy_count'] == 0
    assert parsed['description'] == 'all regions healthy'

    await communicator.disconnect()


@pytest.mark.django_db(transaction=True)
async def test_websocket_multiple_updates() -> None:
    """Connected client receives multiple sequential updates."""
    communicator = WebsocketCommunicator(DashboardConsumer.as_asgi(), '/ws/dashboard/')
    connected, _ = await communicator.connect()
    assert connected

    channel_layer = get_channel_layer()

    for i in range(3):
        await channel_layer.group_send(DASHBOARD_GROUP, {
            'type': 'dashboard.update',
            'data': {'tick': i},
        })
        response = await communicator.receive_from(timeout=5)
        parsed = json.loads(response)
        assert parsed['tick'] == i

    await communicator.disconnect()


# ---------------------------------------------------------------------------
# Disconnect cleanup
# ---------------------------------------------------------------------------


@pytest.mark.django_db(transaction=True)
async def test_websocket_disconnect_cleanup() -> None:
    """After disconnect, group messages are not delivered (no leaks)."""
    communicator = WebsocketCommunicator(DashboardConsumer.as_asgi(), '/ws/dashboard/')
    connected, _ = await communicator.connect()
    assert connected

    # Verify connection works
    channel_layer = get_channel_layer()
    await channel_layer.group_send(DASHBOARD_GROUP, {
        'type': 'dashboard.update',
        'data': {'status': 'pre-disconnect'},
    })
    response = await communicator.receive_from(timeout=5)
    assert json.loads(response)['status'] == 'pre-disconnect'

    # Disconnect
    await communicator.disconnect()

    # Send another message to the group -- should not raise or leak
    await channel_layer.group_send(DASHBOARD_GROUP, {
        'type': 'dashboard.update',
        'data': {'status': 'post-disconnect'},
    })

    # Verify nothing is queued for the disconnected client
    assert await communicator.receive_nothing(timeout=0.5) is True


@pytest.mark.django_db(transaction=True)
async def test_websocket_two_clients_independent() -> None:
    """Two clients connect; disconnecting one does not affect the other."""
    comm_a = WebsocketCommunicator(DashboardConsumer.as_asgi(), '/ws/dashboard/')
    comm_b = WebsocketCommunicator(DashboardConsumer.as_asgi(), '/ws/dashboard/')

    connected_a, _ = await comm_a.connect()
    connected_b, _ = await comm_b.connect()
    assert connected_a and connected_b

    channel_layer = get_channel_layer()

    # Both receive
    await channel_layer.group_send(DASHBOARD_GROUP, {
        'type': 'dashboard.update',
        'data': {'phase': 'both'},
    })
    resp_a = json.loads(await comm_a.receive_from(timeout=5))
    resp_b = json.loads(await comm_b.receive_from(timeout=5))
    assert resp_a['phase'] == 'both'
    assert resp_b['phase'] == 'both'

    # Disconnect A
    await comm_a.disconnect()

    # Only B receives
    await channel_layer.group_send(DASHBOARD_GROUP, {
        'type': 'dashboard.update',
        'data': {'phase': 'b_only'},
    })
    resp_b = json.loads(await comm_b.receive_from(timeout=5))
    assert resp_b['phase'] == 'b_only'

    # A gets nothing
    assert await comm_a.receive_nothing(timeout=0.5) is True

    await comm_b.disconnect()
