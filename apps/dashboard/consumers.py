"""WebSocket consumer for real-time dashboard updates.

Provides a Django Channels consumer that dashboard clients can connect to
for push-based updates. Currently used alongside polling, but designed to
fully replace it once the brain engine emits channel-layer events.
"""
from __future__ import annotations

import json
import logging

from channels.generic.websocket import AsyncWebsocketConsumer

__all__ = ['DashboardConsumer']

logger = logging.getLogger(__name__)

DASHBOARD_GROUP = 'dashboard'


class DashboardConsumer(AsyncWebsocketConsumer):
    """WebSocket consumer for the dashboard live-update channel.

    Clients connect and receive JSON push events whenever
    ``dashboard_update`` is broadcast to the ``dashboard`` group.
    """

    async def connect(self) -> None:
        """Join the dashboard broadcast group on connect.

        Only accepts connections from localhost to prevent unauthorized access.
        """
        ip = self.scope.get('client', ['', 0])[0]
        if ip not in ('127.0.0.1', '::1', ''):
            logger.warning('Rejected WebSocket connection from non-local IP: %s', ip)
            await self.close()
            return
        await self.channel_layer.group_add(DASHBOARD_GROUP, self.channel_name)
        await self.accept()
        logger.debug('Dashboard WebSocket connected: %s', self.channel_name)

    async def disconnect(self, close_code: int) -> None:
        """Leave the dashboard broadcast group on disconnect.

        Args:
            close_code: WebSocket close code.
        """
        await self.channel_layer.group_discard(DASHBOARD_GROUP, self.channel_name)
        logger.debug('Dashboard WebSocket disconnected: %s (code=%s)', self.channel_name, close_code)

    async def dashboard_update(self, event: dict) -> None:
        """Push a state update to the connected dashboard client.

        Args:
            event: Channel-layer event containing ``data`` key with JSON-serializable payload.
        """
        await self.send(text_data=json.dumps(event['data']))
