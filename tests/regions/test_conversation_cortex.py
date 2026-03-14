"""Tests for the ConversationCortex brain region."""
from __future__ import annotations

import json
import time
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from regions.conversation_cortex import ConversationCortex


def _make_conversation_cortex(
    agent_config: dict[str, Any],
    mock_bus: Any,
    mock_inference: AsyncMock,
    thresholds: dict[str, Any] | None = None,
) -> ConversationCortex:
    """Build a ConversationCortex with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['conversation_cortex'] = thresholds or {}
    return ConversationCortex(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)


@pytest.mark.django_db
class TestConversationCortex:

    async def test_conversation_state_tracking(self, agent_config, mock_bus, mock_inference):
        """With no context file, conversation_state should be 'absent'."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference)

        with patch.object(region, '_read_context', return_value=None):
            result = await region._process([])

        assert result is not None
        assert result['metadata']['conversation_state'] == 'absent'

    async def test_active_threshold(self, agent_config, mock_bus, mock_inference):
        """Messages older than active_threshold should produce 'idle' state."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference, thresholds={
            'active_threshold': 300.0,
        })
        region._conversation_active = True
        region._last_topic = 'testing'
        region._last_tone = 'technical'

        old_context = {
            'timestamp': time.time() - 400,  # 400s ago, beyond 300s threshold
            'text': 'Hello',
            'is_sms': True,
            'channel': 'sms',
        }

        with patch.object(region, '_read_context', return_value=old_context), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            result = await region._process([])

        assert result is not None
        assert result['metadata']['conversation_state'] == 'idle'

    async def test_session_gap_detection(self, agent_config, mock_bus, mock_inference):
        """A large gap between messages should start a new session."""
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference, thresholds={
            'session_gap': 600.0,
            'active_threshold': 300.0,
        })
        now = time.time()
        region._conversation_active = True
        region._last_context_timestamp = now - 700  # 700s ago
        region._conversation_start = now - 1000
        region._messages_in_session = 5

        new_context = {
            'timestamp': now,
            'text': 'Hey!',
            'operator_message': 'Hey!',
            'is_sms': True,
            'channel': 'sms',
        }

        mock_inference.generate.return_value = json.dumps({
            'tone': 'casual',
            'topic': 'greeting',
            'intimacy': 0.3,
            'operator_valence': 0.4,
        })

        with patch.object(region, '_read_context', return_value=new_context), \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            result = await region._process([])

        assert result is not None
        assert result['metadata']['conversation_state'] == 'active'
        # Session should have been reset
        assert region._messages_in_session == 1

    def test_threshold_config_loading(self, agent_config, mock_bus, mock_inference):
        """Thresholds from config should override defaults."""
        thresholds = {
            'active_threshold': 120.0,
            'session_gap': 300.0,
        }
        region = _make_conversation_cortex(agent_config, mock_bus, mock_inference, thresholds=thresholds)

        assert region._active_threshold == 120.0
        assert region._session_gap == 300.0
