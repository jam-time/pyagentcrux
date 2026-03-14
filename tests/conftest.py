"""Root test configuration and shared fixtures for pyagentcrux."""
from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock

import pytest

from apps.brain.bus import MessageBus


@pytest.fixture()
def agent_config() -> dict[str, Any]:
    """Return a minimal valid agent config dict for testing."""
    return {
        'agent_name': 'TestAgent',
        'operator_name': 'TestOperator',
        'inference': {
            'backend': 'test',
            'ollama_url': '',
        },
        'paths': {
            'agent_dir': '',
            'state_dir': '',
            'memory_dir': '',
        },
        'models': {
            'pfc': 'test-model',
            'social_cortex': 'test-model',
            'amygdala': 'test-model',
            'conversation_cortex': 'test-model',
            'pulse': 'test-model',
        },
    }


@pytest.fixture()
def tmp_agent_state(tmp_path):
    """Create a temporary directory structure mimicking agent state.

    Returns the tmp_path with subdirectories for state, memory, and
    stimulus queue already created.
    """
    state_dir = tmp_path / 'brain-state'
    state_dir.mkdir()
    memory_dir = tmp_path / 'memories'
    memory_dir.mkdir()
    stimulus_dir = state_dir / 'stimulus_queue'
    stimulus_dir.mkdir()
    return tmp_path


@pytest.fixture()
def mock_bus() -> MessageBus:
    """Return a MessageBus with publish patched to skip ORM persistence.

    The bus is fully functional for subscribe/drain/buffer operations
    but won't hit the database on publish.
    """
    bus = MessageBus()
    original_publish = bus.publish

    async def _publish_no_orm(
        region: str,
        content: str,
        escalation_score: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Publish without ORM persistence -- buffer and notify only."""
        import asyncio

        ts = time.time()
        meta = metadata or {}
        bus._last_publish_at[region] = ts

        msg = {
            'region': region,
            'content': content,
            'timestamp': ts,
            'escalation_score': escalation_score,
            'metadata': meta,
        }

        async with bus._buffer_lock:
            bus._message_buffer.append(msg)
            if len(bus._message_buffer) > 500:
                bus._message_buffer = bus._message_buffer[-500:]

        callbacks = list(bus._subscribers.get(region, [])) + list(bus._wildcard_subscribers)
        if callbacks:
            results = await asyncio.gather(*(cb(msg) for cb in callbacks), return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    raise result

    bus.publish = _publish_no_orm  # type: ignore[assignment]
    return bus


@pytest.fixture()
def mock_inference() -> AsyncMock:
    """Return an AsyncMock that mimics InferenceBackend.generate().

    The mock returns a canned JSON-ish string by default. Override
    ``mock_inference.generate.return_value`` in individual tests.
    """
    backend = AsyncMock()
    backend.generate.return_value = '{"response": "test response"}'
    backend.close.return_value = None
    return backend


@pytest.fixture()
def sample_bus_message() -> dict[str, Any]:
    """Return a factory-style fixture for creating bus messages.

    Returns a single sample message dict. For multiple messages with
    different values, call this fixture and override keys as needed.
    """
    return {
        'region': 'sensory',
        'content': 'Test stimulus detected',
        'timestamp': time.time(),
        'escalation_score': 0.3,
        'metadata': {
            'source': 'test',
            'priority': 'normal',
        },
    }


@pytest.fixture()
def bus_message_factory():
    """Return a callable factory for creating bus messages with custom fields."""
    def _make(
        region: str = 'sensory',
        content: str = 'Test message',
        escalation_score: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            'region': region,
            'content': content,
            'timestamp': time.time(),
            'escalation_score': escalation_score,
            'metadata': metadata or {},
        }
    return _make
