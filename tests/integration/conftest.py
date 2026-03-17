"""Integration test fixtures — real components, mocked inference.

Provides fixtures that wire up real MessageBus, StimulusQueue, ChromaDB,
and config objects. LLM inference is still mocked to avoid requiring a
running Ollama instance.
"""
from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock

import chromadb
import numpy as np
import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings

from apps.brain.bus import MessageBus
from apps.pulse.stimulus_queue import StimulusQueue


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@pytest.fixture()
def real_config() -> dict[str, Any]:
    """Return a realistic agent config dict with brain.thresholds populated.

    This mirrors the structure of a production agent_config.yaml but uses
    safe test defaults so tests never touch real paths or services.
    """
    return {
        'agent_name': 'TestAgent',
        'operator_name': 'TestOperator',
        'identity': {
            'seed': {
                'core_personality': 'friendly test agent',
                'relationship': 'testing partnership',
            },
        },
        'controllers': [],
        'social_cortex': {
            'outreach_preferences': [
                'Test preference 1',
                'Test preference 2',
            ],
        },
        'inference': {
            'backend': 'test',
            'ollama_url': '',
        },
        'models': {
            'pfc': 'test-model',
            'social_cortex': 'test-model',
            'amygdala': 'test-model',
            'conversation_cortex': 'test-model',
            'pulse': 'test-model',
        },
        'brain': {
            'thresholds': {
                'social_cortex': {
                    'reach_out_cooldown': 600.0,
                    'escalation_reach_out': 0.7,
                    'quiet_hour_start': 3,
                    'quiet_hour_end': 6,
                },
                'conversation_cortex': {
                    'active_threshold': 300.0,
                    'session_gap': 600.0,
                },
                'amygdala': {
                    'valence_floor': 0.5,
                    'arousal_floor': 0.3,
                    'decay_rate': 0.15,
                    'override_max_age': 300.0,
                },
                'prefrontal_cortex': {
                    'recent_thought_window': 10,
                    'similarity_threshold': 0.80,
                },
                'thalamus': {
                    'window_size': 10,
                    'cooldown': 300.0,
                },
                'sensory': {
                    'escalation_sms': 0.8,
                    'escalation_console_active': 0.4,
                    'escalation_motion': 0.55,
                    'escalation_contact_open': 0.45,
                    'escalation_idle': 0.1,
                    'motion_stuck_seconds': 900,
                    'sensor_no_change_seconds': 604800,
                    'battery_alert_cooldown': 86400,
                },
                'hippocampus': {
                    'max_query_length': 300,
                    'similarity_threshold': 0.8,
                },
                'metacognition': {
                    'silence_tolerance': 5.0,
                    'alert_cooldown': 1800.0,
                    'health_report_interval': 600.0,
                    'inference_rolling_window': 10,
                    'inference_failure_threshold': 0.5,
                },
            },
        },
        'paths': {
            'agent_dir': '',
            'state_dir': '',
        },
        'hubitat': {
            'url': '',
            'token': '',
        },
        'kb': {
            'data_dir': '',
        },
    }


# ---------------------------------------------------------------------------
# Message Bus
# ---------------------------------------------------------------------------

@pytest.fixture()
def real_bus() -> MessageBus:
    """Return a real MessageBus with publish patched to skip ORM persistence.

    The bus is fully functional for subscribe/drain/buffer/freshness operations
    but won't hit the database on publish, so no Django DB setup is needed.
    """
    import asyncio

    bus = MessageBus()

    async def _publish_no_orm(
        region: str,
        content: str,
        escalation_score: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Publish without ORM persistence -- buffer and notify only."""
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


# ---------------------------------------------------------------------------
# Stimulus Queue
# ---------------------------------------------------------------------------

@pytest.fixture()
def real_stimulus_queue(tmp_path) -> StimulusQueue:
    """Return a real StimulusQueue backed by a temp directory."""
    queue_file = tmp_path / 'stimulus_queue.jsonl'
    return StimulusQueue(path=queue_file)


# ---------------------------------------------------------------------------
# Inference (mocked -- no real Ollama)
# ---------------------------------------------------------------------------

@pytest.fixture()
def mock_inference() -> AsyncMock:
    """Return an AsyncMock that mimics InferenceBackend.generate().

    The mock returns a canned JSON string by default. Override
    ``mock_inference.generate.return_value`` in individual tests.
    """
    backend = AsyncMock()
    backend.generate.return_value = '{"response": "test response"}'
    backend.close.return_value = None
    return backend


# ---------------------------------------------------------------------------
# Embeddings (deterministic fake)
# ---------------------------------------------------------------------------

FAKE_EMBEDDING_DIM = 384


class FakeEmbedder(EmbeddingFunction):
    """Deterministic embedding function that returns fixed-dimension vectors.

    Produces reproducible 384-dim vectors based on document content hash,
    so the same input always yields the same embedding.
    """

    def __call__(self, input: Documents) -> Embeddings:
        embeddings: list[list[float]] = []
        for doc in input:
            rng = np.random.default_rng(seed=hash(doc) % (2**32))
            vec = rng.standard_normal(FAKE_EMBEDDING_DIM).astype(np.float32)
            vec = vec / np.linalg.norm(vec)
            embeddings.append(vec.tolist())
        return embeddings


@pytest.fixture()
def fake_embedder() -> FakeEmbedder:
    """Return a deterministic fake embedding function (384-dim, normalized)."""
    return FakeEmbedder()


# ---------------------------------------------------------------------------
# ChromaDB (in-memory)
# ---------------------------------------------------------------------------

@pytest.fixture()
def inmemory_chromadb() -> chromadb.ClientAPI:
    """Return an ephemeral in-memory ChromaDB client."""
    return chromadb.Client(Settings(
        anonymized_telemetry=False,
    ))
