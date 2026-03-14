"""Tests for apps.brain.models -- BrainMode, BusMessage, RegionState, Escalation."""
from __future__ import annotations

import time

import pytest

from apps.brain.models import BrainMode, BusMessage, Escalation, RegionState


@pytest.mark.django_db
class TestBrainMode:
    """Tests for the BrainMode model."""

    def test_create_and_str_active(self) -> None:
        mode = BrainMode.objects.create(mode='low_op', is_current=True)
        assert str(mode) == 'low_op (active)'

    def test_str_inactive(self) -> None:
        mode = BrainMode.objects.create(mode='high_op', is_current=False)
        assert str(mode) == 'high_op (inactive)'

    def test_default_values(self) -> None:
        mode = BrainMode.objects.create()
        assert mode.mode == 'low_op'
        assert mode.is_current is True

    def test_timestamps(self) -> None:
        mode = BrainMode.objects.create()
        assert mode.created_at is not None
        assert mode.updated_at is not None


@pytest.mark.django_db
class TestBusMessage:
    """Tests for the BusMessage model."""

    def test_create_and_str(self) -> None:
        ts = time.time()
        msg = BusMessage.objects.create(
            region='sensory',
            content='Stimulus detected: new SMS',
            timestamp=ts,
            escalation_score=0.5,
        )
        assert '[sensory]' in str(msg)
        assert 'Stimulus detected' in str(msg)

    def test_str_truncates_long_content(self) -> None:
        msg = BusMessage.objects.create(
            region='pfc',
            content='A' * 200,
            timestamp=time.time(),
        )
        assert len(str(msg)) <= 100  # [pfc] + 80 chars

    def test_default_metadata(self) -> None:
        msg = BusMessage.objects.create(region='test', content='test', timestamp=time.time())
        assert msg.metadata == {}
        assert msg.escalation_score == 0.0

    def test_ordering_by_timestamp_desc(self) -> None:
        t1 = time.time() - 10
        t2 = time.time()
        BusMessage.objects.create(region='a', content='older', timestamp=t1)
        BusMessage.objects.create(region='a', content='newer', timestamp=t2)

        messages = list(BusMessage.objects.all())
        assert messages[0].content == 'newer'


@pytest.mark.django_db
class TestRegionState:
    """Tests for the RegionState model."""

    def test_create_and_str_healthy(self) -> None:
        state = RegionState.objects.create(region='test_model_healthy')
        assert str(state) == 'test_model_healthy (healthy)'

    def test_str_unhealthy(self) -> None:
        state = RegionState.objects.create(region='test_model_unhealthy', is_healthy=False)
        assert str(state) == 'test_model_unhealthy (unhealthy)'

    def test_unique_region(self) -> None:
        RegionState.objects.create(region='test_model_unique')
        with pytest.raises(Exception):
            RegionState.objects.create(region='test_model_unique')

    def test_defaults(self) -> None:
        state = RegionState.objects.create(region='test_model_defaults')
        assert state.state == {}
        assert state.last_tick is None
        assert state.tick_count == 0
        assert state.is_healthy is True
        assert state.error_count == 0


@pytest.mark.django_db
class TestEscalation:
    """Tests for the Escalation model."""

    def test_create_and_str(self) -> None:
        esc = Escalation.objects.create(
            triggered_by='amygdala',
            escalation_score=0.85,
            context_summary='High urgency SMS from operator.',
        )
        assert 'amygdala' in str(esc)
        assert '0.85' in str(esc)

    def test_defaults(self) -> None:
        esc = Escalation.objects.create(
            triggered_by='test',
            escalation_score=0.1,
            context_summary='Low urgency.',
        )
        assert esc.consumed is False
        assert esc.consumed_at is None
        assert esc.recent_messages == []

    def test_timestamps(self) -> None:
        esc = Escalation.objects.create(
            triggered_by='test',
            escalation_score=0.5,
            context_summary='Test.',
        )
        assert esc.created_at is not None
