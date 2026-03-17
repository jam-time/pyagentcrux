"""Tests for apps.pulse.models."""
from __future__ import annotations

from unittest.mock import MagicMock

from apps.pulse.models import ConsoleState, Message, PulseState, Session


class TestPulseState:
    """Tests for PulseState model."""

    def test_str_representation(self) -> None:
        state = PulseState(mode='idle')
        assert str(state) == 'Pulse (idle)'

    def test_str_with_custom_mode(self) -> None:
        state = PulseState(mode='free_time')
        assert str(state) == 'Pulse (free_time)'

    def test_default_values(self) -> None:
        state = PulseState()
        assert state.session_count == 0
        assert state.is_running is False
        assert state.mode == 'idle'
        assert state.pid is None
        assert state.last_session_start is None
        assert state.last_session_end is None

    def test_meta_verbose_name(self) -> None:
        assert PulseState._meta.verbose_name_plural == 'pulse state'


class TestMessage:
    """Tests for Message model."""

    def test_str_inbound(self) -> None:
        msg = Message(direction='inbound', text='Hello there operator')
        assert str(msg) == 'inbound: Hello there operator'

    def test_str_outbound(self) -> None:
        msg = Message(direction='outbound', text='Response text here')
        assert str(msg) == 'outbound: Response text here'

    def test_str_truncates_long_text(self) -> None:
        msg = Message(direction='inbound', text='x' * 200)
        result = str(msg)
        assert len(result) <= 90  # 'inbound: ' + 80 chars

    def test_default_values(self) -> None:
        msg = Message()
        assert msg.processed is False
        assert msg.send_failed is False
        assert msg.send_attempts == 0
        assert msg.image_path == ''
        assert msg.sender == ''
        assert msg.processed_at is None

    def test_meta_ordering(self) -> None:
        assert Message._meta.ordering == ['created_at']


class TestConsoleState:
    """Tests for ConsoleState model."""

    def test_meta_verbose_name(self) -> None:
        assert ConsoleState._meta.verbose_name_plural == 'console state'

    def test_default_is_active(self) -> None:
        state = ConsoleState()
        assert state.is_active is False


class TestSession:
    """Tests for Session model."""

    def test_str_representation(self) -> None:
        mock_started = MagicMock()
        mock_started.__str__ = lambda self: '2026-03-13 12:00:00'
        session = Session(session_type='free_time', started_at=mock_started)
        result = str(session)
        assert 'free_time' in result
        assert 'session' in result

    def test_default_token_count(self) -> None:
        session = Session()
        assert session.token_count == 0
        assert session.pid is None
        assert session.ended_at is None
