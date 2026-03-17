"""Tests for apps.pulse.session."""
from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from apps.pulse.session import (
    ClaudeSession,
    SessionConfig,
    _ADOPTION_LOCK_TIMEOUT,
    _adoption_lock,
)


class TestClaudeSession:
    """Tests for ClaudeSession adoption and mutex logic."""

    def test_adopt_existing_with_active_session(self) -> None:
        fake_result = {'pid': 12345, 'hwnd': 0xABCD}
        with (
            patch('apps.pulse.session._find_agent_session', return_value=fake_result),
            patch('apps.pulse.session._is_process_alive', return_value=True),
        ):
            session = ClaudeSession.adopt_existing()

        assert session is not None
        assert session.pid == 12345
        assert session._hwnd == 0xABCD
        assert session.is_adopted is True
        assert session.session_id.startswith('adopted-')

    def test_adopt_existing_with_no_session(self) -> None:
        with patch('apps.pulse.session._find_agent_session', return_value=None):
            session = ClaudeSession.adopt_existing()

        assert session is None

    def test_adopt_existing_dead_process(self) -> None:
        fake_result = {'pid': 99999, 'hwnd': 0x1234}
        with (
            patch('apps.pulse.session._find_agent_session', return_value=fake_result),
            patch('apps.pulse.session._is_process_alive', return_value=False),
        ):
            session = ClaudeSession.adopt_existing()

        assert session is None

    def test_adoption_mutex_blocks_concurrent_calls(self) -> None:
        """Two concurrent adopt_existing calls should not race."""
        call_order: list[str] = []

        def slow_find(*_args, **_kwargs) -> dict | None:
            call_order.append('enter')
            time.sleep(0.3)
            call_order.append('exit')
            return None

        # Apply the patch at module level so both threads see it
        with patch('apps.pulse.session._find_agent_session', side_effect=slow_find):
            barrier = threading.Barrier(2)

            def adopt_in_thread() -> None:
                barrier.wait()
                ClaudeSession.adopt_existing()

            t1 = threading.Thread(target=adopt_in_thread)
            t2 = threading.Thread(target=adopt_in_thread)
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)

        # With the mutex, we should see enter/exit/enter/exit (serialized), not interleaved
        assert call_order == ['enter', 'exit', 'enter', 'exit']

    def test_adoption_mutex_timeout_returns_none(self) -> None:
        """If the adoption lock is held, a second caller should time out and return None."""
        # Hold the lock manually
        _adoption_lock.acquire()
        try:
            with patch('apps.pulse.session._ADOPTION_LOCK_TIMEOUT', 0.1):
                # This should time out because the lock is held
                result = ClaudeSession.adopt_existing()
            assert result is None
        finally:
            _adoption_lock.release()

    def test_adopt_locked_internal_method(self) -> None:
        """_adopt_existing_locked should work directly under lock."""
        fake_result = {'pid': 777, 'hwnd': 0xBEEF}
        with (
            patch('apps.pulse.session._find_agent_session', return_value=fake_result),
            patch('apps.pulse.session._is_process_alive', return_value=True),
        ):
            session = ClaudeSession._adopt_existing_locked()

        assert session is not None
        assert session.pid == 777

    def test_is_alive_no_process(self) -> None:
        session = ClaudeSession()
        assert session.is_alive() is False

    def test_is_alive_adopted_session(self) -> None:
        session = ClaudeSession()
        session._adopted_pid = 12345
        with patch('apps.pulse.session._is_process_alive', return_value=True):
            assert session.is_alive() is True

    def test_is_alive_spawned_session(self) -> None:
        session = ClaudeSession()
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None  # still running
        session._process = mock_proc
        assert session.is_alive() is True

    def test_session_config_defaults(self) -> None:
        config = SessionConfig()
        assert config.executable == 'claude'
        assert config.window_title == 'AgentPulse Heartbeat'
        assert config.injection_delay_seconds == 3.0

    def test_build_interactive_command(self) -> None:
        config = SessionConfig(executable='claude')
        session = ClaudeSession(config)
        cmd = session._build_interactive_command()
        assert 'claude' in ' '.join(cmd)
        assert '--dangerously-skip-permissions' in ' '.join(cmd)

    def test_build_interactive_command_continue(self) -> None:
        config = SessionConfig(executable='claude')
        session = ClaudeSession(config)
        cmd = session._build_interactive_command(continue_session=True)
        assert '-c' in ' '.join(cmd)

    def test_generate_session_id(self) -> None:
        sid = ClaudeSession._generate_session_id()
        assert sid.startswith('heartbeat-')
        assert len(sid) == len('heartbeat-') + 8
