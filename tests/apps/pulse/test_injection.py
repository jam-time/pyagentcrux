"""Tests for apps.pulse.injection — unified stimulus injection pipeline."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from apps.pulse.injection import inject_stimulus


class TestInjectStimulus:
    """Tests for inject_stimulus — direct injection with queue fallback."""

    @patch('apps.pulse.injection.get_stimulus_queue')
    @patch('apps.pulse.injection.ClaudeSession')
    def test_successful_injection_returns_true(self, mock_session_cls, mock_get_queue) -> None:
        """Returns True when session adoption and injection both succeed."""
        mock_session = MagicMock()
        mock_session.inject_text.return_value = True
        mock_session_cls.adopt_existing.return_value = mock_session

        result = inject_stimulus('hello', source='test')

        assert result is True
        mock_session.inject_text.assert_called_once_with('hello')
        mock_get_queue.return_value.enqueue.assert_not_called()

    @patch('apps.pulse.injection.get_stimulus_queue')
    @patch('apps.pulse.injection.ClaudeSession')
    def test_no_session_falls_back_to_queue(self, mock_session_cls, mock_get_queue) -> None:
        """Returns False and enqueues when no session is found."""
        mock_session_cls.adopt_existing.return_value = None

        result = inject_stimulus('hello', source='test')

        assert result is False
        mock_get_queue.return_value.enqueue.assert_called_once()
        args = mock_get_queue.return_value.enqueue.call_args
        assert args[0][0] == 'hello'
        assert args[1]['source'] == 'test'

    @patch('apps.pulse.injection.get_stimulus_queue')
    @patch('apps.pulse.injection.ClaudeSession')
    def test_injection_failure_falls_back_to_queue(self, mock_session_cls, mock_get_queue) -> None:
        """Returns False and enqueues when session exists but injection fails."""
        mock_session = MagicMock()
        mock_session.inject_text.return_value = False
        mock_session_cls.adopt_existing.return_value = mock_session

        result = inject_stimulus('hello', source='test')

        assert result is False
        mock_get_queue.return_value.enqueue.assert_called_once()

    @patch('apps.pulse.injection.get_stimulus_queue')
    @patch('apps.pulse.injection.ClaudeSession')
    def test_priority_passed_to_queue(self, mock_session_cls, mock_get_queue) -> None:
        """Custom priority is forwarded to the stimulus queue."""
        mock_session_cls.adopt_existing.return_value = None

        inject_stimulus('hello', source='voice', priority=2)

        args = mock_get_queue.return_value.enqueue.call_args
        assert args[1]['priority'] == 2
