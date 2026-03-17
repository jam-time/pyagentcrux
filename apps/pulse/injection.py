"""Unified stimulus injection pipeline.

Single entry point for injecting text into the active agent session,
with automatic fallback to the stimulus queue. Used by web chat, voice,
SMS, controller triggers, and brain bus handlers.
"""
from __future__ import annotations

import logging

from apps.pulse.session import ClaudeSession, SessionConfig
from apps.pulse.stimulus_queue import PRIORITY_CONTROLLER, get_stimulus_queue

__all__ = ['inject_stimulus']

logger = logging.getLogger(__name__)


def inject_stimulus(text: str, source: str, priority: int = PRIORITY_CONTROLLER) -> bool:
    """Inject text into the active agent session, falling back to stimulus queue.

    Adopts the current Claude session and attempts direct injection.
    On failure, enqueues the stimulus for later delivery when a session
    becomes available.

    Used by web chat, voice, SMS, and controller -- one code path.

    Args:
        text: Already-tagged text to inject.
        source: Origin identifier (e.g. 'web_chat', 'controller', 'sms').
        priority: Queue priority if direct injection fails (1=highest, 4=lowest).

    Returns:
        True if injected directly, False if queued.
    """
    session = ClaudeSession.adopt_existing(SessionConfig())
    if session:
        ok = session.inject_text(text)
        if ok:
            logger.info('Injection succeeded (source=%s): %s', source, text[:80])
            return True
        logger.warning('Injection failed for source=%s -- session may be unavailable', source)
    else:
        logger.warning('No active session for injection (source=%s)', source)

    get_stimulus_queue().enqueue(text, source=source, priority=priority)
    return False
