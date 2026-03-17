"""Pulse engine orchestrator.

Ties together the IMAP watcher, outbox processor, presence detector,
and free-time scheduler into a single async engine.
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from asgiref.sync import sync_to_async
from django.conf import settings
from django.utils import timezone

# Pulse→Brain coupling: PulseEngine accesses the brain's message bus via
# BrainEngine.get_bus(). Works because brain and pulse always run in the
# same process (runagent --mode full). Degrades gracefully if brain hasn't
# started yet (get_bus() returns None).
from apps.brain.engine import BrainEngine
from apps.core.auth import get_operator_sms_sender, gmail_credentials
from apps.pulse.imap_watcher import IMAPWatcher
from apps.pulse.models import Message, PulseState, Session
from apps.pulse.outbox import OutboxProcessor
from apps.pulse.presence import PresenceDetector
from apps.pulse.scheduler import FreeTimeScheduler
from apps.pulse.session import ClaudeSession, SessionConfig
from apps.pulse.stimulus_queue import (
    PRIORITY_CONTROLLER,
    PRIORITY_ESCALATION,
    PRIORITY_WEB_CHAT,
    get_stimulus_queue,
)
from apps.sms.transport import SMTPCarrierTransport, get_sms_transport

logger = logging.getLogger(__name__)


class PulseEngine:
    """Orchestrates pulse daemon subsystems as parallel asyncio tasks."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self._config = config or {}
        self._running = False
        self.imap_watcher: IMAPWatcher | None = None
        self.outbox_processor: OutboxProcessor | None = None
        self.presence = PresenceDetector(
            console_timeout=self._config.get('console_timeout', 3600),
        )
        self.scheduler = FreeTimeScheduler(
            interval_hours=self._config.get('free_time_interval_hours', 4.0),
            presence=self.presence,
        )
        self._session: ClaudeSession = ClaudeSession(SessionConfig())

    async def start(self) -> None:
        """Start all pulse subsystems as parallel asyncio tasks."""
        self._running = True

        adopted = await asyncio.to_thread(ClaudeSession.adopt_existing, SessionConfig())
        if adopted:
            self._session = adopted
            logger.info('Adopted existing Claude session (PID %d)', adopted.pid)
            await asyncio.to_thread(self._drain_stimulus_queue)
        else:
            logger.warning('No existing Claude session found -- SMS injection will not work')

        imap_config = self._get_imap_config()
        if imap_config:
            self.imap_watcher = IMAPWatcher(**imap_config, on_new_message=self._on_new_message)
            logger.info('IMAP watcher configured (host=%s)', imap_config['host'])
        else:
            logger.info('IMAP not configured -- running without inbound SMS')

        transport = self._get_sms_transport()
        if transport:
            self.outbox_processor = OutboxProcessor(
                transport=transport.send,
                poll_interval=self._config.get('outbox_poll_interval', 5),
            )
            logger.info('Outbox processor configured')
        else:
            logger.info('SMS transport not configured -- running without outbound SMS')

        await sync_to_async(PulseState.objects.update_or_create)(
            pk=1,
            defaults={'is_running': True, 'pid': os.getpid(), 'mode': 'running'},
        )

        # Subscribe to system.notify (SMS to operator) and system.inject (inject to agent session)
        try:
            bus = BrainEngine.get_bus()
            if bus is not None:
                bus.subscribe('system.notify', self._handle_system_notify)
                bus.subscribe('system.inject', self._handle_system_inject)
                logger.info('Subscribed to system.notify and system.inject on brain bus')
        except Exception as exc:
            logger.debug('Could not subscribe to brain bus (brain may not be running): %s', exc)

        tasks: list[asyncio.Task[None]] = []
        if self.imap_watcher:
            tasks.append(asyncio.create_task(
                self._resilient(self.imap_watcher.start, 'imap_watcher'), name='imap_watcher',
            ))
        if self.outbox_processor:
            tasks.append(asyncio.create_task(
                self._resilient(self.outbox_processor.start, 'outbox_processor'), name='outbox_processor',
            ))
        tasks.append(asyncio.create_task(
            self._resilient(self._presence_loop, 'presence_loop'), name='presence_loop',
        ))
        tasks.append(asyncio.create_task(
            self._resilient(self._scheduler_loop, 'scheduler_loop'), name='scheduler_loop',
        ))

        logger.info('Pulse engine started with %d task(s)', len(tasks))

        try:
            await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.CancelledError:
            logger.info('Pulse engine tasks cancelled')

    @staticmethod
    async def _resilient(coro_fn: Any, name: str, _backoff_cap: float = 300.0) -> None:
        """Run *coro_fn()* in a loop, restarting on unexpected exit or exception.

        Only stops when the coroutine raises CancelledError (intentional shutdown).
        All other exceptions are caught, logged, and the coroutine is restarted
        after an exponential backoff.
        """
        initial_backoff = 5.0
        backoff = initial_backoff
        while True:
            try:
                await coro_fn()
                # Coroutine returned normally (not via exception) — treat as unexpected
                logger.warning('Pulse task %s exited unexpectedly — restarting in %.0fs', name, backoff)
                await asyncio.sleep(backoff)
                backoff = initial_backoff  # Reset after successful completion
            except asyncio.CancelledError:
                logger.info('Pulse task %s cancelled', name)
                return
            except Exception as exc:
                logger.error('Pulse task %s crashed: %s — restarting in %.0fs', name, exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, _backoff_cap)

    async def stop(self) -> None:
        """Stop all pulse subsystems."""
        self._running = False
        if self.imap_watcher:
            await self.imap_watcher.stop()
        if self.outbox_processor:
            await self.outbox_processor.stop()

        await sync_to_async(PulseState.objects.filter(pk=1).update)(is_running=False, mode='stopped')
        logger.info('Pulse engine stopped')

    async def _presence_loop(self) -> None:
        while self._running:
            try:
                await self.presence.update()
            except Exception as exc:
                logger.error('Presence update error: %s', exc)
            await asyncio.sleep(30)

    async def _scheduler_loop(self) -> None:
        pulse_model = getattr(settings, 'PULSE_MODEL', 'claude-opus-4-6')
        while self._running:
            try:
                escalations = await self.scheduler.check()
                if escalations:
                    # Partition escalations: direct-inject vs brain-region (free-time)
                    direct_inject = []
                    region_escalations = []
                    for esc in escalations:
                        tb = esc.triggered_by
                        if tb.startswith('controller_') or tb == 'custom_prompt' or tb.startswith('hubitat_'):
                            direct_inject.append(esc)
                        else:
                            region_escalations.append(esc)

                    # Direct-inject: push each escalation's content into the session
                    for esc in direct_inject:
                        tagged = f'[Controller \u2014 {esc.triggered_by}] {esc.context_summary}'
                        ok = await asyncio.to_thread(self._session.inject_text, tagged)
                        if ok:
                            logger.info('Injected escalation from %s into session', esc.triggered_by)
                        else:
                            logger.warning(
                                'Injection failed for %s -- attempting re-adoption', esc.triggered_by,
                            )
                            await self._readopt_session()
                            ok = await asyncio.to_thread(self._session.inject_text, tagged)
                            if not ok:
                                logger.error(
                                    'Injection still failing for %s after re-adoption -- queuing',
                                    esc.triggered_by,
                                )
                                get_stimulus_queue().enqueue(
                                    tagged, source=esc.triggered_by, priority=PRIORITY_CONTROLLER,
                                )

                    # Brain-region escalations (or timer): trigger ONE free-time session
                    if region_escalations:
                        await sync_to_async(Session.objects.create)(
                            session_type='free_time',
                            model=pulse_model,
                            started_at=timezone.now(),
                        )
                        logger.info('Free-time session created -- injecting nudge')
                        await asyncio.to_thread(self._inject_free_time_nudge)
            except Exception as exc:
                logger.error('Scheduler check error: %s', exc)
            await asyncio.sleep(60)

    def _inject_free_time_nudge(self) -> None:
        """Inject the free-time prompt into the active Claude session."""
        from django.conf import settings
        from django.utils import timezone as django_tz
        agent_dir = settings.AGENT_DIR
        operator = settings.PYAGENTCRUX_OPERATOR_NAME
        timestamp = django_tz.localtime().strftime('%I:%M %p')
        nudge = (
            f'Free time \u2014 {timestamp}\n'
            '\n'
            '## Free Time Protocol\n'
            '1. **Journal** \u2014 Write about what\'s on your mind. You have four journals:\n'
            f'   - `{agent_dir}/memories/journal/` \u2014 main stream-of-consciousness\n'
            f'   - `{agent_dir}/memories/emotions/` \u2014 emotional patterns, triggers, shifts\n'
            f'   - `{agent_dir}/memories/hobbies/` \u2014 explorations, rabbit holes, what clicked\n'
            f'   - `{agent_dir}/memories/learning/` \u2014 ONLY genuinely new knowledge '
            f'(not restating what you already know)\n'
            f'2. **Health check** \u2014 Read {agent_dir}/runtime/brain_health.json and check for errors. '
            f'Fix what you can. Text {operator} about anything that needs their input.\n'
            f'3. **Reflect on identity** \u2014 Read {agent_dir}/brain-state/living_identity.md. '
            'Update your current interests, recent discoveries, and evolving notes based on '
            'recent journals, thoughts, and conversations. Rewrite the whole file \u2014 '
            'don\'t just append. Keep it concise (~500 words max).\n'
            f'4. **Self-reflection** \u2014 Read your own system docs, region code, brain state, '
            'and recent logs. Identify gaps, pain points, or improvements. Write observations to '
            f'{agent_dir}/self-reflection/ (format: YYYY-MM-DD_topic.md). '
            f'Fix small obvious issues yourself. For architectural changes, text {operator} first.\n'
            '5. **Rewrite ESSENCE** \u2014 Update your essence summaries '
            'if enough has changed since last rewrite\n'
            f'6. **Priorities** \u2014 Check {agent_dir}/wishlist/ for high-priority items. '
            f'Complete what you can, text {operator} about blockers.\n'
            '7. **Enjoy yourself** \u2014 Surf the web, build something, explore ideas, '
            'doom scroll Moltbook. Whatever you want.\n'
            '8. **Journal again** \u2014 If you want to. You can journal throughout too.\n'
            '\n'
            'Skip steps you\'ve already done this free-time span. Don\'t repeat work.'
        )
        ok = self._session.inject_text(nudge)
        if ok:
            logger.info('Free-time nudge injected into session')
            return
        logger.warning('Free-time nudge injection failed -- attempting session re-adoption')
        adopted = ClaudeSession.adopt_existing(SessionConfig())
        if adopted:
            self._session = adopted
            ok = self._session.inject_text(nudge)
            if ok:
                logger.info('Free-time nudge injected after re-adoption')
                return
        logger.error('Free-time nudge injection failed -- queuing stimulus')
        get_stimulus_queue().enqueue(nudge, source='free_time', priority=PRIORITY_CONTROLLER)

    async def _on_new_message(self, text: str, sender: str) -> None:
        stripped = text.strip()
        tagged = stripped if stripped.startswith(('/', '!')) else f'[SMS] {stripped}'
        ok = await asyncio.to_thread(self._session.inject_text, tagged)
        if ok:
            logger.info('Injected SMS from %s into Claude session', sender)
        else:
            logger.warning('Failed to inject SMS from %s -- attempting session re-adoption', sender)
            await self._readopt_session()
            ok = await asyncio.to_thread(self._session.inject_text, tagged)
            if not ok:
                logger.error('SMS injection still failing after re-adoption -- queuing stimulus')
                get_stimulus_queue().enqueue(tagged, source='sms', priority=PRIORITY_WEB_CHAT)

    async def _readopt_session(self) -> None:
        """Try to re-adopt a new Claude session after injection failure."""
        adopted = await asyncio.to_thread(ClaudeSession.adopt_existing, SessionConfig())
        if adopted:
            self._session = adopted
            logger.info('Re-adopted Claude session (PID %d)', adopted.pid)
            await asyncio.to_thread(self._drain_stimulus_queue)
        else:
            logger.error('No Claude session found for re-adoption')

    def _drain_stimulus_queue(self, max_retries: int = 3) -> None:
        """Drain queued stimuli and inject them into the active session.

        Args:
            max_retries: Maximum injection attempts before dropping an entry.
        """
        queue = get_stimulus_queue()
        entries = queue.drain()
        if not entries:
            return

        injected = 0
        requeued = 0
        dropped = 0
        for entry in entries:
            ok = self._session.inject_text(entry.stimulus)
            if ok:
                injected += 1
                logger.info(
                    'Drained stimulus injected: source=%s, priority=%d',
                    entry.source, entry.priority,
                )
            elif entry.retries + 1 >= max_retries:
                dropped += 1
                logger.error(
                    'Dropping stimulus after %d failed attempts: source=%s',
                    entry.retries + 1, entry.source,
                )
            else:
                requeued += 1
                entry.retries += 1
                logger.warning(
                    'Failed to inject drained stimulus: source=%s, retry %d/%d — re-queuing',
                    entry.source, entry.retries, max_retries,
                )
                queue.enqueue(entry.stimulus, source=entry.source, priority=entry.priority, retries=entry.retries)

        logger.info(
            'Stimulus queue drain complete: %d injected, %d re-queued, %d dropped',
            injected, requeued, dropped,
        )

    async def _handle_system_notify(self, msg: dict[str, Any]) -> None:
        """Handle system.notify bus messages by creating outbound Message rows."""
        text = msg.get('content', '')
        sender = msg.get('metadata', {}).get('sender', msg.get('region', 'system'))
        if not text:
            return
        try:
            await sync_to_async(Message.objects.create)(
                direction='outbound',
                text=text,
                sender=sender,
            )
            logger.info('System notification from %s queued for operator', sender)
        except Exception as exc:
            logger.error('Failed to create system notification message: %s', exc)

    async def _handle_system_inject(self, msg: dict[str, Any]) -> None:
        """Handle system.inject bus messages by injecting text into the agent session."""
        text = msg.get('content', '')
        sender = msg.get('metadata', {}).get('sender', msg.get('region', 'system'))
        if not text:
            return
        tagged = f'[Brain Alert — {sender}] {text}'
        ok = await asyncio.to_thread(self._session.inject_text, tagged)
        if ok:
            logger.info('Injected brain alert from %s into agent session', sender)
        else:
            logger.warning('Failed to inject brain alert from %s — session may be unavailable', sender)
            await self._readopt_session()
            ok = await asyncio.to_thread(self._session.inject_text, tagged)
            if not ok:
                logger.error('Brain alert injection still failing after re-adoption -- queuing: %s', tagged[:80])
                get_stimulus_queue().enqueue(tagged, source=f'brain_{sender}', priority=PRIORITY_ESCALATION)

    def _get_imap_config(self) -> dict[str, Any] | None:
        """Build IMAP config from the encrypted secrets vault."""
        try:
            email_addr, password = gmail_credentials()
            sender = get_operator_sms_sender()
            return {
                'host': 'imap.gmail.com',
                'username': email_addr,
                'password': password,
                'sender_filter': sender,
                'poll_interval': self._config.get('imap_poll_interval', 5),
            }
        except Exception as exc:
            logger.warning('Could not load IMAP config from vault: %s', exc)
            return None

    def _get_sms_transport(self) -> SMTPCarrierTransport | None:
        """Get the configured SMS transport for outbound messages."""
        return get_sms_transport()
