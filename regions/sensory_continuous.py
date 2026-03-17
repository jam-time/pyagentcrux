"""Continuous sensory cortex -- event-driven signal processing via Mamba SSM.

Replaces tick-based LLM inference with persistent Mamba hidden state that
accumulates sensory context as bus messages arrive and sensor data is polled.
The hidden state IS the sensory memory -- it captures temporal patterns,
anomalies, and environmental rhythms without re-summarizing context each tick.

Key features:
- Processes sensor readings through Mamba immediately as they arrive
- Hidden state accumulates running context of "what's been happening"
- Preserves ALL existing sensory behavior: polling, escalation, battery alerts
- Same bus message format, state persistence, and health reporting
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from apps.brain.continuous_region import ContinuousRegion
from apps.brain.protocols import HubitatPoller
from apps.brain.state_io import save_json_atomic
from apps.pulse.services import (
    get_console_activity_status,
    get_latest_inbox_id,
    get_new_inbound_messages,
    get_pulse_status_summary,
)
from regions.sensory import (
    DEVICE_LABELS,
    _DefaultHubitatPoller,
    check_sensor_battery,
    detect_presence_arrival,
    parse_hubitat_devices,
)

__all__ = ['SensoryContinuous']

logger = logging.getLogger(__name__)

# ── Default thresholds (same as tick-based sensory.py) ─────────────

_DEFAULT_ESCALATION_SMS = 0.8
_DEFAULT_ESCALATION_CONSOLE_ACTIVE = 0.4
_DEFAULT_ESCALATION_MOTION = 0.55
_DEFAULT_ESCALATION_CONTACT_OPEN = 0.45
_DEFAULT_ESCALATION_IDLE = 0.1
_DEFAULT_MOTION_STUCK_SECONDS = 15 * 60
_DEFAULT_SENSOR_NO_CHANGE_SECONDS = 7 * 24 * 3600
_DEFAULT_BATTERY_ALERT_COOLDOWN = 24 * 3600

# ── State persistence path ─────────────────────────────────────────

_STATE_FILENAME = 'sensory_state.json'


class SensoryContinuous(ContinuousRegion):
    """Event-driven sensory region backed by Mamba SSM.

    Processes bus messages and sensor readings through a Mamba model whose
    hidden state accumulates a running context of environmental signals.
    Periodic maintenance ticks poll sensors and publish summaries -- the
    same behavior as the tick-based SensoryCortex.

    Drop-in replacement for SensoryCortex -- produces identical bus messages,
    state format, and dashboard metadata.
    """

    name = 'sensory'
    default_tick_interval = 30.0
    requires_model = False
    is_continuous = True
    modes = ('full',)

    def __init__(
        self,
        model: Any,
        gpu_device: str,
        bus: Any,
        config: dict[str, Any],
        hubitat_poller: HubitatPoller | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, gpu_device, bus, config, **kwargs)
        self._hubitat_poller = hubitat_poller

        # Sensor state -- same as tick-based sensory
        self._last_inbox_id: int = 0
        self._sensor_history: dict[str, dict] = {}
        self._esc_sms: float = self._thresholds.get('escalation_sms', _DEFAULT_ESCALATION_SMS)
        self._esc_console: float = self._thresholds.get('escalation_console_active', _DEFAULT_ESCALATION_CONSOLE_ACTIVE)
        self._esc_motion: float = self._thresholds.get('escalation_motion', _DEFAULT_ESCALATION_MOTION)
        self._esc_contact: float = self._thresholds.get('escalation_contact_open', _DEFAULT_ESCALATION_CONTACT_OPEN)
        self._esc_idle: float = self._thresholds.get('escalation_idle', _DEFAULT_ESCALATION_IDLE)
        self._motion_stuck_seconds: int = int(
            self._thresholds.get('motion_stuck_seconds', _DEFAULT_MOTION_STUCK_SECONDS),
        )
        self._sensor_no_change_seconds: int = int(
            self._thresholds.get('sensor_no_change_seconds', _DEFAULT_SENSOR_NO_CHANGE_SECONDS),
        )
        self._battery_alert_cooldown: int = int(
            self._thresholds.get('battery_alert_cooldown', _DEFAULT_BATTERY_ALERT_COOLDOWN),
        )

        # Controller state -- same as tick-based sensory
        self._hubitat_controllers: list[dict] = []
        self._arrival_controller: dict | None = None
        self._controller_switch_states: dict[str, str] = {}
        self._last_motion_states: dict[str, str] = {}
        self._presence_away_since: float | None = None
        self._last_arrival_fire: float = 0.0
        self._pending_battery_alerts: list[str] = []

        # Track last sensor summary for bus publishing
        self._last_signals: list[str] = []
        self._last_escalation: float = self._esc_idle

    # ── Lifecycle ─────────────────────────────────────────────────────

    async def on_start(self) -> None:
        """Load Mamba model, restore sensor state and inbox ID."""
        await super().on_start()

        controllers = self._config.get('controllers') or []
        self._hubitat_controllers = [c for c in controllers if c.get('source') == 'hubitat']
        self._arrival_controller = next((c for c in controllers if c.get('source') == 'presence'), None)

        state = await self.load_state()
        self._sensor_history = state.get('sensor_history', {})
        self._last_inbox_id = await get_latest_inbox_id()

        logger.info(
            'SensoryContinuous initialized: inbox_id=%d, sensor_history_keys=%d',
            self._last_inbox_id, len(self._sensor_history),
        )

    # ── Sensor polling (identical to tick-based SensoryCortex) ────────

    async def _check_inbox(self) -> list[str]:
        """Check for new inbound SMS messages."""
        texts, new_id = await get_new_inbound_messages(self._last_inbox_id)
        self._last_inbox_id = new_id
        return texts

    async def _check_console_active(self) -> str | None:
        """Check console activity status."""
        return await get_console_activity_status()

    async def _check_pulse(self) -> str | None:
        """Check pulse daemon status."""
        return await get_pulse_status_summary()

    async def _check_hubitat(self) -> tuple[list[str], float]:
        """Poll Hubitat devices and process signals.

        Returns:
            Tuple of (signal_strings, max_escalation_score).
        """
        poller = self._hubitat_poller
        if poller is None:
            hubitat_cfg = self._config.get('hubitat') or {}
            hubitat_url = (hubitat_cfg.get('url') or '').rstrip('/')
            hubitat_token = hubitat_cfg.get('token') or ''
            if not hubitat_url or not hubitat_token:
                return [], 0.0
            poller = _DefaultHubitatPoller(hubitat_url, hubitat_token)

        devices = await asyncio.to_thread(poller.poll_devices)
        if not devices:
            return [], 0.0

        thresholds = {
            'escalation_motion': self._esc_motion,
            'escalation_contact_open': self._esc_contact,
            'motion_stuck_seconds': self._motion_stuck_seconds,
        }
        signals, max_esc, state_snapshot = parse_hubitat_devices(devices, DEVICE_LABELS, thresholds)

        now = time.time()
        motion_states: dict[str, str] = {}

        for device in devices:
            label = device.get('label', 'Unknown')
            attrs_raw = device.get('attributes', {})
            if isinstance(attrs_raw, dict):
                attrs = {k: v for k, v in attrs_raw.items() if v is not None}
            else:
                attrs = {a['name']: a['currentValue'] for a in attrs_raw if a.get('currentValue') is not None}

            if 'contact' in attrs:
                self._check_sensor_battery(label, str(attrs['contact']), now)
            elif 'motion' in attrs:
                val = str(attrs['motion'])
                self._check_sensor_battery(label, val, now)
                display_label = DEVICE_LABELS.get(label, label)
                snap = state_snapshot.get(display_label, {})
                if snap.get('value') != 'stale':
                    motion_states[label] = val
            elif 'switch' in attrs:
                val = str(attrs['switch'])
                matched_ctrl = self._match_controller(label, 'switch', val)
                if matched_ctrl:
                    ctrl_key = matched_ctrl.get('name', label)
                    prev_state = self._controller_switch_states.get(ctrl_key)
                    self._controller_switch_states[ctrl_key] = val
                    if prev_state is not None and prev_state != val:
                        esc = float(matched_ctrl.get('escalation', 0.9))
                        await self._fire_controller_escalation(matched_ctrl)
                        signals.append(f'{ctrl_key} triggered')
                        max_esc = max(max_esc, esc)

        if motion_states and self._detect_presence_arrival(motion_states):
            await self._fire_presence_arrival()

        await self._save_sensor_state(state_snapshot)
        return signals, max_esc

    def _check_sensor_battery(self, label: str, current_value: str, now: float) -> None:
        """Check if a sensor needs a battery alert."""
        history = self._sensor_history.get(label, {})
        updated, alert = check_sensor_battery(
            label=label,
            value=current_value,
            now=now,
            history=history,
            no_change_seconds=self._sensor_no_change_seconds,
            cooldown=self._battery_alert_cooldown,
        )
        self._sensor_history[label] = updated
        if alert:
            self._pending_battery_alerts.append(alert)

    def _detect_presence_arrival(self, current_motion_states: dict[str, str]) -> bool:
        """Check if someone just arrived based on motion transitions."""
        now = time.time()
        arrived, new_away_since = detect_presence_arrival(
            current_motion=current_motion_states,
            last_motion=self._last_motion_states,
            away_since=self._presence_away_since,
            last_arrival_fire=self._last_arrival_fire,
            now=now,
        )
        self._presence_away_since = new_away_since
        self._last_motion_states = dict(current_motion_states)
        return arrived

    def _match_controller(self, device_label: str, attr: str, value: str) -> dict | None:
        """Match a device event against configured Hubitat controllers."""
        label_lower = device_label.lower()
        for ctrl in self._hubitat_controllers:
            trigger = ctrl.get('trigger', {})
            if trigger.get('attribute') != attr:
                continue
            if trigger.get('value') != value:
                continue
            device_match = trigger.get('device_match', '').lower()
            if device_match and device_match not in label_lower:
                continue
            return ctrl
        return None

    async def _fire_controller_escalation(self, ctrl: dict) -> None:
        """Fire an escalation for a matched controller event."""
        name = ctrl.get('name', 'unknown')
        prompt = ctrl.get('prompt', f'Controller {name} triggered.')
        score = float(ctrl.get('escalation', 0.9))
        await self.publish_escalation(score=score, context=prompt)
        logger.info('Controller escalation fired: %s (score=%.2f)', name, score)

    async def _fire_presence_arrival(self) -> None:
        """Fire an escalation for detected presence arrival."""
        ctrl = self._arrival_controller
        prompt = ctrl.get('prompt', 'Someone just arrived.') if ctrl else 'Someone just arrived.'
        score = float(ctrl.get('escalation', 0.65)) if ctrl else 0.65
        await self.publish_escalation(score=score, context=prompt)
        self._last_arrival_fire = time.time()
        logger.info('Presence arrival detected -- escalation published')

    async def _save_sensor_state(self, hubitat_snapshot: dict) -> None:
        """Persist sensor state to the database."""
        await self.save_state({
            'hubitat': {'timestamp': time.time(), 'devices': hubitat_snapshot},
            'sensor_history': self._sensor_history,
        })

    # ── Event-driven processing ──────────────────────────────────────

    async def _on_bus_event(self, message: dict[str, Any]) -> None:
        """Process a bus message through Mamba to accumulate sensory context.

        Every bus message is formatted as text and fed through the Mamba model.
        The hidden state captures temporal patterns across all incoming signals
        without needing to re-summarize context each tick.

        Args:
            message: A bus message dict with region, content, timestamp,
                     escalation_score, and metadata keys.
        """
        region = message.get('region', '')
        content = message.get('content', '')
        meta = message.get('metadata', {})

        # Skip our own messages and heartbeats to avoid feedback loops
        if region == self.name or meta.get('heartbeat'):
            return

        # Format the bus message as text for Mamba input
        text = f'[{region}] {content}'
        escalation = message.get('escalation_score', 0.0)
        if escalation > 0.0:
            text += f' (escalation: {escalation:.2f})'

        # Forward through Mamba -- hidden state accumulates context
        await self._forward(text)

    async def _maintenance_tick(self) -> None:
        """Periodic maintenance: poll sensors, process through Mamba, publish.

        This replaces the tick-based _process() -- runs every maintenance_interval
        seconds (default 30s). Polls all sensor sources, formats the combined
        signal summary, feeds it through Mamba for context accumulation, and
        publishes the result to the bus.
        """
        signals: list[str] = []
        max_escalation = self._esc_idle
        self._pending_battery_alerts = []

        # Poll all sensor sources (same as tick-based _process)
        new_sms = await self._check_inbox()
        if new_sms:
            signals.append(f'New SMS from {self._config["operator_name"]}: {len(new_sms)} message(s)')
            for msg in new_sms[-3:]:
                preview = msg[:80] + '...' if len(msg) > 80 else msg
                signals.append(f'  -> "{preview}"')
            max_escalation = max(max_escalation, self._esc_sms)

        console_status = await self._check_console_active()
        if console_status == 'active':
            signals.append(f'{self._config["operator_name"]} is at the console (recent activity)')
            max_escalation = max(max_escalation, self._esc_console)
        elif console_status == 'recent':
            signals.append(f'{self._config["operator_name"]} was recently at console (within 5 min)')
            max_escalation = max(max_escalation, self._esc_console * 0.5)

        pulse_status = await self._check_pulse()
        if pulse_status:
            signals.append(f'Heartbeat: {pulse_status}')

        hubitat_signals, hubitat_esc = await self._check_hubitat()
        if hubitat_signals:
            signals.append('Home: ' + ', '.join(hubitat_signals))
            max_escalation = max(max_escalation, hubitat_esc)

        for alert in self._pending_battery_alerts:
            await self.notify_operator(alert)

        if not signals:
            signals.append('Environment quiet. No new signals.')

        # Feed the combined sensor summary through Mamba for context accumulation
        summary_text = ' | '.join(signals)
        await self._forward(summary_text)

        # Persist state and update tracking
        self._last_signals = signals
        self._last_escalation = max_escalation

        # Publish to bus -- same format as tick-based sensory
        await self._bus.publish(
            region=self.name,
            content=summary_text,
            escalation_score=max_escalation,
            metadata={
                'has_sms': bool(new_sms),
                'console_status': console_status or 'unknown',
                'hubitat_signals': hubitat_signals,
            },
        )

        # Persist sensory state to JSON file
        from django.conf import settings

        state_path = settings.AGENT_STATE_DIR / _STATE_FILENAME
        state_data = {
            'signals': signals,
            'escalation': max_escalation,
            'last_updated': time.time(),
        }
        try:
            await asyncio.to_thread(save_json_atomic, state_path, state_data)
        except OSError as e:
            logger.warning('Failed to write %s: %s', _STATE_FILENAME, e)

        # Parent handles checkpoint + heartbeat
        await super()._maintenance_tick()
