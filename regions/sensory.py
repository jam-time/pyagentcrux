"""Sensory cortex -- signal collection region.

Only runs in full mode. Watches SMS inbox, console activity, pulse state,
and Hubitat smart home sensors to publish signal summaries to the bus.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from typing import Any

from apps.brain.protocols import HubitatPoller
from apps.brain.region import BaseRegion
from apps.pulse.services import (
    get_console_activity_status,
    get_latest_inbox_id,
    get_new_inbound_messages,
    get_pulse_status_summary,
)

logger = logging.getLogger(__name__)

_DEFAULT_ESCALATION_SMS = 0.8
_DEFAULT_ESCALATION_CONSOLE_ACTIVE = 0.4
_DEFAULT_ESCALATION_MOTION = 0.55
_DEFAULT_ESCALATION_CONTACT_OPEN = 0.45
_DEFAULT_ESCALATION_IDLE = 0.1
_DEFAULT_MOTION_STUCK_SECONDS = 15 * 60
_DEFAULT_SENSOR_NO_CHANGE_SECONDS = 7 * 24 * 3600
_DEFAULT_BATTERY_ALERT_COOLDOWN = 24 * 3600

DEVICE_LABELS = {
    'Garage Lights': 'Workshop',
    'Garage Lightswitch': 'Workshop switch',
}


def check_sensor_battery(
    label: str,
    value: str,
    now: float,
    history: dict,
    no_change_seconds: int,
    cooldown: int,
) -> tuple[dict, str | None]:
    """Check if a sensor needs a battery alert.

    Args:
        label: Device label string.
        value: Current sensor value.
        now: Current timestamp (seconds since epoch).
        history: Previous history dict for this sensor (value, since, alerted).
        no_change_seconds: Threshold in seconds before considering a sensor stuck.
        cooldown: Minimum seconds between battery alerts.

    Returns:
        Tuple of (updated_history, alert_text_or_None).
    """
    last_value = history.get('value')
    since = history.get('since', now)
    last_alerted = history.get('alerted', 0.0)

    if last_value != value:
        return {'value': value, 'since': now, 'alerted': last_alerted}, None

    stuck_duration = now - since
    if stuck_duration > no_change_seconds and (now - last_alerted) > cooldown:
        days = stuck_duration / 86400
        updated = {'value': value, 'since': since, 'alerted': now}
        alert = (
            f'Hey, the {label} sensor hasn\'t changed state in {days:.0f} days '
            f'(stuck at "{value}") -- battery might be dead!'
        )
        return updated, alert

    return {'value': value, 'since': since, 'alerted': last_alerted}, None


def detect_presence_arrival(
    current_motion: dict[str, str],
    last_motion: dict[str, str],
    away_since: float | None,
    last_arrival_fire: float,
    now: float,
) -> tuple[bool, float | None]:
    """Pure presence detection logic.

    Args:
        current_motion: Map of device label to motion state ('active'/'inactive').
        last_motion: Previous motion states (empty dict on first poll).
        away_since: Timestamp when all sensors went inactive, or None.
        last_arrival_fire: Timestamp of last arrival event fire.
        now: Current timestamp.

    Returns:
        Tuple of (arrived, new_away_since).
    """
    was_first_poll = not last_motion

    any_activated = any(
        last_motion.get(label) == 'inactive' and state == 'active'
        for label, state in current_motion.items()
    )

    all_inactive = all(v == 'inactive' for v in current_motion.values())
    any_active = any(v == 'active' for v in current_motion.values())

    if all_inactive and away_since is None:
        return False, now

    if any_active:
        if (
            any_activated
            and not was_first_poll
            and away_since is not None
            and (now - away_since) > 300
            and (now - last_arrival_fire) > 1800
        ):
            return True, None
        return False, None

    return False, away_since


def parse_hubitat_devices(
    devices: list[dict],
    device_labels: dict[str, str],
    thresholds: dict[str, float],
) -> tuple[list[str], float, dict]:
    """Parse raw Hubitat devices into signals, escalation, and state snapshot.

    Handles contact, motion, and switch device types. Does NOT handle controller
    matching or battery checks -- those are handled by the caller.

    Args:
        devices: Raw device dicts from Hubitat API.
        device_labels: Map of device label to display label.
        thresholds: Dict with keys 'escalation_motion', 'escalation_contact_open',
            and 'motion_stuck_seconds'.

    Returns:
        Tuple of (signals, max_escalation, state_snapshot).
    """
    signals: list[str] = []
    max_esc = 0.0
    state_snapshot: dict = {}
    esc_motion = thresholds.get('escalation_motion', _DEFAULT_ESCALATION_MOTION)
    esc_contact = thresholds.get('escalation_contact_open', _DEFAULT_ESCALATION_CONTACT_OPEN)
    motion_stuck_seconds = thresholds.get('motion_stuck_seconds', _DEFAULT_MOTION_STUCK_SECONDS)

    for device in devices:
        label = device.get('label', 'Unknown')
        attrs_raw = device.get('attributes', {})
        if isinstance(attrs_raw, dict):
            attrs = {k: v for k, v in attrs_raw.items() if v is not None}
        else:
            attrs = {a['name']: a['currentValue'] for a in attrs_raw if a.get('currentValue') is not None}

        device_age_seconds: float | None = None
        device_date_str = device.get('date', '')
        if device_date_str and isinstance(device_date_str, str):
            try:
                dt = datetime.strptime(device_date_str, '%Y-%m-%dT%H:%M:%S%z')
                device_age_seconds = (datetime.now(UTC) - dt).total_seconds()
            except ValueError:
                logger.debug('Unparseable device date for %s: %r', label, device_date_str)

        display_label = device_labels.get(label, label)

        if 'contact' in attrs:
            val = str(attrs['contact'])
            state_snapshot[display_label] = {'type': 'contact', 'value': val}
            if val == 'open':
                signals.append(f'{display_label}: open')
                max_esc = max(max_esc, esc_contact)
            else:
                signals.append(f'{display_label}: closed')

        elif 'motion' in attrs:
            val = str(attrs['motion'])
            stale = (
                val == 'active'
                and device_age_seconds is not None
                and device_age_seconds > motion_stuck_seconds
            )
            if stale:
                state_snapshot[display_label] = {'type': 'motion', 'value': 'stale'}
            else:
                state_snapshot[display_label] = {'type': 'motion', 'value': val}
                if val == 'active':
                    signals.append(f'{display_label}: motion')
                    max_esc = max(max_esc, esc_motion)

        elif 'switch' in attrs:
            val = str(attrs['switch'])
            state_snapshot[display_label] = {'type': 'switch', 'value': val}
            if val == 'on':
                signals.append(f'{display_label}: on')

    return signals, max_esc, state_snapshot


class _DefaultHubitatPoller:
    """Wraps the existing urllib-based Hubitat polling."""

    def __init__(self, base_url: str, token: str) -> None:
        self._base_url = base_url
        self._token = token

    def poll_devices(self) -> list[dict]:
        """Poll all Hubitat devices via the Maker API."""
        url = f'{self._base_url}/devices/all?access_token={self._token}'
        try:
            with urllib.request.urlopen(url, timeout=5.0) as resp:  # noqa: S310
                return json.loads(resp.read())
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
            # Log without the URL to avoid leaking the access token
            logger.warning('Hubitat poll failed for %s/devices/all: %s', self._base_url, e)
            return []


class SensoryCortex(BaseRegion):

    name = 'sensory'
    default_tick_interval = 30.0
    requires_model = False
    modes = ('full',)

    def __init__(
        self,
        model: Any,
        gpu_device: str,
        bus: Any,
        config: dict[str, Any],
        hubitat_poller: HubitatPoller | None = None,
    ) -> None:
        super().__init__(model=model, gpu_device=gpu_device, bus=bus, config=config)
        self._hubitat_poller = hubitat_poller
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
        self._hubitat_controllers: list[dict] = []
        self._arrival_controller: dict | None = None
        self._controller_switch_states: dict[str, str] = {}
        self._last_motion_states: dict[str, str] = {}
        self._presence_away_since: float | None = None
        self._last_arrival_fire: float = 0.0
        self._pending_battery_alerts: list[str] = []

    async def on_start(self) -> None:
        controllers = self._config.get('controllers') or []
        self._hubitat_controllers = [c for c in controllers if c.get('source') == 'hubitat']
        self._arrival_controller = next((c for c in controllers if c.get('source') == 'presence'), None)
        state = await self.load_state()
        self._sensor_history = state.get('sensor_history', {})
        self._last_inbox_id = await get_latest_inbox_id()

    async def _check_inbox(self) -> list[str]:
        texts, new_id = await get_new_inbound_messages(self._last_inbox_id)
        self._last_inbox_id = new_id
        return texts

    async def _check_console_active(self) -> str | None:
        return await get_console_activity_status()

    async def _check_pulse(self) -> str | None:
        return await get_pulse_status_summary()

    async def _check_hubitat(self) -> tuple[list[str], float]:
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

        # Pure parsing for contact/motion/switch signals
        thresholds = {
            'escalation_motion': self._esc_motion,
            'escalation_contact_open': self._esc_contact,
            'motion_stuck_seconds': self._motion_stuck_seconds,
        }
        signals, max_esc, state_snapshot = parse_hubitat_devices(devices, DEVICE_LABELS, thresholds)

        # I/O-dependent processing: battery checks, controller matching, presence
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
        name = ctrl.get('name', 'unknown')
        prompt = ctrl.get('prompt', f'Controller {name} triggered.')
        score = float(ctrl.get('escalation', 0.9))
        await self.publish_escalation(score=score, context=prompt)
        logger.info('Controller escalation fired: %s (score=%.2f)', name, score)

    async def _fire_presence_arrival(self) -> None:
        ctrl = self._arrival_controller
        prompt = ctrl.get('prompt', 'Someone just arrived.') if ctrl else 'Someone just arrived.'
        score = float(ctrl.get('escalation', 0.65)) if ctrl else 0.65
        await self.publish_escalation(score=score, context=prompt)
        self._last_arrival_fire = time.time()
        logger.info('Presence arrival detected -- escalation published')

    async def _save_sensor_state(self, hubitat_snapshot: dict) -> None:
        await self.save_state({
            'hubitat': {'timestamp': time.time(), 'devices': hubitat_snapshot},
            'sensor_history': self._sensor_history,
        })

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        signals: list[str] = []
        max_escalation = self._esc_idle
        self._pending_battery_alerts = []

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

        return self._make_message(
            ' | '.join(signals),
            escalation_score=max_escalation,
            metadata={
                'has_sms': bool(new_sms),
                'console_status': console_status or 'unknown',
                'hubitat_signals': hubitat_signals,
            },
        )
