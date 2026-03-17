"""Tests for the SensoryCortex brain region — pure functions and integration."""
from __future__ import annotations

import json
import time
import urllib.error
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from regions.sensory import (
    SensoryCortex,
    _DefaultHubitatPoller,
    check_sensor_battery,
    detect_presence_arrival,
    parse_hubitat_devices,
)


def _make_sensory(
    agent_config: dict[str, Any],
    mock_bus: Any,
    mock_inference: AsyncMock,
    thresholds: dict[str, Any] | None = None,
) -> SensoryCortex:
    """Build a SensoryCortex with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['sensory'] = thresholds or {}
    return SensoryCortex(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)


@pytest.mark.django_db
class TestSensory:

    async def test_stimulus_parsing(self, agent_config, mock_bus, mock_inference):
        """_process should combine signals into a pipe-delimited content string."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)

        with patch.object(region, '_check_inbox', new_callable=AsyncMock, return_value=['Hello!']), \
             patch.object(region, '_check_console_active', new_callable=AsyncMock, return_value='active'), \
             patch.object(region, '_check_pulse', new_callable=AsyncMock, return_value='running'), \
             patch.object(region, '_check_hubitat', new_callable=AsyncMock, return_value=([], 0.0)), \
             patch.object(region, 'save_state', new_callable=AsyncMock):

            result = await region._process([])

        assert result is not None
        assert result['region'] == 'sensory'
        content = result['content']
        assert 'SMS' in content or 'message' in content
        assert 'console' in content
        assert result['metadata']['has_sms'] is True

    async def test_escalation_scoring(self, agent_config, mock_bus, mock_inference):
        """SMS should produce higher escalation than idle state."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)

        # With SMS
        with patch.object(region, '_check_inbox', new_callable=AsyncMock, return_value=['Hey']), \
             patch.object(region, '_check_console_active', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_pulse', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_hubitat', new_callable=AsyncMock, return_value=([], 0.0)), \
             patch.object(region, 'save_state', new_callable=AsyncMock):

            result_sms = await region._process([])

        # Without SMS
        with patch.object(region, '_check_inbox', new_callable=AsyncMock, return_value=[]), \
             patch.object(region, '_check_console_active', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_pulse', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_hubitat', new_callable=AsyncMock, return_value=([], 0.0)), \
             patch.object(region, 'save_state', new_callable=AsyncMock):

            result_idle = await region._process([])

        assert result_sms['escalation_score'] > result_idle['escalation_score']

    def test_sensor_staleness_detection(self, agent_config, mock_bus, mock_inference):
        """_check_sensor_battery should flag sensors stuck for too long."""
        region = _make_sensory(agent_config, mock_bus, mock_inference, thresholds={
            'sensor_no_change_seconds': 100,
            'battery_alert_cooldown': 50,
        })
        now = time.time()
        label = 'Front Door'

        # Seed history: sensor stuck at 'closed' for 200 seconds
        region._sensor_history[label] = {
            'value': 'closed',
            'since': now - 200,
            'alerted': 0.0,
        }

        region._check_sensor_battery(label, 'closed', now)
        assert len(region._pending_battery_alerts) == 1
        assert 'Front Door' in region._pending_battery_alerts[0]

    def test_threshold_config_loading(self, agent_config, mock_bus, mock_inference):
        """Thresholds from config should override defaults."""
        thresholds = {
            'escalation_sms': 0.9,
            'escalation_console_active': 0.5,
            'motion_stuck_seconds': 1200,
        }
        region = _make_sensory(agent_config, mock_bus, mock_inference, thresholds=thresholds)

        assert region._esc_sms == 0.9
        assert region._esc_console == 0.5
        assert region._motion_stuck_seconds == 1200


class TestCheckSensorBattery:
    """Tests for the pure check_sensor_battery function."""

    def test_new_value_resets_history(self):
        """When value changes, history resets with new 'since' timestamp."""
        now = 1000.0
        history = {'value': 'open', 'since': 500.0, 'alerted': 0.0}

        updated, alert = check_sensor_battery(
            label='Front Door', value='closed', now=now,
            history=history, no_change_seconds=600, cooldown=3600,
        )

        assert alert is None
        assert updated['value'] == 'closed'
        assert updated['since'] == now
        # alerted timestamp preserved from previous history
        assert updated['alerted'] == 0.0

    def test_unchanged_within_threshold_no_alert(self):
        """Value unchanged but within no_change_seconds produces no alert."""
        now = 1000.0
        history = {'value': 'closed', 'since': 800.0, 'alerted': 0.0}

        updated, alert = check_sensor_battery(
            label='Front Door', value='closed', now=now,
            history=history, no_change_seconds=600, cooldown=3600,
        )

        assert alert is None
        assert updated['value'] == 'closed'
        assert updated['since'] == 800.0

    def test_unchanged_beyond_threshold_alert_generated(self):
        """Value unchanged beyond no_change_seconds triggers a battery alert."""
        now = 10000.0
        history = {'value': 'closed', 'since': 100.0, 'alerted': 0.0}

        updated, alert = check_sensor_battery(
            label='Front Door', value='closed', now=now,
            history=history, no_change_seconds=600, cooldown=3600,
        )

        assert alert is not None
        assert 'Front Door' in alert
        assert 'battery' in alert.lower()
        assert updated['alerted'] == now

    def test_cooldown_prevents_repeated_alerts(self):
        """Alert not re-fired within cooldown period even if still stuck."""
        now = 2000.0
        # Already alerted at t=1500, cooldown=3600
        history = {'value': 'closed', 'since': 100.0, 'alerted': 1500.0}

        updated, alert = check_sensor_battery(
            label='Front Door', value='closed', now=now,
            history=history, no_change_seconds=600, cooldown=3600,
        )

        assert alert is None
        assert updated['alerted'] == 1500.0  # not updated

    def test_cooldown_expired_allows_new_alert(self):
        """After cooldown expires, a new alert fires."""
        now = 10000.0
        history = {'value': 'closed', 'since': 100.0, 'alerted': 1000.0}

        updated, alert = check_sensor_battery(
            label='Garage', value='closed', now=now,
            history=history, no_change_seconds=600, cooldown=3600,
        )

        assert alert is not None
        assert 'Garage' in alert
        assert updated['alerted'] == now


class TestDetectPresenceArrival:
    """Tests for the pure detect_presence_arrival function."""

    def test_first_poll_never_triggers_arrival(self):
        """First poll (empty last_motion) should never trigger arrival."""
        current = {'Hallway': 'active', 'Kitchen': 'inactive'}

        arrived, away_since = detect_presence_arrival(
            current_motion=current,
            last_motion={},
            away_since=None,
            last_arrival_fire=0.0,
            now=1000.0,
        )

        assert arrived is False

    def test_transition_from_inactive_to_active_after_long_absence(self):
        """Transition from all inactive to active after >300s away triggers arrival."""
        now = 5000.0
        current = {'Hallway': 'active'}
        last = {'Hallway': 'inactive'}

        arrived, away_since = detect_presence_arrival(
            current_motion=current,
            last_motion=last,
            away_since=now - 600,  # away for 10 min
            last_arrival_fire=0.0,  # last fired long ago, well beyond 1800s cooldown
            now=now,
        )

        assert arrived is True
        assert away_since is None  # cleared on arrival

    def test_arrival_cooldown_prevents_retrigger(self):
        """Arrival won't re-trigger within 1800s of last fire."""
        now = 1000.0
        current = {'Hallway': 'active'}
        last = {'Hallway': 'inactive'}

        arrived, away_since = detect_presence_arrival(
            current_motion=current,
            last_motion=last,
            away_since=now - 600,
            last_arrival_fire=now - 100,  # fired 100s ago, within 1800s cooldown
            now=now,
        )

        assert arrived is False

    def test_short_absence_does_not_trigger(self):
        """Absence shorter than 300s doesn't trigger arrival."""
        now = 1000.0
        current = {'Hallway': 'active'}
        last = {'Hallway': 'inactive'}

        arrived, away_since = detect_presence_arrival(
            current_motion=current,
            last_motion=last,
            away_since=now - 60,  # only 60s away
            last_arrival_fire=0.0,
            now=now,
        )

        assert arrived is False

    def test_all_inactive_sets_away_since(self):
        """When all sensors go inactive, away_since is set to now."""
        now = 1000.0
        current = {'Hallway': 'inactive', 'Kitchen': 'inactive'}
        last = {'Hallway': 'active', 'Kitchen': 'inactive'}

        arrived, away_since = detect_presence_arrival(
            current_motion=current,
            last_motion=last,
            away_since=None,
            last_arrival_fire=0.0,
            now=now,
        )

        assert arrived is False
        assert away_since == now


class TestParseHubitatDevices:
    """Tests for the pure parse_hubitat_devices function."""

    _DEFAULT_THRESHOLDS = {
        'escalation_motion': 0.55,
        'escalation_contact_open': 0.45,
        'motion_stuck_seconds': 900,
    }

    def test_contact_sensor_open(self):
        """Open contact sensor produces signal and escalation."""
        devices = [{'label': 'Front Door', 'attributes': {'contact': 'open'}}]

        signals, esc, snapshot = parse_hubitat_devices(devices, {}, self._DEFAULT_THRESHOLDS)

        assert any('open' in s for s in signals)
        assert esc == pytest.approx(0.45)
        assert snapshot['Front Door']['type'] == 'contact'
        assert snapshot['Front Door']['value'] == 'open'

    def test_contact_sensor_closed(self):
        """Closed contact sensor produces signal but no escalation bump."""
        devices = [{'label': 'Front Door', 'attributes': {'contact': 'closed'}}]

        signals, esc, snapshot = parse_hubitat_devices(devices, {}, self._DEFAULT_THRESHOLDS)

        assert any('closed' in s for s in signals)
        assert esc == 0.0
        assert snapshot['Front Door']['value'] == 'closed'

    def test_motion_sensor_active(self):
        """Active motion sensor produces signal and escalation."""
        devices = [{'label': 'Hallway', 'attributes': {'motion': 'active'}, 'date': ''}]

        signals, esc, snapshot = parse_hubitat_devices(devices, {}, self._DEFAULT_THRESHOLDS)

        assert any('motion' in s for s in signals)
        assert esc == pytest.approx(0.55)
        assert snapshot['Hallway']['value'] == 'active'

    def test_motion_sensor_inactive(self):
        """Inactive motion sensor produces no signal, no escalation."""
        devices = [{'label': 'Hallway', 'attributes': {'motion': 'inactive'}, 'date': ''}]

        signals, esc, snapshot = parse_hubitat_devices(devices, {}, self._DEFAULT_THRESHOLDS)

        assert not any('motion' in s for s in signals)
        assert esc == 0.0
        assert snapshot['Hallway']['value'] == 'inactive'

    def test_motion_sensor_stale(self):
        """Motion sensor active for longer than motion_stuck_seconds is marked stale."""
        from datetime import datetime, timezone

        old_date = datetime(2020, 1, 1, tzinfo=timezone.utc).strftime('%Y-%m-%dT%H:%M:%S%z')
        devices = [{'label': 'Hallway', 'attributes': {'motion': 'active'}, 'date': old_date}]

        signals, esc, snapshot = parse_hubitat_devices(devices, {}, self._DEFAULT_THRESHOLDS)

        # Stale sensors don't produce motion signals
        assert not any('motion' in s for s in signals)
        assert snapshot['Hallway']['value'] == 'stale'

    def test_switch_on(self):
        """Switch 'on' produces signal."""
        devices = [{'label': 'Garage Lights', 'attributes': {'switch': 'on'}}]

        signals, esc, snapshot = parse_hubitat_devices(devices, {'Garage Lights': 'Workshop'}, self._DEFAULT_THRESHOLDS)

        assert any('Workshop' in s and 'on' in s for s in signals)
        assert snapshot['Workshop']['type'] == 'switch'
        assert snapshot['Workshop']['value'] == 'on'

    def test_switch_off(self):
        """Switch 'off' produces no signal."""
        devices = [{'label': 'Garage Lights', 'attributes': {'switch': 'off'}}]

        signals, esc, snapshot = parse_hubitat_devices(devices, {'Garage Lights': 'Workshop'}, self._DEFAULT_THRESHOLDS)

        assert not signals
        assert snapshot['Workshop']['value'] == 'off'

    def test_mixed_devices(self):
        """Multiple device types produce correct combined results."""
        devices = [
            {'label': 'Front Door', 'attributes': {'contact': 'open'}},
            {'label': 'Hallway', 'attributes': {'motion': 'inactive'}, 'date': ''},
            {'label': 'Lamp', 'attributes': {'switch': 'on'}},
        ]

        signals, esc, snapshot = parse_hubitat_devices(devices, {}, self._DEFAULT_THRESHOLDS)

        assert len(signals) == 2  # contact open + switch on
        assert len(snapshot) == 3
        assert esc == pytest.approx(0.45)  # contact open is highest

    def test_empty_device_list(self):
        """Empty device list produces no signals, zero escalation, empty snapshot."""
        signals, esc, snapshot = parse_hubitat_devices([], {}, self._DEFAULT_THRESHOLDS)

        assert signals == []
        assert esc == 0.0
        assert snapshot == {}

    def test_attributes_as_list_format(self):
        """Devices with attributes as list-of-dicts (alternate Hubitat format)."""
        devices = [{
            'label': 'Back Door',
            'attributes': [
                {'name': 'contact', 'currentValue': 'open'},
                {'name': 'battery', 'currentValue': 85},
            ],
        }]

        signals, esc, snapshot = parse_hubitat_devices(devices, {}, self._DEFAULT_THRESHOLDS)

        assert any('open' in s for s in signals)
        assert snapshot['Back Door']['value'] == 'open'

    def test_unparseable_device_date_falls_through(self):
        """Device with an unparseable date string should not crash; motion treated as non-stale."""
        devices = [{'label': 'Hall', 'attributes': {'motion': 'active'}, 'date': 'not-a-date'}]

        signals, esc, snapshot = parse_hubitat_devices(devices, {}, self._DEFAULT_THRESHOLDS)

        # Unparseable date means device_age_seconds is None, so stale=False
        assert any('motion' in s for s in signals)
        assert snapshot['Hall']['value'] == 'active'


class TestDefaultHubitatPoller:
    """Tests for the _DefaultHubitatPoller urllib wrapper."""

    def test_poll_devices_success(self):
        """Successful HTTP response returns parsed JSON device list."""
        fake_devices = [{'label': 'Lamp', 'attributes': {'switch': 'on'}}]
        fake_response = MagicMock()
        fake_response.read.return_value = json.dumps(fake_devices).encode()
        fake_response.__enter__ = MagicMock(return_value=fake_response)
        fake_response.__exit__ = MagicMock(return_value=False)

        poller = _DefaultHubitatPoller('http://hub.local/apps/api/1', 'tok123')

        with patch('regions.sensory.urllib.request.urlopen', return_value=fake_response) as mock_open:
            result = poller.poll_devices()

        mock_open.assert_called_once_with(
            'http://hub.local/apps/api/1/devices/all?access_token=tok123', timeout=5.0,
        )
        assert result == fake_devices

    def test_poll_devices_url_error_returns_empty(self):
        """URLError during poll returns empty list."""
        poller = _DefaultHubitatPoller('http://hub.local/apps/api/1', 'tok123')

        with patch('regions.sensory.urllib.request.urlopen', side_effect=urllib.error.URLError('timeout')):
            result = poller.poll_devices()

        assert result == []

    def test_poll_devices_json_decode_error_returns_empty(self):
        """Malformed JSON from hub returns empty list."""
        fake_response = MagicMock()
        fake_response.read.return_value = b'not json'
        fake_response.__enter__ = MagicMock(return_value=fake_response)
        fake_response.__exit__ = MagicMock(return_value=False)

        poller = _DefaultHubitatPoller('http://hub.local/apps/api/1', 'tok123')

        with patch('regions.sensory.urllib.request.urlopen', return_value=fake_response):
            result = poller.poll_devices()

        assert result == []

    def test_poll_devices_os_error_returns_empty(self):
        """OSError during poll returns empty list."""
        poller = _DefaultHubitatPoller('http://hub.local/apps/api/1', 'tok123')

        with patch('regions.sensory.urllib.request.urlopen', side_effect=OSError('conn refused')):
            result = poller.poll_devices()

        assert result == []


@pytest.mark.django_db
class TestSensoryCheckHubitat:
    """Tests for SensoryCortex._check_hubitat with injected and default pollers."""

    async def test_check_hubitat_with_injected_poller(self, agent_config, mock_bus, mock_inference):
        """Injected poller is used instead of building a default one."""
        fake_poller = MagicMock()
        fake_poller.poll_devices.return_value = [
            {'label': 'Front Door', 'attributes': {'contact': 'open'}},
        ]

        config = {**agent_config}
        config.setdefault('brain', {})
        config['brain'].setdefault('thresholds', {})
        config['brain']['thresholds']['sensory'] = {}
        region = SensoryCortex(
            model=mock_inference, gpu_device='cpu', bus=mock_bus,
            config=config, hubitat_poller=fake_poller,
        )

        with patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch.object(region, 'publish_escalation', new_callable=AsyncMock):
            signals, esc = await region._check_hubitat()

        fake_poller.poll_devices.assert_called_once()
        assert any('open' in s for s in signals)

    async def test_check_hubitat_no_poller_no_config_returns_empty(self, agent_config, mock_bus, mock_inference):
        """No injected poller and no hubitat config returns empty."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)

        signals, esc = await region._check_hubitat()

        assert signals == []
        assert esc == 0.0

    async def test_check_hubitat_no_poller_with_config_builds_default(self, agent_config, mock_bus, mock_inference):
        """When no poller injected but config exists, _DefaultHubitatPoller is built."""
        config = {**agent_config}
        config.setdefault('brain', {})
        config['brain'].setdefault('thresholds', {})
        config['brain']['thresholds']['sensory'] = {}
        config['hubitat'] = {'url': 'http://hub.local/apps/api/1/', 'token': 'tok123'}
        region = SensoryCortex(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)

        with patch('regions.sensory._DefaultHubitatPoller') as MockPoller, \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            MockPoller.return_value.poll_devices.return_value = []
            signals, esc = await region._check_hubitat()

        MockPoller.assert_called_once_with('http://hub.local/apps/api/1', 'tok123')

    async def test_check_hubitat_empty_devices_returns_empty(self, agent_config, mock_bus, mock_inference):
        """Poller returning empty device list yields empty signals."""
        fake_poller = MagicMock()
        fake_poller.poll_devices.return_value = []

        config = {**agent_config}
        config.setdefault('brain', {})
        config['brain'].setdefault('thresholds', {})
        config['brain']['thresholds']['sensory'] = {}
        region = SensoryCortex(
            model=mock_inference, gpu_device='cpu', bus=mock_bus,
            config=config, hubitat_poller=fake_poller,
        )

        signals, esc = await region._check_hubitat()

        assert signals == []
        assert esc == 0.0

    async def test_check_hubitat_controller_switch_change_fires_escalation(
        self, agent_config, mock_bus, mock_inference,
    ):
        """Switch state change matching a controller fires escalation."""
        fake_poller = MagicMock()
        fake_poller.poll_devices.return_value = [
            {'label': 'Panic Button', 'attributes': {'switch': 'on'}},
        ]

        config = {**agent_config}
        config.setdefault('brain', {})
        config['brain'].setdefault('thresholds', {})
        config['brain']['thresholds']['sensory'] = {}
        config['controllers'] = [{
            'source': 'hubitat',
            'name': 'PanicButton',
            'trigger': {'attribute': 'switch', 'value': 'on', 'device_match': 'panic'},
            'escalation': 0.95,
            'prompt': 'Panic button pressed!',
        }]
        region = SensoryCortex(
            model=mock_inference, gpu_device='cpu', bus=mock_bus,
            config=config, hubitat_poller=fake_poller,
        )
        await region.on_start()
        # Seed previous switch state so change is detected
        region._controller_switch_states['PanicButton'] = 'off'

        with patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch.object(region, 'publish_escalation', new_callable=AsyncMock) as mock_esc:
            signals, esc = await region._check_hubitat()

        mock_esc.assert_called_once()
        assert esc == pytest.approx(0.95)
        assert any('PanicButton' in s for s in signals)

    async def test_check_hubitat_presence_arrival(self, agent_config, mock_bus, mock_inference):
        """Motion transition after long absence fires presence arrival."""
        fake_poller = MagicMock()
        fake_poller.poll_devices.return_value = [
            {'label': 'Hallway', 'attributes': {'motion': 'active'}, 'date': ''},
        ]

        config = {**agent_config}
        config.setdefault('brain', {})
        config['brain'].setdefault('thresholds', {})
        config['brain']['thresholds']['sensory'] = {}
        config['controllers'] = [{'source': 'presence', 'prompt': 'Welcome home!', 'escalation': 0.7}]
        region = SensoryCortex(
            model=mock_inference, gpu_device='cpu', bus=mock_bus,
            config=config, hubitat_poller=fake_poller,
        )
        await region.on_start()
        # Seed previous state: was inactive, away for long time
        region._last_motion_states = {'Hallway': 'inactive'}
        region._presence_away_since = time.time() - 600
        region._last_arrival_fire = 0.0

        with patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch.object(region, 'publish_escalation', new_callable=AsyncMock) as mock_esc:
            signals, esc = await region._check_hubitat()

        # Arrival should have fired publish_escalation
        mock_esc.assert_called_once()


@pytest.mark.django_db
class TestSensoryOnStart:
    """Tests for SensoryCortex.on_start."""

    async def test_on_start_loads_state_and_inbox_id(self, agent_config, mock_bus, mock_inference):
        """on_start should load persisted state and set initial inbox ID."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)

        with patch.object(region, 'load_state', new_callable=AsyncMock, return_value={
            'sensor_history': {'Door': {'value': 'closed', 'since': 100.0, 'alerted': 0.0}},
        }), patch('regions.sensory.get_latest_inbox_id', new_callable=AsyncMock, return_value=42):
            await region.on_start()

        assert region._sensor_history == {'Door': {'value': 'closed', 'since': 100.0, 'alerted': 0.0}}
        assert region._last_inbox_id == 42

    async def test_on_start_with_controllers(self, agent_config, mock_bus, mock_inference):
        """on_start should parse hubitat and presence controllers from config."""
        config = {**agent_config}
        config.setdefault('brain', {})
        config['brain'].setdefault('thresholds', {})
        config['brain']['thresholds']['sensory'] = {}
        config['controllers'] = [
            {'source': 'hubitat', 'name': 'Btn1', 'trigger': {}},
            {'source': 'presence', 'prompt': 'Hello!'},
            {'source': 'other', 'name': 'Ignored'},
        ]
        region = SensoryCortex(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)

        with patch.object(region, 'load_state', new_callable=AsyncMock, return_value={}), \
             patch('regions.sensory.get_latest_inbox_id', new_callable=AsyncMock, return_value=0):
            await region.on_start()

        assert len(region._hubitat_controllers) == 1
        assert region._hubitat_controllers[0]['name'] == 'Btn1'
        assert region._arrival_controller is not None
        assert region._arrival_controller['source'] == 'presence'


@pytest.mark.django_db
class TestSensoryCheckInbox:
    """Tests for SensoryCortex._check_inbox."""

    async def test_check_inbox_returns_texts_and_updates_id(self, agent_config, mock_bus, mock_inference):
        """_check_inbox delegates to get_new_inbound_messages and updates last_inbox_id."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)
        region._last_inbox_id = 5

        with patch('regions.sensory.get_new_inbound_messages', new_callable=AsyncMock, return_value=(['hi', 'yo'], 7)):
            texts = await region._check_inbox()

        assert texts == ['hi', 'yo']
        assert region._last_inbox_id == 7


@pytest.mark.django_db
class TestSensoryCheckConsoleActive:
    """Tests for SensoryCortex._check_console_active."""

    async def test_check_console_active_delegates(self, agent_config, mock_bus, mock_inference):
        """_check_console_active delegates to get_console_activity_status."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)

        with patch('regions.sensory.get_console_activity_status', new_callable=AsyncMock, return_value='recent'):
            result = await region._check_console_active()

        assert result == 'recent'


@pytest.mark.django_db
class TestSensoryCheckPulse:
    """Tests for SensoryCortex._check_pulse."""

    async def test_check_pulse_delegates(self, agent_config, mock_bus, mock_inference):
        """_check_pulse delegates to get_pulse_status_summary."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)

        with patch('regions.sensory.get_pulse_status_summary', new_callable=AsyncMock, return_value='all good'):
            result = await region._check_pulse()

        assert result == 'all good'


@pytest.mark.django_db
class TestSensoryProcessBranches:
    """Additional _process branch coverage."""

    async def test_process_console_recent(self, agent_config, mock_bus, mock_inference):
        """Console status 'recent' should produce lower escalation than 'active'."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)

        with patch.object(region, '_check_inbox', new_callable=AsyncMock, return_value=[]), \
             patch.object(region, '_check_console_active', new_callable=AsyncMock, return_value='recent'), \
             patch.object(region, '_check_pulse', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_hubitat', new_callable=AsyncMock, return_value=([], 0.0)), \
             patch.object(region, 'save_state', new_callable=AsyncMock):

            result = await region._process([])

        assert 'recently' in result['content'].lower()

    async def test_process_hubitat_signals_included(self, agent_config, mock_bus, mock_inference):
        """Hubitat signals should be joined into the Home section."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)

        with patch.object(region, '_check_inbox', new_callable=AsyncMock, return_value=[]), \
             patch.object(region, '_check_console_active', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_pulse', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_hubitat', new_callable=AsyncMock, return_value=(['Door: open', 'Lamp: on'], 0.45)), \
             patch.object(region, 'save_state', new_callable=AsyncMock):

            result = await region._process([])

        assert 'Home:' in result['content']
        assert result['metadata']['hubitat_signals'] == ['Door: open', 'Lamp: on']
        assert result['escalation_score'] >= 0.45

    async def test_process_battery_alerts_notify_operator(self, agent_config, mock_bus, mock_inference):
        """Pending battery alerts should call notify_operator."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)

        async def _fake_check_hubitat():
            region._pending_battery_alerts = ['Front Door stuck!']
            return [], 0.0

        with patch.object(region, '_check_inbox', new_callable=AsyncMock, return_value=[]), \
             patch.object(region, '_check_console_active', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_pulse', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_hubitat', side_effect=_fake_check_hubitat), \
             patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch.object(region, 'notify_operator', new_callable=AsyncMock) as mock_notify:

            await region._process([])

        mock_notify.assert_called_once_with('Front Door stuck!')

    async def test_process_no_signals_quiet_message(self, agent_config, mock_bus, mock_inference):
        """No signals from any source should produce 'quiet' fallback."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)

        with patch.object(region, '_check_inbox', new_callable=AsyncMock, return_value=[]), \
             patch.object(region, '_check_console_active', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_pulse', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_hubitat', new_callable=AsyncMock, return_value=([], 0.0)), \
             patch.object(region, 'save_state', new_callable=AsyncMock):

            result = await region._process([])

        assert 'quiet' in result['content'].lower()

    async def test_process_long_sms_truncated_in_preview(self, agent_config, mock_bus, mock_inference):
        """SMS messages over 80 chars should be truncated with ellipsis in preview."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)
        long_msg = 'A' * 100

        with patch.object(region, '_check_inbox', new_callable=AsyncMock, return_value=[long_msg]), \
             patch.object(region, '_check_console_active', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_pulse', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_hubitat', new_callable=AsyncMock, return_value=([], 0.0)), \
             patch.object(region, 'save_state', new_callable=AsyncMock):

            result = await region._process([])

        assert '...' in result['content']


class TestSensoryMatchController:
    """Tests for SensoryCortex._match_controller."""

    def _make_region(self, agent_config, mock_bus, mock_inference):
        """Build region with hubitat controllers."""
        config = {**agent_config}
        config.setdefault('brain', {})
        config['brain'].setdefault('thresholds', {})
        config['brain']['thresholds']['sensory'] = {}
        region = SensoryCortex(model=mock_inference, gpu_device='cpu', bus=mock_bus, config=config)
        region._hubitat_controllers = [
            {
                'source': 'hubitat',
                'name': 'PanicBtn',
                'trigger': {'attribute': 'switch', 'value': 'on', 'device_match': 'panic'},
                'escalation': 0.95,
            },
            {
                'source': 'hubitat',
                'name': 'DoorBell',
                'trigger': {'attribute': 'contact', 'value': 'open', 'device_match': ''},
                'escalation': 0.8,
            },
        ]
        return region

    def test_match_controller_exact_match(self, agent_config, mock_bus, mock_inference):
        """Controller matches when attribute, value, and device_match all match."""
        region = self._make_region(agent_config, mock_bus, mock_inference)
        result = region._match_controller('Panic Button', 'switch', 'on')
        assert result is not None
        assert result['name'] == 'PanicBtn'

    def test_match_controller_no_device_match_filter(self, agent_config, mock_bus, mock_inference):
        """Controller with empty device_match matches any device label."""
        region = self._make_region(agent_config, mock_bus, mock_inference)
        result = region._match_controller('Any Door Sensor', 'contact', 'open')
        assert result is not None
        assert result['name'] == 'DoorBell'

    def test_match_controller_wrong_attribute(self, agent_config, mock_bus, mock_inference):
        """No match when attribute doesn't match."""
        region = self._make_region(agent_config, mock_bus, mock_inference)
        result = region._match_controller('Panic Button', 'contact', 'on')
        assert result is None

    def test_match_controller_wrong_value(self, agent_config, mock_bus, mock_inference):
        """No match when value doesn't match."""
        region = self._make_region(agent_config, mock_bus, mock_inference)
        result = region._match_controller('Panic Button', 'switch', 'off')
        assert result is None

    def test_match_controller_device_match_case_insensitive(self, agent_config, mock_bus, mock_inference):
        """device_match is case-insensitive."""
        region = self._make_region(agent_config, mock_bus, mock_inference)
        result = region._match_controller('PANIC BUTTON', 'switch', 'on')
        assert result is not None


@pytest.mark.django_db
class TestSensoryFireControllerEscalation:
    """Tests for SensoryCortex._fire_controller_escalation."""

    async def test_fire_controller_escalation(self, agent_config, mock_bus, mock_inference):
        """Should publish escalation with controller's score and prompt."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)

        ctrl = {'name': 'PanicBtn', 'prompt': 'Panic pressed!', 'escalation': 0.95}

        with patch.object(region, 'publish_escalation', new_callable=AsyncMock) as mock_esc:
            await region._fire_controller_escalation(ctrl)

        mock_esc.assert_called_once_with(score=0.95, context='Panic pressed!')


@pytest.mark.django_db
class TestSensoryFirePresenceArrival:
    """Tests for SensoryCortex._fire_presence_arrival."""

    async def test_fire_presence_arrival_with_controller(self, agent_config, mock_bus, mock_inference):
        """Should use arrival controller's prompt and escalation."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)
        region._arrival_controller = {'prompt': 'Welcome home!', 'escalation': 0.7}

        with patch.object(region, 'publish_escalation', new_callable=AsyncMock) as mock_esc:
            await region._fire_presence_arrival()

        mock_esc.assert_called_once_with(score=0.7, context='Welcome home!')
        assert region._last_arrival_fire > 0

    async def test_fire_presence_arrival_without_controller(self, agent_config, mock_bus, mock_inference):
        """Should use defaults when no arrival controller configured."""
        region = _make_sensory(agent_config, mock_bus, mock_inference)
        region._arrival_controller = None

        with patch.object(region, 'publish_escalation', new_callable=AsyncMock) as mock_esc:
            await region._fire_presence_arrival()

        mock_esc.assert_called_once_with(score=0.65, context='Someone just arrived.')


class TestDetectPresenceArrivalExtended:
    """Additional edge cases for detect_presence_arrival."""

    def test_all_inactive_with_existing_away_since_preserves(self):
        """When already away (away_since set), going all inactive preserves the timestamp."""
        now = 2000.0
        current = {'Hallway': 'inactive'}
        last = {'Hallway': 'inactive'}

        arrived, away_since = detect_presence_arrival(
            current_motion=current,
            last_motion=last,
            away_since=1500.0,  # already set
            last_arrival_fire=0.0,
            now=now,
        )

        assert arrived is False
        # away_since should be preserved (not reset), returns existing value via fallthrough
        assert away_since == 1500.0

    def test_active_without_transition_no_arrival(self):
        """Sensor staying active (no inactive->active transition) doesn't trigger arrival."""
        now = 5000.0
        current = {'Hallway': 'active'}
        last = {'Hallway': 'active'}

        arrived, away_since = detect_presence_arrival(
            current_motion=current,
            last_motion=last,
            away_since=now - 600,
            last_arrival_fire=0.0,
            now=now,
        )

        assert arrived is False
        assert away_since is None  # active clears away_since
