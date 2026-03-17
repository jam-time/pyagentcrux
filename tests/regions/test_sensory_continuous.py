"""Tests for the continuous sensory brain region."""
from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from regions.sensory_continuous import (
    SensoryContinuous,
    _DEFAULT_BATTERY_ALERT_COOLDOWN,
    _DEFAULT_ESCALATION_CONSOLE_ACTIVE,
    _DEFAULT_ESCALATION_IDLE,
    _DEFAULT_ESCALATION_MOTION,
    _DEFAULT_ESCALATION_SMS,
    _DEFAULT_MOTION_STUCK_SECONDS,
    _DEFAULT_SENSOR_NO_CHANGE_SECONDS,
)


def _make_continuous_sensory(
    agent_config: dict[str, Any],
    mock_bus: Any,
    thresholds: dict[str, Any] | None = None,
    hubitat_poller: Any | None = None,
    extra_config: dict[str, Any] | None = None,
) -> SensoryContinuous:
    """Build a SensoryContinuous instance with mocked dependencies."""
    config = {**agent_config}
    config.setdefault('brain', {})
    config['brain'].setdefault('thresholds', {})
    config['brain']['thresholds']['sensory'] = thresholds or {}
    if extra_config:
        config.update(extra_config)
    return SensoryContinuous(
        model=None, gpu_device='cpu', bus=mock_bus, config=config,
        hubitat_poller=hubitat_poller,
        model_name='state-spaces/mamba-130m-hf', device='cuda:1',
    )


class TestSensoryContinuousInit:
    """Tests for initialization and default values."""

    def test_name_is_sensory(self, agent_config, mock_bus):
        """Region name should be 'sensory' for drop-in replacement."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        assert region.name == 'sensory'

    def test_is_continuous_flag(self, agent_config, mock_bus):
        """is_continuous should be True."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        assert region.is_continuous is True

    def test_requires_model_false(self, agent_config, mock_bus):
        """Continuous regions use Mamba, not Ollama."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        assert region.requires_model is False

    def test_modes_full_only(self, agent_config, mock_bus):
        """Sensory region only runs in full mode."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        assert region.modes == ('full',)

    def test_mamba_model_config(self, agent_config, mock_bus):
        """Should be configured for mamba-130m-hf on cuda:1."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        assert region.model_name == 'state-spaces/mamba-130m-hf'
        assert region.device == 'cuda:1'

    def test_default_thresholds(self, agent_config, mock_bus):
        """Thresholds should use sensory defaults when not configured."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        assert region._esc_sms == _DEFAULT_ESCALATION_SMS
        assert region._esc_console == _DEFAULT_ESCALATION_CONSOLE_ACTIVE
        assert region._esc_motion == _DEFAULT_ESCALATION_MOTION
        assert region._esc_idle == _DEFAULT_ESCALATION_IDLE
        assert region._motion_stuck_seconds == _DEFAULT_MOTION_STUCK_SECONDS
        assert region._sensor_no_change_seconds == _DEFAULT_SENSOR_NO_CHANGE_SECONDS
        assert region._battery_alert_cooldown == _DEFAULT_BATTERY_ALERT_COOLDOWN

    def test_custom_thresholds(self, agent_config, mock_bus):
        """Config thresholds should override defaults."""
        thresholds = {
            'escalation_sms': 0.9,
            'escalation_console_active': 0.5,
            'motion_stuck_seconds': 1200,
            'sensor_no_change_seconds': 3600,
            'battery_alert_cooldown': 7200,
        }
        region = _make_continuous_sensory(agent_config, mock_bus, thresholds=thresholds)
        assert region._esc_sms == 0.9
        assert region._esc_console == 0.5
        assert region._motion_stuck_seconds == 1200
        assert region._sensor_no_change_seconds == 3600
        assert region._battery_alert_cooldown == 7200

    def test_initial_sensor_state(self, agent_config, mock_bus):
        """Initial sensor tracking state should be empty/default."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        assert region._last_inbox_id == 0
        assert region._sensor_history == {}
        assert region._hubitat_controllers == []
        assert region._arrival_controller is None
        assert region._controller_switch_states == {}
        assert region._last_motion_states == {}
        assert region._presence_away_since is None
        assert region._last_arrival_fire == 0.0
        assert region._pending_battery_alerts == []

    def test_hubitat_poller_injected(self, agent_config, mock_bus):
        """Injected hubitat poller should be stored."""
        fake_poller = MagicMock()
        region = _make_continuous_sensory(agent_config, mock_bus, hubitat_poller=fake_poller)
        assert region._hubitat_poller is fake_poller


@pytest.mark.django_db
class TestSensoryContinuousOnBusEvent:
    """Tests for the event-driven bus message processing."""

    async def test_skips_own_messages(self, agent_config, mock_bus):
        """Messages from the sensory region itself should be ignored."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock()

        await region._on_bus_event({
            'region': 'sensory',
            'content': 'test signal',
            'escalation_score': 0.0,
            'metadata': {},
        })

        region._forward.assert_not_called()

    async def test_skips_heartbeat_messages(self, agent_config, mock_bus):
        """Heartbeat messages should be ignored."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock()

        await region._on_bus_event({
            'region': 'amygdala',
            'content': 'heartbeat',
            'escalation_score': 0.0,
            'metadata': {'heartbeat': True},
        })

        region._forward.assert_not_called()

    async def test_forwards_text_through_mamba(self, agent_config, mock_bus):
        """Non-self bus messages should be forwarded through Mamba."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})

        await region._on_bus_event({
            'region': 'amygdala',
            'content': 'warmly present',
            'escalation_score': 0.15,
            'metadata': {},
        })

        region._forward.assert_called_once()
        call_text = region._forward.call_args[0][0]
        assert 'amygdala' in call_text
        assert 'warmly present' in call_text

    async def test_includes_escalation_in_text(self, agent_config, mock_bus):
        """Non-zero escalation should be included in the Mamba input text."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})

        await region._on_bus_event({
            'region': 'thalamus',
            'content': 'urgent signal',
            'escalation_score': 0.85,
            'metadata': {},
        })

        call_text = region._forward.call_args[0][0]
        assert 'escalation: 0.85' in call_text

    async def test_zero_escalation_not_in_text(self, agent_config, mock_bus):
        """Zero escalation should not appear in the Mamba input text."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})

        await region._on_bus_event({
            'region': 'amygdala',
            'content': 'calm',
            'escalation_score': 0.0,
            'metadata': {},
        })

        call_text = region._forward.call_args[0][0]
        assert 'escalation' not in call_text


@pytest.mark.django_db
class TestSensoryContinuousMaintenanceTick:
    """Tests for the periodic maintenance tick (sensor polling + Mamba)."""

    async def _run_maintenance(
        self,
        region: SensoryContinuous,
        *,
        inbox: list[str] | None = None,
        console: str | None = None,
        pulse: str | None = None,
        hubitat: tuple[list[str], float] | None = None,
    ) -> None:
        """Run maintenance tick with mocked sensor sources."""
        with patch.object(region, '_check_inbox', new_callable=AsyncMock, return_value=inbox or []), \
             patch.object(region, '_check_console_active', new_callable=AsyncMock, return_value=console), \
             patch.object(region, '_check_pulse', new_callable=AsyncMock, return_value=pulse), \
             patch.object(region, '_check_hubitat', new_callable=AsyncMock, return_value=hubitat or ([], 0.0)), \
             patch.object(region, 'notify_operator', new_callable=AsyncMock), \
             patch.object(region, '_checkpoint', new_callable=AsyncMock), \
             patch('regions.sensory_continuous.save_json_atomic'):
            await region._maintenance_tick()

    async def test_publishes_combined_signals(self, agent_config, mock_bus):
        """Should publish combined sensor signals to the bus."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None

        await self._run_maintenance(
            region,
            inbox=['Hello!'],
            console='active',
            pulse='running',
        )

        messages = await mock_bus.drain()
        sensory_msgs = [m for m in messages if m['region'] == 'sensory']
        # There should be at least one sensory message (the summary) plus the heartbeat
        assert len(sensory_msgs) >= 1
        content = sensory_msgs[0]['content']
        assert 'SMS' in content
        assert 'console' in content

    async def test_sms_escalation(self, agent_config, mock_bus):
        """SMS messages should produce SMS-level escalation."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None

        await self._run_maintenance(region, inbox=['Hey there'])

        messages = await mock_bus.drain()
        sensory_msgs = [m for m in messages if m['region'] == 'sensory']
        assert sensory_msgs[0]['escalation_score'] >= _DEFAULT_ESCALATION_SMS

    async def test_console_active_escalation(self, agent_config, mock_bus):
        """Active console should produce console-level escalation."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None

        await self._run_maintenance(region, console='active')

        messages = await mock_bus.drain()
        sensory_msgs = [m for m in messages if m['region'] == 'sensory']
        assert sensory_msgs[0]['escalation_score'] >= _DEFAULT_ESCALATION_CONSOLE_ACTIVE

    async def test_console_recent_lower_escalation(self, agent_config, mock_bus):
        """Recent console should produce half the active escalation."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None

        await self._run_maintenance(region, console='recent')

        messages = await mock_bus.drain()
        sensory_msgs = [m for m in messages if m['region'] == 'sensory']
        content = sensory_msgs[0]['content']
        assert 'recently' in content.lower()

    async def test_pulse_status_included(self, agent_config, mock_bus):
        """Pulse status should appear in the signal summary."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None

        await self._run_maintenance(region, pulse='all good')

        messages = await mock_bus.drain()
        sensory_msgs = [m for m in messages if m['region'] == 'sensory']
        assert 'Heartbeat: all good' in sensory_msgs[0]['content']

    async def test_hubitat_signals_included(self, agent_config, mock_bus):
        """Hubitat signals should be joined into the Home section."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None

        await self._run_maintenance(region, hubitat=(['Door: open', 'Lamp: on'], 0.45))

        messages = await mock_bus.drain()
        sensory_msgs = [m for m in messages if m['region'] == 'sensory']
        assert 'Home:' in sensory_msgs[0]['content']
        assert sensory_msgs[0]['metadata']['hubitat_signals'] == ['Door: open', 'Lamp: on']

    async def test_quiet_environment(self, agent_config, mock_bus):
        """No signals from any source should produce 'quiet' fallback."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None

        await self._run_maintenance(region)

        messages = await mock_bus.drain()
        sensory_msgs = [m for m in messages if m['region'] == 'sensory']
        assert 'quiet' in sensory_msgs[0]['content'].lower()

    async def test_forwards_summary_through_mamba(self, agent_config, mock_bus):
        """Combined signal summary should be forwarded through Mamba."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None

        await self._run_maintenance(region, inbox=['Hi'])

        # _forward should have been called with the summary text
        region._forward.assert_called_once()
        call_text = region._forward.call_args[0][0]
        assert 'SMS' in call_text

    async def test_battery_alerts_notify_operator(self, agent_config, mock_bus):
        """Pending battery alerts should call notify_operator."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None

        async def _fake_hubitat():
            region._pending_battery_alerts = ['Front Door stuck!']
            return [], 0.0

        with patch.object(region, '_check_inbox', new_callable=AsyncMock, return_value=[]), \
             patch.object(region, '_check_console_active', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_pulse', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_hubitat', side_effect=_fake_hubitat), \
             patch.object(region, 'notify_operator', new_callable=AsyncMock) as mock_notify, \
             patch.object(region, '_checkpoint', new_callable=AsyncMock), \
             patch('regions.sensory_continuous.save_json_atomic'):
            await region._maintenance_tick()

        mock_notify.assert_called_once_with('Front Door stuck!')

    async def test_long_sms_truncated_in_preview(self, agent_config, mock_bus):
        """SMS messages over 80 chars should be truncated with ellipsis."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None
        long_msg = 'A' * 100

        await self._run_maintenance(region, inbox=[long_msg])

        messages = await mock_bus.drain()
        sensory_msgs = [m for m in messages if m['region'] == 'sensory']
        assert '...' in sensory_msgs[0]['content']

    async def test_bus_message_format(self, agent_config, mock_bus):
        """Published bus messages should have the expected structure."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None

        await self._run_maintenance(region)

        messages = await mock_bus.drain()
        sensory_msgs = [m for m in messages if m['region'] == 'sensory']
        assert len(sensory_msgs) >= 1
        msg = sensory_msgs[0]
        assert msg['region'] == 'sensory'
        assert isinstance(msg['content'], str)
        assert isinstance(msg['escalation_score'], float)
        assert isinstance(msg['metadata'], dict)
        assert 'has_sms' in msg['metadata']
        assert 'console_status' in msg['metadata']
        assert 'hubitat_signals' in msg['metadata']

    async def test_checkpoints_mamba_state(self, agent_config, mock_bus):
        """Maintenance tick should checkpoint Mamba hidden state via super()."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None

        with patch.object(region, '_check_inbox', new_callable=AsyncMock, return_value=[]), \
             patch.object(region, '_check_console_active', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_pulse', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_hubitat', new_callable=AsyncMock, return_value=([], 0.0)), \
             patch.object(region, '_checkpoint', new_callable=AsyncMock) as checkpoint_spy, \
             patch('regions.sensory_continuous.save_json_atomic'):
            await region._maintenance_tick()

        checkpoint_spy.assert_called_once()

    async def test_persists_state_json(self, agent_config, mock_bus):
        """Should persist state to JSON file via save_json_atomic."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None

        with patch.object(region, '_check_inbox', new_callable=AsyncMock, return_value=[]), \
             patch.object(region, '_check_console_active', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_pulse', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_hubitat', new_callable=AsyncMock, return_value=([], 0.0)), \
             patch.object(region, '_checkpoint', new_callable=AsyncMock), \
             patch('regions.sensory_continuous.save_json_atomic') as atomic_spy:
            await region._maintenance_tick()

        atomic_spy.assert_called_once()

    async def test_handles_save_json_oserror(self, agent_config, mock_bus):
        """Should log but not raise when save_json_atomic fails."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._forward = AsyncMock(return_value={'top_tokens': [], 'logits': [], 'hidden_norm': 0.0})
        region._mamba_cache = None

        with patch.object(region, '_check_inbox', new_callable=AsyncMock, return_value=[]), \
             patch.object(region, '_check_console_active', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_pulse', new_callable=AsyncMock, return_value=None), \
             patch.object(region, '_check_hubitat', new_callable=AsyncMock, return_value=([], 0.0)), \
             patch.object(region, '_checkpoint', new_callable=AsyncMock), \
             patch('regions.sensory_continuous.save_json_atomic', side_effect=OSError('disk full')):
            # Should not raise
            await region._maintenance_tick()


@pytest.mark.django_db
class TestSensoryContinuousCheckHubitat:
    """Tests for _check_hubitat with injected and default pollers."""

    async def test_injected_poller_used(self, agent_config, mock_bus):
        """Injected poller is used instead of building a default one."""
        fake_poller = MagicMock()
        fake_poller.poll_devices.return_value = [
            {'label': 'Front Door', 'attributes': {'contact': 'open'}},
        ]
        region = _make_continuous_sensory(agent_config, mock_bus, hubitat_poller=fake_poller)

        with patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch.object(region, 'publish_escalation', new_callable=AsyncMock):
            signals, esc = await region._check_hubitat()

        fake_poller.poll_devices.assert_called_once()
        assert any('open' in s for s in signals)

    async def test_no_poller_no_config_returns_empty(self, agent_config, mock_bus):
        """No injected poller and no hubitat config returns empty."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        signals, esc = await region._check_hubitat()
        assert signals == []
        assert esc == 0.0

    async def test_no_poller_with_config_builds_default(self, agent_config, mock_bus):
        """When no poller injected but config exists, _DefaultHubitatPoller is built."""
        region = _make_continuous_sensory(
            agent_config, mock_bus,
            extra_config={'hubitat': {'url': 'http://hub.local/apps/api/1/', 'token': 'tok123'}},
        )

        with patch('regions.sensory_continuous._DefaultHubitatPoller') as MockPoller, \
             patch.object(region, 'save_state', new_callable=AsyncMock):
            MockPoller.return_value.poll_devices.return_value = []
            signals, esc = await region._check_hubitat()

        MockPoller.assert_called_once_with('http://hub.local/apps/api/1', 'tok123')

    async def test_empty_devices_returns_empty(self, agent_config, mock_bus):
        """Poller returning empty device list yields empty signals."""
        fake_poller = MagicMock()
        fake_poller.poll_devices.return_value = []
        region = _make_continuous_sensory(agent_config, mock_bus, hubitat_poller=fake_poller)

        signals, esc = await region._check_hubitat()
        assert signals == []
        assert esc == 0.0

    async def test_controller_switch_change_fires_escalation(self, agent_config, mock_bus):
        """Switch state change matching a controller fires escalation."""
        fake_poller = MagicMock()
        fake_poller.poll_devices.return_value = [
            {'label': 'Panic Button', 'attributes': {'switch': 'on'}},
        ]
        region = _make_continuous_sensory(
            agent_config, mock_bus, hubitat_poller=fake_poller,
            extra_config={
                'controllers': [{
                    'source': 'hubitat',
                    'name': 'PanicButton',
                    'trigger': {'attribute': 'switch', 'value': 'on', 'device_match': 'panic'},
                    'escalation': 0.95,
                    'prompt': 'Panic button pressed!',
                }],
            },
        )
        region._hubitat_controllers = region._config.get('controllers', [])
        region._controller_switch_states['PanicButton'] = 'off'

        with patch.object(region, 'save_state', new_callable=AsyncMock), \
             patch.object(region, 'publish_escalation', new_callable=AsyncMock) as mock_esc:
            signals, esc = await region._check_hubitat()

        mock_esc.assert_called_once()
        assert esc == pytest.approx(0.95)
        assert any('PanicButton' in s for s in signals)


@pytest.mark.django_db
class TestSensoryContinuousSensorBattery:
    """Tests for sensor battery checking."""

    def test_battery_alert_generated(self, agent_config, mock_bus):
        """Sensor stuck beyond threshold should generate battery alert."""
        region = _make_continuous_sensory(agent_config, mock_bus, thresholds={
            'sensor_no_change_seconds': 100,
            'battery_alert_cooldown': 50,
        })
        now = time.time()

        region._sensor_history['Front Door'] = {
            'value': 'closed',
            'since': now - 200,
            'alerted': 0.0,
        }

        region._check_sensor_battery('Front Door', 'closed', now)
        assert len(region._pending_battery_alerts) == 1
        assert 'Front Door' in region._pending_battery_alerts[0]

    def test_no_alert_within_cooldown(self, agent_config, mock_bus):
        """Battery alert not re-fired within cooldown period."""
        region = _make_continuous_sensory(agent_config, mock_bus, thresholds={
            'sensor_no_change_seconds': 100,
            'battery_alert_cooldown': 3600,
        })
        now = time.time()

        region._sensor_history['Front Door'] = {
            'value': 'closed',
            'since': now - 200,
            'alerted': now - 100,  # alerted recently
        }

        region._check_sensor_battery('Front Door', 'closed', now)
        assert len(region._pending_battery_alerts) == 0

    def test_value_change_resets_history(self, agent_config, mock_bus):
        """When value changes, no alert is generated."""
        region = _make_continuous_sensory(agent_config, mock_bus, thresholds={
            'sensor_no_change_seconds': 100,
            'battery_alert_cooldown': 50,
        })
        now = time.time()

        region._sensor_history['Front Door'] = {
            'value': 'closed',
            'since': now - 200,
            'alerted': 0.0,
        }

        region._check_sensor_battery('Front Door', 'open', now)
        assert len(region._pending_battery_alerts) == 0
        assert region._sensor_history['Front Door']['value'] == 'open'
        assert region._sensor_history['Front Door']['since'] == now


@pytest.mark.django_db
class TestSensoryContinuousPresenceDetection:
    """Tests for presence arrival detection."""

    def test_arrival_detected(self, agent_config, mock_bus):
        """Motion transition after long absence should detect arrival."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._last_motion_states = {'Hallway': 'inactive'}
        region._presence_away_since = time.time() - 600
        region._last_arrival_fire = 0.0

        arrived = region._detect_presence_arrival({'Hallway': 'active'})
        assert arrived is True
        assert region._presence_away_since is None

    def test_no_arrival_on_first_poll(self, agent_config, mock_bus):
        """First poll (empty last_motion) should never trigger arrival."""
        region = _make_continuous_sensory(agent_config, mock_bus)

        arrived = region._detect_presence_arrival({'Hallway': 'active'})
        assert arrived is False

    def test_short_absence_no_arrival(self, agent_config, mock_bus):
        """Absence shorter than 300s doesn't trigger arrival."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._last_motion_states = {'Hallway': 'inactive'}
        region._presence_away_since = time.time() - 60
        region._last_arrival_fire = 0.0

        arrived = region._detect_presence_arrival({'Hallway': 'active'})
        assert arrived is False

    def test_all_inactive_sets_away_since(self, agent_config, mock_bus):
        """When all sensors go inactive, away_since is set."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._last_motion_states = {'Hallway': 'active'}
        region._presence_away_since = None

        arrived = region._detect_presence_arrival({'Hallway': 'inactive'})
        assert arrived is False
        assert region._presence_away_since is not None


@pytest.mark.django_db
class TestSensoryContinuousControllerMatching:
    """Tests for controller matching logic."""

    def _make_region_with_controllers(self, agent_config, mock_bus):
        """Build region with hubitat controllers."""
        region = _make_continuous_sensory(agent_config, mock_bus)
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

    def test_match_exact(self, agent_config, mock_bus):
        """Controller matches when attribute, value, and device_match all match."""
        region = self._make_region_with_controllers(agent_config, mock_bus)
        result = region._match_controller('Panic Button', 'switch', 'on')
        assert result is not None
        assert result['name'] == 'PanicBtn'

    def test_match_no_device_filter(self, agent_config, mock_bus):
        """Controller with empty device_match matches any device label."""
        region = self._make_region_with_controllers(agent_config, mock_bus)
        result = region._match_controller('Any Sensor', 'contact', 'open')
        assert result is not None
        assert result['name'] == 'DoorBell'

    def test_no_match_wrong_attribute(self, agent_config, mock_bus):
        """No match when attribute doesn't match."""
        region = self._make_region_with_controllers(agent_config, mock_bus)
        result = region._match_controller('Panic Button', 'contact', 'on')
        assert result is None

    def test_no_match_wrong_value(self, agent_config, mock_bus):
        """No match when value doesn't match."""
        region = self._make_region_with_controllers(agent_config, mock_bus)
        result = region._match_controller('Panic Button', 'switch', 'off')
        assert result is None

    def test_match_case_insensitive(self, agent_config, mock_bus):
        """device_match is case-insensitive."""
        region = self._make_region_with_controllers(agent_config, mock_bus)
        result = region._match_controller('PANIC BUTTON', 'switch', 'on')
        assert result is not None


@pytest.mark.django_db
class TestSensoryContinuousFireEscalation:
    """Tests for escalation firing."""

    async def test_fire_controller_escalation(self, agent_config, mock_bus):
        """Should publish escalation with controller's score and prompt."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        ctrl = {'name': 'PanicBtn', 'prompt': 'Panic pressed!', 'escalation': 0.95}

        with patch.object(region, 'publish_escalation', new_callable=AsyncMock) as mock_esc:
            await region._fire_controller_escalation(ctrl)

        mock_esc.assert_called_once_with(score=0.95, context='Panic pressed!')

    async def test_fire_presence_arrival_with_controller(self, agent_config, mock_bus):
        """Should use arrival controller's prompt and escalation."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._arrival_controller = {'prompt': 'Welcome home!', 'escalation': 0.7}

        with patch.object(region, 'publish_escalation', new_callable=AsyncMock) as mock_esc:
            await region._fire_presence_arrival()

        mock_esc.assert_called_once_with(score=0.7, context='Welcome home!')
        assert region._last_arrival_fire > 0

    async def test_fire_presence_arrival_without_controller(self, agent_config, mock_bus):
        """Should use defaults when no arrival controller configured."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._arrival_controller = None

        with patch.object(region, 'publish_escalation', new_callable=AsyncMock) as mock_esc:
            await region._fire_presence_arrival()

        mock_esc.assert_called_once_with(score=0.65, context='Someone just arrived.')


@pytest.mark.django_db
class TestSensoryContinuousOnStart:
    """Tests for on_start lifecycle hook."""

    async def test_loads_state_and_inbox_id(self, agent_config, mock_bus):
        """on_start should load persisted state and set initial inbox ID."""
        region = _make_continuous_sensory(agent_config, mock_bus)

        # Mock the parent ContinuousRegion.on_start to skip Mamba loading
        with patch('apps.brain.continuous_region.ContinuousRegion.on_start', new_callable=AsyncMock), \
             patch.object(region, 'load_state', new_callable=AsyncMock, return_value={
                 'sensor_history': {'Door': {'value': 'closed', 'since': 100.0, 'alerted': 0.0}},
             }), \
             patch('regions.sensory_continuous.get_latest_inbox_id', new_callable=AsyncMock, return_value=42):
            await region.on_start()

        assert region._sensor_history == {'Door': {'value': 'closed', 'since': 100.0, 'alerted': 0.0}}
        assert region._last_inbox_id == 42

    async def test_loads_controllers_from_config(self, agent_config, mock_bus):
        """on_start should parse hubitat and presence controllers from config."""
        region = _make_continuous_sensory(
            agent_config, mock_bus,
            extra_config={
                'controllers': [
                    {'source': 'hubitat', 'name': 'Btn1', 'trigger': {}},
                    {'source': 'presence', 'prompt': 'Hello!'},
                    {'source': 'other', 'name': 'Ignored'},
                ],
            },
        )

        with patch('apps.brain.continuous_region.ContinuousRegion.on_start', new_callable=AsyncMock), \
             patch.object(region, 'load_state', new_callable=AsyncMock, return_value={}), \
             patch('regions.sensory_continuous.get_latest_inbox_id', new_callable=AsyncMock, return_value=0):
            await region.on_start()

        assert len(region._hubitat_controllers) == 1
        assert region._hubitat_controllers[0]['name'] == 'Btn1'
        assert region._arrival_controller is not None
        assert region._arrival_controller['source'] == 'presence'


@pytest.mark.django_db
class TestSensoryContinuousStatePersistence:
    """Tests for state persistence."""

    async def test_save_sensor_state(self, agent_config, mock_bus):
        """_save_sensor_state should persist hubitat snapshot and sensor history."""
        region = _make_continuous_sensory(agent_config, mock_bus)
        region._sensor_history = {'Door': {'value': 'closed', 'since': 100.0, 'alerted': 0.0}}

        with patch.object(region, 'save_state', new_callable=AsyncMock) as save_spy:
            await region._save_sensor_state({'Door': {'type': 'contact', 'value': 'closed'}})

        save_spy.assert_called_once()
        state = save_spy.call_args[0][0]
        assert 'hubitat' in state
        assert 'sensor_history' in state
        assert state['sensor_history']['Door']['value'] == 'closed'
