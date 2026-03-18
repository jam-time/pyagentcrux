"""Metacognition -- brain self-health monitoring region.

Watches bus message flow from all other regions, detects stuck or silent
regions, monitors RegionState freshness, inference health, and alerts
the operator. No inference needed -- purely diagnostic.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from typing import Any

from asgiref.sync import sync_to_async

from apps.brain.loader import discover_regions
from apps.brain.models import RegionState
from apps.brain.region import BaseRegion

logger = logging.getLogger(__name__)

_DEFAULT_SILENCE_TOLERANCE = 5.0
_DEFAULT_ALERT_COOLDOWN = 1800.0
_DEFAULT_HEALTH_REPORT_INTERVAL = 600.0
_DEFAULT_INFERENCE_ROLLING_WINDOW = 10
_DEFAULT_INFERENCE_FAILURE_THRESHOLD = 0.5
_DEFAULT_API_DOWN_WINDOW = 60.0
_DEFAULT_API_DOWN_THRESHOLD = 3


class Metacognition(BaseRegion):

    name = 'metacognition'
    default_tick_interval = 120.0
    requires_model = False
    modes = ('full',)

    def __init__(self, model: Any, gpu_device: str, bus: Any, config: dict[str, Any]) -> None:
        super().__init__(model=model, gpu_device=gpu_device, bus=bus, config=config)
        self._expected_intervals: dict[str, float] = {}
        self._last_seen: dict[str, float] = {}
        self._alert_cooldowns: dict[str, float] = {}
        self._last_health_write: float = 0.0
        self._issues_history: list[str] = []
        self._startup_grace_until: float = 0.0
        self._grace_transitioned: bool = False
        self._model_dependent_regions: set[str] = set()
        self._inference_history: dict[str, deque[bool]] = {}
        self._silence_tolerance: float = self._thresholds.get('silence_tolerance', _DEFAULT_SILENCE_TOLERANCE)
        self._alert_cooldown: float = self._thresholds.get('alert_cooldown', _DEFAULT_ALERT_COOLDOWN)
        self._health_report_interval: float = self._thresholds.get(
            'health_report_interval', _DEFAULT_HEALTH_REPORT_INTERVAL,
        )
        self._inference_rolling_window: int = int(self._thresholds.get(
            'inference_rolling_window', _DEFAULT_INFERENCE_ROLLING_WINDOW,
        ))
        self._inference_failure_threshold: float = self._thresholds.get(
            'inference_failure_threshold', _DEFAULT_INFERENCE_FAILURE_THRESHOLD,
        )
        self._api_down_window: float = self._thresholds.get(
            'api_down_window', _DEFAULT_API_DOWN_WINDOW,
        )
        self._api_down_threshold: int = int(self._thresholds.get(
            'api_down_threshold', _DEFAULT_API_DOWN_THRESHOLD,
        ))
        # Track per-region inference errors for API-down detection
        self._inference_error_timestamps: dict[str, float] = {}
        self._api_down_notified: bool = False
        self._api_down_cooldown_key: str = 'inference:api_down'

    async def on_start(self) -> None:
        region_classes = discover_regions()
        self._expected_intervals = {
            name: cls.default_tick_interval
            for name, cls in region_classes.items()
        }
        self._model_dependent_regions = {
            name for name, cls in region_classes.items()
            if cls.requires_model
        }
        self._inference_history = {
            name: deque(maxlen=self._inference_rolling_window)
            for name in self._model_dependent_regions
        }
        now = time.time()
        self._startup_grace_until = now + 600.0
        for region in self._expected_intervals:
            self._last_seen[region] = now
        logger.info(
            'Metacognition initialized (monitoring %d regions, %d model-dependent, grace until +600s)',
            len(self._expected_intervals), len(self._model_dependent_regions),
        )

    async def _check_region_health(self, recent_messages: list[dict[str, Any]]) -> list[str]:
        now = time.time()
        issues: list[str] = []
        in_grace = now < self._startup_grace_until

        for msg in recent_messages:
            region = msg.get('region', '')
            if region in self._expected_intervals:
                self._last_seen[region] = max(self._last_seen.get(region, 0), msg.get('timestamp', 0))

        if in_grace:
            return issues

        if not self._grace_transitioned:
            self._grace_transitioned = True
            for region in self._expected_intervals:
                if self._last_seen.get(region, 0) <= self._startup_grace_until - 600.0:
                    self._last_seen[region] = now
                    logger.info('Metacognition: %s never emitted during grace, resetting window', region)

        for region, expected_interval in self._expected_intervals.items():
            if region == 'metacognition':
                continue
            silence = now - self._last_seen.get(region, 0)
            threshold = expected_interval * self._silence_tolerance

            if silence > threshold:
                # Before alerting, check RegionState as fallback -- some regions
                # write state or publish heartbeats not visible in the bus window.
                from asgiref.sync import sync_to_async

                from apps.brain.models import RegionState
                rs = await sync_to_async(
                    lambda r=region: RegionState.objects.filter(region=r).first()
                )()
                if rs:
                    # Check both last_tick and updated_at — use the freshest
                    candidates = []
                    if rs.last_tick:
                        candidates.append(rs.last_tick.timestamp())
                    if rs.updated_at:
                        candidates.append(rs.updated_at.timestamp())
                    if candidates:
                        freshest_age = now - max(candidates)
                        if freshest_age < threshold:
                            self._last_seen[region] = now - freshest_age
                            continue
                issues.append(f'{region} silent for {silence:.0f}s (expected every {expected_interval:.0f}s)')
                last_alert = self._alert_cooldowns.get(region, 0)
                if (now - last_alert) > self._alert_cooldown:
                    # Final verification: re-check DB right before alerting
                    # to avoid stale alerts from bus message window limits
                    rs_fresh = await sync_to_async(
                        lambda r=region: RegionState.objects.filter(region=r).first()
                    )()
                    if rs_fresh and rs_fresh.last_tick:
                        final_age = now - rs_fresh.last_tick.timestamp()
                        if final_age < threshold:
                            self._last_seen[region] = now - final_age
                            continue
                    await self.notify_self(
                        f'Brain health alert: {region} region has been silent for '
                        f'{silence / 60:.0f} minutes. It may have crashed or stalled.'
                    )
                    self._alert_cooldowns[region] = now

        return issues

    async def _check_region_states(self) -> list[str]:
        def _query() -> list[dict[str, Any]]:
            return [
                {
                    'region': rs.region,
                    'is_healthy': rs.is_healthy,
                    'error_count': rs.error_count,
                    'last_tick': rs.last_tick,
                }
                for rs in RegionState.objects.all()
            ]

        states = await sync_to_async(_query)()
        now = time.time()
        issues: list[str] = []

        if now < self._startup_grace_until:
            return issues

        for s in states:
            if not s['is_healthy']:
                issues.append(f'{s["region"]}: unhealthy ({s["error_count"]} errors)')
                cooldown_key = f'{s["region"]}:health'
                if (now - self._alert_cooldowns.get(cooldown_key, 0)) > self._alert_cooldown:
                    await self.notify_self(
                        f'Brain health: {s["region"]} is in an error state '
                        f'({s["error_count"]} consecutive errors).'
                    )
                    self._alert_cooldowns[cooldown_key] = now
            elif s['last_tick']:
                age = now - s['last_tick'].timestamp()
                if age > 600:
                    issues.append(f'{s["region"]}: stale ({age / 60:.0f}min)')

        return issues

    def _check_inference_health(self, recent_messages: list[dict[str, Any]]) -> list[str]:
        """Track inference success/failure for model-dependent regions.

        Scans recent bus messages for inference_success metadata from
        model-dependent regions. Tracks a rolling window per region.
        Returns issues if >50% of model-dependent regions show degradation.
        """
        if time.time() < self._startup_grace_until:
            return []

        # Update rolling history from recent messages (reverse to get latest first)
        seen_this_tick: set[str] = set()
        for msg in reversed(recent_messages):
            region = msg.get('region', '')
            if region not in self._model_dependent_regions:
                continue
            if region in seen_this_tick:
                continue
            meta = msg.get('metadata', {})
            success = meta.get('inference_success')
            if success is not None:
                seen_this_tick.add(region)
                history = self._inference_history.get(region)
                if history is not None:
                    history.append(bool(success))

        # Evaluate per-region rolling success rate
        issues: list[str] = []
        degraded_count = 0
        for region in self._model_dependent_regions:
            history = self._inference_history.get(region)
            if not history or len(history) < 3:
                continue
            success_rate = sum(history) / len(history)
            if success_rate < self._inference_failure_threshold:
                degraded_count += 1
                issues.append(
                    f'{region}: inference degraded ({success_rate:.0%} success over last {len(history)} ticks)'
                )

        # If >50% of model-dependent regions are failing, log warning
        # (API-down detection now handled by _check_api_down using bus
        # inference_error messages for faster, more accurate detection)
        threshold = len(self._model_dependent_regions) * self._inference_failure_threshold
        if self._model_dependent_regions and degraded_count > threshold:
            now = time.time()
            cooldown_key = 'inference:mass_failure'
            if (now - self._alert_cooldowns.get(cooldown_key, 0)) > self._alert_cooldown:
                alert_msg = (
                    f'Brain inference alert: {degraded_count}/{len(self._model_dependent_regions)} '
                    f'model-dependent regions are failing inference. '
                    f'Ollama may be down or overloaded.'
                )
                self._alert_cooldowns[cooldown_key] = now
                logger.warning('Metacognition: %s', alert_msg)

        return issues

    def _check_api_down(self, recent_messages: list[dict[str, Any]]) -> None:
        """Detect API-down pattern from inference_error bus messages.

        If 3+ model-dependent regions report inference errors within 60 seconds,
        escalate to social_cortex for a natural operator notification instead
        of firing a generic ``notify_self`` alert.

        Also detects recovery via ``inference_recovered`` bus messages and
        publishes a recovery escalation.
        """
        now = time.time()

        if now < self._startup_grace_until:
            return

        # Scan for inference_error and inference_recovered messages
        recovered_regions: dict[str, float] = {}
        for msg in recent_messages:
            meta = msg.get('metadata', {})
            region = meta.get('region', msg.get('region', ''))

            if meta.get('inference_error') and region in self._model_dependent_regions:
                self._inference_error_timestamps[region] = msg.get('timestamp', now)

            if meta.get('inference_recovered') and region in self._model_dependent_regions:
                recovered_regions[region] = meta.get('downtime_s', 0.0)
                # Clear error tracking for this region
                self._inference_error_timestamps.pop(region, None)

        # Check for recovery — if we had notified about API down and regions are recovering
        if self._api_down_notified and recovered_regions:
            # If no more errors remain, publish recovery escalation
            active_errors = {
                r: ts for r, ts in self._inference_error_timestamps.items()
                if (now - ts) < self._api_down_window
            }
            if len(active_errors) < self._api_down_threshold:
                max_downtime = max(recovered_regions.values()) if recovered_regions else 0.0
                asyncio.create_task(self._bus.publish(
                    region='metacognition',
                    content='inference_api_recovered',
                    escalation_score=0.8,
                    metadata={
                        'type': 'api_recovered',
                        'downtime_s': round(max_downtime, 1),
                        'recovered_regions': list(recovered_regions.keys()),
                        'message_hint': 'Tell the operator you are back online',
                    },
                ))
                self._api_down_notified = False
                logger.info('Metacognition: API recovery detected, notifying social_cortex')

        # Check for API-down pattern — 3+ regions with errors within window
        active_errors = {
            r: ts for r, ts in self._inference_error_timestamps.items()
            if (now - ts) < self._api_down_window
        }

        if len(active_errors) >= self._api_down_threshold:
            cooldown_elapsed = (now - self._alert_cooldowns.get(self._api_down_cooldown_key, 0))
            if cooldown_elapsed > self._alert_cooldown and not self._api_down_notified:
                affected = list(active_errors.keys())
                asyncio.create_task(self._bus.publish(
                    region='metacognition',
                    content='inference_api_down',
                    escalation_score=0.8,
                    metadata={
                        'type': 'api_outage',
                        'affected_regions': affected,
                        'message_hint': 'Tell the operator the inference API is down and you are retrying',
                    },
                ))
                self._alert_cooldowns[self._api_down_cooldown_key] = now
                self._api_down_notified = True
                logger.warning(
                    'Metacognition: API-down pattern detected (%d regions affected: %s)',
                    len(affected), ', '.join(affected),
                )

    async def _write_health_state(
        self,
        region_issues: list[str],
        state_issues: list[str],
        inference_issues: list[str] | None = None,
    ) -> None:
        now = time.time()
        if (now - self._last_health_write) < self._health_report_interval:
            return

        inf_issues = inference_issues or []
        # Build per-region inference success rates for the health report
        inference_rates: dict[str, float | None] = {}
        for region in self._model_dependent_regions:
            history = self._inference_history.get(region)
            if history and len(history) > 0:
                inference_rates[region] = sum(history) / len(history)
            else:
                inference_rates[region] = None

        health = {
            'timestamp': now,
            'healthy': not region_issues and not state_issues and not inf_issues,
            'region_issues': region_issues,
            'state_issues': state_issues,
            'inference_issues': inf_issues,
            'inference_success_rates': inference_rates,
            'regions_tracked': {
                region: {
                    'last_seen_seconds_ago': round(now - self._last_seen.get(region, 0), 1),
                    'expected_interval': interval,
                    'status': (
                        'ok' if (now - self._last_seen.get(region, 0)) < interval * self._silence_tolerance
                        else 'silent'
                    ),
                }
                for region, interval in self._expected_intervals.items()
            },
        }
        await self.save_state(health)
        self._last_health_write = now

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        region_issues = await self._check_region_health(recent_messages)
        state_issues = await self._check_region_states()
        inference_issues = self._check_inference_health(recent_messages)
        self._check_api_down(recent_messages)
        await self._write_health_state(region_issues, state_issues, inference_issues)

        all_issues = region_issues + state_issues + inference_issues
        if all_issues:
            self._issues_history = (self._issues_history + all_issues)[-20:]
            content = f'Health issues ({len(all_issues)}): ' + '; '.join(all_issues[:5])
            logger.warning('Metacognition: %s', content)
            escalation = 0.5 if inference_issues else 0.3
            return self._make_message(
                content,
                escalation_score=escalation,
                metadata={
                    'region_issues': region_issues,
                    'state_issues': state_issues,
                    'inference_issues': inference_issues,
                    'healthy': False,
                },
            )

        regions_ok = len(self._expected_intervals)
        return self._make_message(
            f'All {regions_ok} regions healthy, state records fresh, inference nominal',
            metadata={'healthy': True, 'regions_checked': regions_ok},
        )
