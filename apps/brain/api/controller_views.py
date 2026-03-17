"""Controller trigger views — generic endpoint-triggered escalations.

Controllers are defined in agent_config.yaml. Each controller with an
``endpoint`` field gets a GET route at ``/api/brain/trigger/<endpoint>``.
Hubitat device events are matched against controllers with ``source: hubitat``.

Controller triggers inject directly into the active Claude session for
instant delivery — they do NOT go through the scheduler's 60-second loop.
"""
from __future__ import annotations

import logging

from django.utils import timezone
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.brain.models import Escalation
from apps.core import agent_config
from apps.core.authentication import HubitatTokenAuth

# Brain→Pulse coupling: controllers inject stimuli directly into the pulse
# session rather than publishing to the bus. Intentional — controllers need
# synchronous injection in the HTTP request path, and the bus is async-only.
# If pulse ever runs independently, refactor to Escalation + bus message.
from apps.pulse.injection import inject_stimulus
from apps.pulse.stimulus_queue import PRIORITY_CONTROLLER

__all__ = ['ControllerTriggerView', 'CustomPromptView', 'HubitatEventView']

logger = logging.getLogger(__name__)


def _get_controllers() -> list[dict]:
    return agent_config.get('controllers', []) or []


def _inject_directly(tagged_text: str) -> bool:
    """Inject text directly into the active Claude session. Instant delivery.

    Falls back to the stimulus queue if no session is available.
    """
    return inject_stimulus(tagged_text, source='controller', priority=PRIORITY_CONTROLLER)


def _create_escalation(triggered_by: str, score: float, summary: str) -> None:
    now = timezone.now()
    Escalation.objects.create(
        triggered_by=triggered_by,
        escalation_score=score,
        context_summary=summary,
        consumed=True,
        consumed_at=now,
    )
    tagged = f'[Controller — {triggered_by}] {summary}'
    _inject_directly(tagged)
    logger.info('Controller escalation: %s (score=%.2f)', triggered_by, score)


class ControllerTriggerView(APIView):
    """GET /api/brain/trigger/<name> — fire a controller by endpoint name."""

    authentication_classes = [HubitatTokenAuth]
    permission_classes = [IsAuthenticated]

    def get(self, request: Request, name: str = '') -> Response:
        for ctrl in _get_controllers():
            if ctrl.get('endpoint') == name:
                prompt = ctrl.get('prompt', f'Controller {name} triggered.')
                score = float(ctrl.get('escalation', 0.9))
                _create_escalation(
                    triggered_by=f'controller_{name}',
                    score=score,
                    summary=prompt,
                )
                return Response({'status': 'ok', 'controller': ctrl.get('name', name)})

        return Response({'status': 'error', 'detail': f'Unknown controller: {name}'}, status=404)


class CustomPromptView(APIView):
    """POST /api/brain/trigger/prompt — fire an escalation with a custom prompt.

    Body: {"prompt": "...", "escalation": 0.9}
    """

    authentication_classes = [HubitatTokenAuth]
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        prompt = request.data.get('prompt', '').strip()
        if not prompt:
            return Response({'status': 'error', 'detail': 'Missing prompt'}, status=400)
        score = float(request.data.get('escalation', 0.9))
        _create_escalation(
            triggered_by='custom_prompt',
            score=score,
            summary=prompt,
        )
        return Response({'status': 'ok', 'prompt': prompt})


class HubitatEventView(APIView):
    """GET/POST /api/brain/hubitat/event — generic Hubitat device event.

    Matches incoming device events against controllers with ``source: hubitat``.
    """

    authentication_classes = [HubitatTokenAuth]
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        attr = request.query_params.get('name', '')
        value = request.query_params.get('value', '')
        label = request.query_params.get('displayName', '')
        return self._handle(attr, value, label)

    def post(self, request: Request) -> Response:
        attr = request.data.get('name', '')
        value = request.data.get('value', '')
        label = request.data.get('displayName', '')
        return self._handle(attr, value, label)

    def _handle(self, attr: str, val: str, label: str) -> Response:
        logger.info('Hubitat event: %r %s=%r', label, attr, val)
        label_lower = label.lower()
        matched = False

        for ctrl in _get_controllers():
            if ctrl.get('source') != 'hubitat':
                continue
            trigger = ctrl.get('trigger', {})
            if trigger.get('attribute') != attr:
                continue
            if trigger.get('value') != val:
                continue
            device_match = trigger.get('device_match', '').lower()
            if device_match and device_match not in label_lower:
                continue

            prompt = ctrl.get('prompt', f'{label} {attr}={val}')
            score = float(ctrl.get('escalation', 0.9))
            _create_escalation(
                triggered_by=f'hubitat_{ctrl.get("name", attr)}',
                score=score,
                summary=prompt,
            )
            matched = True

        return Response({
            'status': 'ok',
            'device': label,
            'value': val,
            'matched': matched,
        })
