"""DRF views for brain monitoring and control."""
from __future__ import annotations

import logging

from django.db import transaction
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.brain.api.serializers import (
    BusMessageSerializer,
    EscalationSerializer,
    ModeSwitchSerializer,
    RegionInfoSerializer,
    RegionStateSerializer,
)
from apps.brain.loader import discover_regions
from apps.brain.models import BrainMode, BusMessage, Escalation, RegionState

__all__ = [
    'BrainStateView',
    'BusMessagesView',
    'ContinuousToggleView',
    'EscalationsView',
    'ModeSwitchView',
    'RegionsView',
]

logger = logging.getLogger(__name__)


class BrainStateView(APIView):
    """GET /api/brain/state/ -- all region states."""

    def get(self, request: Request) -> Response:
        """Return all region states and the current brain mode.

        Args:
            request: The DRF request.

        Returns:
            Response with region states and current mode.
        """
        states = RegionState.objects.all().order_by('region')
        state_data = RegionStateSerializer(states, many=True).data

        current_mode = BrainMode.objects.filter(is_current=True).first()
        mode = current_mode.mode if current_mode else 'low_op'

        return Response({
            'mode': mode,
            'regions': state_data,
        })


class BusMessagesView(APIView):
    """GET /api/brain/messages/ -- recent bus messages (paginated)."""

    def get(self, request: Request) -> Response:
        """Return paginated bus messages, optionally filtered by region.

        Args:
            request: The DRF request. Supports query params:
                region: Filter by region name.
                limit: Max messages to return (default 50, max 200).

        Returns:
            Response with list of bus messages.
        """
        region = request.query_params.get('region')
        raw_limit = request.query_params.get('limit', '50')
        limit = min(int(raw_limit), 200) if raw_limit.isdigit() else 50

        qs = BusMessage.objects.all()
        if region:
            qs = qs.filter(region=region)
        qs = qs.order_by('-timestamp')[:limit]

        serializer = BusMessageSerializer(qs, many=True)
        return Response(serializer.data)


class EscalationsView(APIView):
    """GET /api/brain/escalations/ -- unconsumed escalations."""

    def get(self, request: Request) -> Response:
        """Return all unconsumed escalation events.

        Args:
            request: The DRF request. Supports query params:
                all: If 'true', return all escalations (not just unconsumed).

        Returns:
            Response with list of escalation events.
        """
        show_all = request.query_params.get('all', '').lower() == 'true'

        qs = Escalation.objects.all()
        if not show_all:
            qs = qs.filter(consumed=False)
        qs = qs.order_by('-created_at')[:50]

        serializer = EscalationSerializer(qs, many=True)
        return Response(serializer.data)


class ModeSwitchView(APIView):
    """POST /api/brain/mode/ -- switch brain mode."""

    def post(self, request: Request) -> Response:
        """Switch the brain operating mode.

        Args:
            request: The DRF request with JSON body containing 'mode'.

        Returns:
            Response with the new mode status.
        """
        serializer = ModeSwitchSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        new_mode = serializer.validated_data['mode']

        # Atomic mode switch matching BrainEngine._persist_mode() pattern
        with transaction.atomic():
            BrainMode.objects.select_for_update().filter(is_current=True).update(is_current=False)
            mode_obj = BrainMode.objects.create(mode=new_mode, is_current=True)

        logger.info('Brain mode switched to %s via API', new_mode)

        return Response(
            {
                'mode': mode_obj.mode,
                'message': f'Mode switched to {new_mode}. Restart the brain engine to apply.',
            },
            status=status.HTTP_200_OK,
        )

    def get(self, request: Request) -> Response:
        """Get the current brain mode.

        Args:
            request: The DRF request.

        Returns:
            Response with the current mode.
        """
        current = BrainMode.objects.filter(is_current=True).first()
        mode = current.mode if current else 'low_op'
        return Response({'mode': mode})


class RegionsView(APIView):
    """GET /api/brain/regions/ -- list discovered regions."""

    def get(self, request: Request) -> Response:
        """Discover and return metadata for all available brain regions.

        Args:
            request: The DRF request.

        Returns:
            Response with list of region metadata.
        """
        region_classes = discover_regions()
        region_info = [
            {
                'name': name,
                'class_name': cls.__name__,
                'module': cls.__module__,
                'default_tick_interval': cls.default_tick_interval,
                'requires_model': cls.requires_model,
                'modes': list(cls.modes),
            }
            for name, cls in sorted(region_classes.items())
        ]
        serializer = RegionInfoSerializer(region_info, many=True)
        return Response(serializer.data)


class ContinuousToggleView(APIView):
    """GET/POST /api/brain/continuous/ -- check or toggle continuous brain mode.

    GET returns current status.
    POST with {"enabled": true/false} updates agent_config.yaml and
    signals that a daemon restart is needed.
    """

    def get(self, request: Request) -> Response:
        """Return current continuous brain status."""
        from apps.core import agent_config
        cfg = agent_config.load()
        brain_cfg = cfg.get('brain', {}).get('continuous', {})
        return Response({
            'enabled': brain_cfg.get('enabled', False),
            'regions': brain_cfg.get('regions', []),
            'device': brain_cfg.get('device', 'cuda:1'),
        })

    def post(self, request: Request) -> Response:
        """Toggle continuous brain mode in agent_config.yaml and restart daemon."""
        import os
        import re
        import subprocess

        enabled = request.data.get('enabled')
        if enabled is None:
            return Response({'error': 'enabled field is required'}, status=400)

        config_path = os.environ.get('AGENT_CONFIG_FILE', '')
        if not config_path or not os.path.exists(config_path):
            return Response({'error': 'AGENT_CONFIG_FILE not set or not found'}, status=500)

        # Read and update the YAML (simple regex replace to preserve formatting)
        with open(config_path, encoding='utf-8') as f:
            content = f.read()

        old_value = 'true' if not enabled else 'false'
        new_value = 'true' if enabled else 'false'
        updated = re.sub(
            r'(continuous:\s*\n\s*enabled:\s*)' + old_value,
            r'\g<1>' + new_value,
            content,
            count=1,
        )

        if updated == content:
            # Already in desired state
            return Response({
                'enabled': enabled,
                'changed': False,
                'message': f'Already {"enabled" if enabled else "disabled"}',
            })

        with open(config_path, 'w', encoding='utf-8') as f:
            f.write(updated)

        logger.info('Continuous brain %s via API', 'enabled' if enabled else 'disabled')

        # Trigger daemon restart in background
        start_script = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))))), 'start.sh')
        restart_triggered = False
        if os.path.exists(start_script):
            subprocess.Popen(
                ['bash', start_script, config_path],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
            )
            restart_triggered = True

        return Response({
            'enabled': enabled,
            'changed': True,
            'restart_triggered': restart_triggered,
            'message': f'Continuous brain {"enabled" if enabled else "disabled"}. Daemon restarting...',
        })
