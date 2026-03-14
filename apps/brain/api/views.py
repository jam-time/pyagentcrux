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
