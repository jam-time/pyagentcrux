"""DRF serializers for brain models."""
from __future__ import annotations

from rest_framework import serializers

from apps.brain.models import BusMessage, Escalation, RegionState

__all__ = [
    'BusMessageSerializer',
    'EscalationSerializer',
    'ModeSwitchSerializer',
    'RegionInfoSerializer',
    'RegionStateSerializer',
]


class BusMessageSerializer(serializers.ModelSerializer):
    """Serializer for bus messages."""

    class Meta:
        model = BusMessage
        fields = ['id', 'region', 'content', 'timestamp', 'escalation_score', 'metadata', 'created_at']
        read_only_fields = fields


class RegionStateSerializer(serializers.ModelSerializer):
    """Serializer for region state and health."""

    class Meta:
        model = RegionState
        fields = ['region', 'state', 'last_tick', 'tick_count', 'is_healthy', 'error_count', 'created_at', 'updated_at']
        read_only_fields = fields


class EscalationSerializer(serializers.ModelSerializer):
    """Serializer for escalation events."""

    class Meta:
        model = Escalation
        fields = [
            'id', 'triggered_by', 'escalation_score', 'context_summary',
            'recent_messages', 'consumed', 'consumed_at', 'created_at',
        ]
        read_only_fields = fields


class ModeSwitchSerializer(serializers.Serializer):
    """Serializer for mode switch requests."""

    mode = serializers.ChoiceField(choices=['low_op', 'full'])


class RegionInfoSerializer(serializers.Serializer):
    """Serializer for discovered region metadata."""

    name = serializers.CharField()
    class_name = serializers.CharField()
    module = serializers.CharField()
    default_tick_interval = serializers.FloatField()
    requires_model = serializers.BooleanField()
    modes = serializers.ListField(child=serializers.CharField())
