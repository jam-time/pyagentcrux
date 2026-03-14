"""Pulse API serializers."""
from rest_framework import serializers

from apps.pulse.models import ConsoleState, Message, PulseState, Session

__all__ = ['PulseStateSerializer', 'MessageSerializer', 'SessionSerializer', 'ConsoleStateSerializer']


class PulseStateSerializer(serializers.ModelSerializer):
    """Serializer for the PulseState singleton."""

    class Meta:
        model = PulseState
        fields = ['id', 'session_count', 'last_session_start', 'last_session_end', 'is_running', 'pid', 'mode',
                  'created_at', 'updated_at']
        read_only_fields = fields


class MessageSerializer(serializers.ModelSerializer):
    """Serializer for pulse messages."""

    class Meta:
        model = Message
        fields = ['id', 'direction', 'text', 'image_path', 'sender', 'processed', 'processed_at',
                  'created_at', 'updated_at']
        read_only_fields = ['id', 'created_at', 'updated_at']


class SessionSerializer(serializers.ModelSerializer):
    """Serializer for brain sessions."""

    class Meta:
        model = Session
        fields = ['id', 'pid', 'model', 'session_type', 'started_at', 'ended_at', 'token_count',
                  'created_at', 'updated_at']
        read_only_fields = fields


class ConsoleStateSerializer(serializers.ModelSerializer):
    """Serializer for console state."""

    class Meta:
        model = ConsoleState
        fields = ['id', 'last_activity', 'is_active', 'created_at', 'updated_at']
        read_only_fields = fields
