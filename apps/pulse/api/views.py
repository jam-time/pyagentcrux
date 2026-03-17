"""Pulse API views."""
from rest_framework import generics, status
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.pulse.models import ConsoleState, Message, PulseState, Session

from .serializers import ConsoleStateSerializer, MessageSerializer, PulseStateSerializer, SessionSerializer

__all__ = ['PulseStateView', 'MessageListView', 'SessionListView', 'ConsoleStateView']


class PulseStateView(APIView):
    """GET /api/pulse/state/ -- current pulse engine state."""

    def get(self, request) -> Response:
        """Return the current pulse state singleton."""
        try:
            state = PulseState.objects.get(pk=1)
        except PulseState.DoesNotExist:
            return Response(
                {'is_running': False, 'mode': 'not_started', 'session_count': 0},
                status=status.HTTP_200_OK,
            )
        serializer = PulseStateSerializer(state)
        return Response(serializer.data)


class MessageListView(generics.ListAPIView):
    """GET /api/pulse/messages/ -- message history (paginated, read-only).

    Supports query parameters:
        - direction: 'inbound' or 'outbound'
        - processed: 'true' or 'false'
    """

    serializer_class = MessageSerializer

    def get_queryset(self):
        """Filter messages by direction and processed status."""
        qs = Message.objects.all().order_by('-created_at')

        direction = self.request.query_params.get('direction')
        if direction in ('inbound', 'outbound'):
            qs = qs.filter(direction=direction)

        processed = self.request.query_params.get('processed')
        if processed == 'true':
            qs = qs.filter(processed=True)
        elif processed == 'false':
            qs = qs.filter(processed=False)

        return qs


class SessionListView(generics.ListAPIView):
    """GET /api/pulse/sessions/ -- session history (paginated, filterable).

    Supports query parameters:
        - session_type: filter by type (e.g., 'free_time', 'interactive')
        - model: filter by model name
    """

    serializer_class = SessionSerializer

    def get_queryset(self):
        """Filter sessions by type and model."""
        qs = Session.objects.all().order_by('-started_at')

        session_type = self.request.query_params.get('session_type')
        if session_type:
            qs = qs.filter(session_type=session_type)

        model = self.request.query_params.get('model')
        if model:
            qs = qs.filter(model=model)

        return qs


class ConsoleStateView(APIView):
    """GET /api/pulse/console/ -- current console state."""

    def get(self, request) -> Response:
        """Return the current console state."""
        try:
            state = ConsoleState.objects.get(pk=1)
        except ConsoleState.DoesNotExist:
            return Response(
                {'is_active': False, 'last_activity': None},
                status=status.HTTP_200_OK,
            )
        serializer = ConsoleStateSerializer(state)
        return Response(serializer.data)
