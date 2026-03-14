"""SMS API views — send and list messages."""
from __future__ import annotations

import logging

from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.sms.models import SMSMessage
from apps.sms.service import send_call_link, send_sms

logger = logging.getLogger(__name__)


def _sms_response(record: SMSMessage) -> dict:
    """Build a standard SMS response dict."""
    return {
        'id': record.pk,
        'text': record.text,
        'delivered': record.delivered,
        'sent_at': record.sent_at.isoformat() if record.sent_at else None,
    }


class SendSMSView(APIView):
    """POST /api/sms/send/ — Send an SMS or MMS message."""

    def post(self, request: Request) -> Response:
        message = request.data.get('message', '').strip()
        if not message:
            return Response({'error': 'message is required'}, status=400)

        image_path = request.data.get('image_path')

        try:
            record = send_sms(message, image_path=image_path)
        except RuntimeError as exc:
            return Response({'error': str(exc)}, status=502)

        return Response(_sms_response(record), status=201)


class SendCallLinkView(APIView):
    """POST /api/sms/call/ — Send a call link SMS."""

    def post(self, request: Request) -> Response:
        message = request.data.get('message')

        try:
            record = send_call_link(message)
        except RuntimeError as exc:
            return Response({'error': str(exc)}, status=502)

        return Response(_sms_response(record), status=201)


class SMSMessageListView(APIView):
    """GET /api/sms/messages/ — List SMS messages with optional filtering."""

    def get(self, request: Request) -> Response:
        qs = SMSMessage.objects.select_related('gateway').order_by('-created_at')

        direction = request.query_params.get('direction')
        if direction in ('inbound', 'outbound'):
            qs = qs.filter(direction=direction)

        raw_limit = request.query_params.get('limit', '50')
        limit = int(raw_limit) if isinstance(raw_limit, str) and raw_limit.isdigit() else 50
        limit = min(limit, 200)
        messages = list(qs[:limit].values(
            'id', 'direction', 'text', 'delivered', 'error',
            'sent_at', 'created_at',
        ))

        return Response({'messages': messages, 'count': len(messages)})
