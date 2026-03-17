"""Tests for apps.core.authentication -- localhost and token auth backends."""
from __future__ import annotations

import pytest
from django.test import RequestFactory, override_settings
from rest_framework.decorators import api_view, authentication_classes, permission_classes
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.test import APIRequestFactory

from apps.core.authentication import HubitatTokenAuth, LocalhostOrTokenAuth


# ---------------------------------------------------------------------------
# Minimal DRF views wired to each auth backend
# ---------------------------------------------------------------------------


@api_view(['GET'])
@authentication_classes([LocalhostOrTokenAuth])
@permission_classes([IsAuthenticated])
def _token_protected_view(request):
    return Response({'ok': True})


@api_view(['GET'])
@authentication_classes([HubitatTokenAuth])
@permission_classes([AllowAny])
def _hubitat_view(request):
    return Response({'ok': True})


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.django_db

_factory = APIRequestFactory()


class TestLocalhostOrTokenAuth:
    """Tests for LocalhostOrTokenAuth."""

    def test_localhost_passes_without_token(self) -> None:
        """Requests from 127.0.0.1 should authenticate without any token."""
        request = _factory.get('/test')
        request.META['REMOTE_ADDR'] = '127.0.0.1'
        response = _token_protected_view(request)
        assert response.status_code == 200

    def test_remote_without_token_gets_403(self) -> None:
        """Remote requests without a token should be rejected."""
        request = _factory.get('/test')
        request.META['REMOTE_ADDR'] = '192.168.1.100'
        response = _token_protected_view(request)
        assert response.status_code == 403

    @override_settings(AGENT_API_TOKEN='test-secret-token')
    def test_remote_with_valid_token_passes(self) -> None:
        """Remote requests with a valid X-Agent-Token header should pass."""
        request = _factory.get('/test', HTTP_X_AGENT_TOKEN='test-secret-token')
        request.META['REMOTE_ADDR'] = '192.168.1.100'
        response = _token_protected_view(request)
        assert response.status_code == 200


class TestHubitatTokenAuth:
    """Tests for HubitatTokenAuth."""

    @override_settings(HUBITAT_WEBHOOK_TOKEN='hub-secret')
    def test_valid_query_param_token_passes(self) -> None:
        """Hubitat endpoint with valid ?token= should authenticate."""
        request = _factory.get('/test?token=hub-secret')
        request.META['REMOTE_ADDR'] = '192.168.1.50'
        response = _hubitat_view(request)
        assert response.status_code == 200

    @override_settings(HUBITAT_WEBHOOK_TOKEN='hub-secret')
    def test_invalid_query_param_token_rejected(self) -> None:
        """Hubitat endpoint with wrong token should be rejected (AllowAny still passes, but auth returns None)."""
        request = _factory.get('/test?token=wrong-token')
        request.META['REMOTE_ADDR'] = '192.168.1.50'
        response = _hubitat_view(request)
        # AllowAny means 200 even without auth -- but the user is anonymous
        assert response.status_code == 200

    @override_settings(HUBITAT_WEBHOOK_TOKEN='hub-secret')
    def test_hubitat_with_valid_token_on_protected_endpoint(self) -> None:
        """Test HubitatTokenAuth on IsAuthenticated endpoint -- valid token passes."""
        @api_view(['GET'])
        @authentication_classes([HubitatTokenAuth])
        @permission_classes([IsAuthenticated])
        def _strict_hubitat_view(request):
            return Response({'ok': True})

        request = _factory.get('/test?token=hub-secret')
        request.META['REMOTE_ADDR'] = '192.168.1.50'
        response = _strict_hubitat_view(request)
        assert response.status_code == 200

    @override_settings(HUBITAT_WEBHOOK_TOKEN='hub-secret')
    def test_hubitat_invalid_token_on_protected_endpoint_rejected(self) -> None:
        """Test HubitatTokenAuth on IsAuthenticated endpoint -- wrong token gets 403."""
        @api_view(['GET'])
        @authentication_classes([HubitatTokenAuth])
        @permission_classes([IsAuthenticated])
        def _strict_hubitat_view(request):
            return Response({'ok': True})

        request = _factory.get('/test?token=bad')
        request.META['REMOTE_ADDR'] = '192.168.1.50'
        response = _strict_hubitat_view(request)
        assert response.status_code == 403
