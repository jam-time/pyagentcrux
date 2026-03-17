"""DRF authentication backends for pyagentcrux.

Provides localhost auto-auth (for local development and agent-to-self calls)
and token-based auth for external/IoT integrations.
"""
from __future__ import annotations

import hmac
import logging
import warnings

from django.conf import settings
from rest_framework.authentication import BaseAuthentication
from rest_framework.request import Request

__all__ = ['LocalhostOrTokenAuth', 'HubitatTokenAuth']

logger = logging.getLogger(__name__)

if not getattr(settings, 'AGENT_API_TOKEN', ''):
    warnings.warn(
        'AGENT_API_TOKEN is empty — remote token authentication is disabled. '
        'Set AGENT_API_TOKEN in your .env file for production use.',
        stacklevel=1,
    )

_LOCALHOST_IPS = frozenset({'127.0.0.1', '::1'})


class _TokenUser:
    """Lightweight authenticated user for token/localhost auth.

    Satisfies DRF's IsAuthenticated check without requiring a database user.
    """

    is_authenticated = True
    is_active = True
    is_anonymous = False
    pk = None
    username = 'agent-token'

    def __str__(self) -> str:
        return self.username


_TOKEN_USER = _TokenUser()


def _get_client_ip(request: Request) -> str:
    """Get client IP from REMOTE_ADDR only — never trust X-Forwarded-For.

    X-Forwarded-For is user-controllable and trivially spoofable.
    If deploying behind a reverse proxy, configure the proxy to set REMOTE_ADDR.
    """
    return request.META.get('REMOTE_ADDR', '')


class LocalhostOrTokenAuth(BaseAuthentication):
    """Auto-authenticate localhost; require X-Agent-Token for remote clients."""

    def authenticate(self, request: Request) -> tuple[_TokenUser, None] | None:
        ip = _get_client_ip(request)
        if ip in _LOCALHOST_IPS:
            return _TOKEN_USER, None

        token = request.META.get('HTTP_X_AGENT_TOKEN', '')
        expected = getattr(settings, 'AGENT_API_TOKEN', '')
        if expected and hmac.compare_digest(token, expected):
            return _TOKEN_USER, None

        return None


class HubitatTokenAuth(BaseAuthentication):
    """Authenticate Hubitat webhooks via ?token= query parameter."""

    def authenticate(self, request: Request) -> tuple[_TokenUser, None] | None:
        token = request.query_params.get('token', '')
        expected = getattr(settings, 'HUBITAT_WEBHOOK_TOKEN', '')
        if expected and hmac.compare_digest(token, expected):
            return _TOKEN_USER, None

        # Fall back to localhost check for local testing
        ip = _get_client_ip(request)
        if ip in _LOCALHOST_IPS:
            return _TOKEN_USER, None

        return None
