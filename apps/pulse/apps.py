"""Pulse app configuration."""
from django.apps import AppConfig


class PulseConfig(AppConfig):
    """Session management, messaging pipeline, and heartbeat."""

    default_auto_field = 'django.db.models.BigAutoField'
    name = 'apps.pulse'
    verbose_name = 'Pulse'
