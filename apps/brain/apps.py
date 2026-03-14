"""Brain app configuration."""
from django.apps import AppConfig


class BrainConfig(AppConfig):
    """Brain coordination, bus messaging, and region state tracking."""

    default_auto_field = 'django.db.models.BigAutoField'
    name = 'apps.brain'
    verbose_name = 'Brain'
