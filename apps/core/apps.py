"""Core app configuration."""
from django.apps import AppConfig


class CoreConfig(AppConfig):
    """Core models and utilities shared across pyagentcrux."""

    default_auto_field = 'django.db.models.BigAutoField'
    name = 'apps.core'
    verbose_name = 'Core'
