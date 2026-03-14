"""Identity app configuration."""
from django.apps import AppConfig


class IdentityConfig(AppConfig):
    """Avatar management and visual identity."""

    default_auto_field = 'django.db.models.BigAutoField'
    name = 'apps.identity'
    verbose_name = 'Identity'
