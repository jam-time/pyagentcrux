"""Dashboard app configuration."""
from django.apps import AppConfig


class DashboardConfig(AppConfig):
    """Web dashboard with pluggable widgets."""

    default_auto_field = 'django.db.models.BigAutoField'
    name = 'apps.dashboard'
    verbose_name = 'Dashboard'
