"""Voice app configuration."""
from django.apps import AppConfig


class VoiceConfig(AppConfig):
    """Text-to-speech voice synthesis."""

    default_auto_field = 'django.db.models.BigAutoField'
    name = 'apps.voice'
    verbose_name = 'Voice'
