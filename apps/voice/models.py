"""Voice models for TTS configuration and job tracking."""
from django.db import models

from apps.core.models import TimestampedModel


class VoiceConfig(TimestampedModel):
    """Configuration for a TTS voice backend."""

    name = models.CharField(max_length=100, default='default')
    backend = models.CharField(max_length=50, default='edge')
    voice_name = models.CharField(max_length=200, default='en-US-AriaNeural')
    rate = models.CharField(max_length=20, default='+0%')
    pitch = models.CharField(max_length=20, default='+0Hz')
    is_active = models.BooleanField(default=True)

    def __str__(self) -> str:
        return f'{self.name} ({self.voice_name})'
