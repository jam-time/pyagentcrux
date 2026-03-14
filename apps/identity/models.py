"""Identity models for avatar and visual identity management."""
from django.db import models

from apps.core.models import TimestampedModel


class Avatar(TimestampedModel):
    """An avatar image with metadata."""

    filename = models.CharField(max_length=500)
    description = models.TextField(blank=True)
    tags = models.JSONField(default=list)
    is_active = models.BooleanField(default=True)
    thumbnail_path = models.CharField(max_length=500, blank=True)

    def __str__(self) -> str:
        return self.filename


class ImageDescription(TimestampedModel):
    """AI-generated description of an avatar image."""

    avatar = models.OneToOneField(Avatar, on_delete=models.CASCADE, related_name='ai_description')
    description = models.TextField()
    keywords = models.JSONField(default=list)

    def __str__(self) -> str:
        return f'Description for {self.avatar.filename}'
