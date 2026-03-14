"""Forge models for image generation job tracking."""
from django.db import models

from apps.core.models import TimestampedModel


class LoraModel(TimestampedModel):
    """A LoRA model for fine-tuned image generation."""

    name = models.CharField(max_length=200)
    path = models.CharField(max_length=500)
    trigger_word = models.CharField(max_length=100, blank=True)
    is_active = models.BooleanField(default=True)

    def __str__(self) -> str:
        return self.name


class GenerationJob(TimestampedModel):
    """An image generation job with full parameter tracking."""

    prompt = models.TextField()
    negative_prompt = models.TextField(blank=True)
    lora = models.ForeignKey(LoraModel, on_delete=models.SET_NULL, null=True, blank=True)
    width = models.PositiveIntegerField(default=1024)
    height = models.PositiveIntegerField(default=1024)
    steps = models.PositiveIntegerField(default=30)
    guidance_scale = models.FloatField(default=3.5)
    seed = models.BigIntegerField(null=True, blank=True)
    output_path = models.CharField(max_length=500, blank=True)
    status = models.CharField(max_length=20, default='pending')
    error = models.TextField(blank=True)
    started_at = models.DateTimeField(null=True)
    completed_at = models.DateTimeField(null=True)

    def __str__(self) -> str:
        return f'Gen: {self.prompt[:60]} ({self.status})'
