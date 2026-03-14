"""Forge app configuration."""
from django.apps import AppConfig


class ForgeConfig(AppConfig):
    """Image generation with Stable Diffusion and LoRA models."""

    default_auto_field = 'django.db.models.BigAutoField'
    name = 'apps.forge'
    verbose_name = 'Forge'
