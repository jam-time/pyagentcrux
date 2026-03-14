"""Dashboard models for layout, widget configuration, and user preferences."""
from __future__ import annotations

import logging

from django.db import models

from apps.core.models import TimestampedModel

__all__ = [
    'DashboardPreferences',
]

logger = logging.getLogger(__name__)

# Default widget IDs in display order
DEFAULT_WIDGET_ORDER = [
    'brain-status',
    'emotional-state',
    'conversation',
    'region-health',
    'message-bus',
    'escalations',
    'sms-feed',
    'pulse-status',
    'session-history',
    'avatar',
]

DEFAULT_WIDGET_VISIBILITY = {widget_id: True for widget_id in DEFAULT_WIDGET_ORDER}

DEFAULT_THEME = {
    'accent': '#00d4ff',
    'background': '#0a0e17',
    'card_color': 'rgba(22, 33, 62, 0.65)',
    'text_color': '#e8eaf6',
}


class DashboardPreferences(TimestampedModel):
    """Singleton preferences for the dashboard UI.

    Stores theme customization, widget ordering, visibility toggles,
    and polling configuration. Only one row should exist (pk=1).
    """

    title = models.CharField(max_length=200, default='pyagentcrux')
    subtitle = models.CharField(max_length=200, default='neural control plane')
    theme = models.JSONField(default=dict, help_text='Color overrides: accent, background, card_color, text_color')
    widget_order = models.JSONField(default=list, help_text='Ordered list of widget IDs')
    widget_visibility = models.JSONField(default=dict, help_text='Dict of widget_id: bool for show/hide')
    polling_interval = models.IntegerField(default=5, help_text='Dashboard polling interval in seconds')

    class Meta:
        verbose_name = 'dashboard preferences'
        verbose_name_plural = 'dashboard preferences'

    def __str__(self) -> str:
        return f'Dashboard Preferences (pk={self.pk})'

    def save(self, *args: object, **kwargs: object) -> None:
        """Enforce singleton pattern and fill in defaults for empty fields."""
        self.pk = 1
        if not self.theme:
            self.theme = DEFAULT_THEME.copy()
        if not self.widget_order:
            self.widget_order = DEFAULT_WIDGET_ORDER.copy()
        if not self.widget_visibility:
            self.widget_visibility = DEFAULT_WIDGET_VISIBILITY.copy()
        super().save(*args, **kwargs)

    @classmethod
    def load(cls) -> DashboardPreferences:
        """Get or create the singleton preferences instance."""
        obj, created = cls.objects.get_or_create(
            pk=1,
            defaults={
                'theme': DEFAULT_THEME.copy(),
                'widget_order': DEFAULT_WIDGET_ORDER.copy(),
                'widget_visibility': DEFAULT_WIDGET_VISIBILITY.copy(),
            },
        )
        if created:
            logger.info('Created default dashboard preferences')
        return obj
