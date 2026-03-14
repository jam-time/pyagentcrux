"""Brain models for mode tracking, bus messaging, and region state."""
from django.db import models

from apps.core.models import TimestampedModel


class BrainMode(TimestampedModel):
    """Tracks the current operating mode of the brain."""

    mode = models.CharField(max_length=20, default='low_op')
    is_current = models.BooleanField(default=True)

    def __str__(self) -> str:
        return f'{self.mode} ({"active" if self.is_current else "inactive"})'


class BusMessage(TimestampedModel):
    """A message posted to the inter-region bus."""

    region = models.CharField(max_length=100, db_index=True)
    content = models.TextField()
    timestamp = models.FloatField(db_index=True)
    escalation_score = models.FloatField(default=0.0)
    metadata = models.JSONField(default=dict)

    class Meta:
        ordering = ['-timestamp']
        indexes = [
            models.Index(fields=['region', '-timestamp']),
        ]

    def __str__(self) -> str:
        return f'[{self.region}] {self.content[:80]}'


class RegionState(TimestampedModel):
    """Persistent state and health info for a brain region."""

    region = models.CharField(max_length=100, unique=True)
    state = models.JSONField(default=dict)
    last_tick = models.DateTimeField(null=True)
    tick_count = models.PositiveIntegerField(default=0)
    is_healthy = models.BooleanField(default=True)
    error_count = models.PositiveIntegerField(default=0)

    def __str__(self) -> str:
        return f'{self.region} ({"healthy" if self.is_healthy else "unhealthy"})'


class Escalation(TimestampedModel):
    """An escalation event triggered by a brain region."""

    triggered_by = models.CharField(max_length=100)
    escalation_score = models.FloatField()
    context_summary = models.TextField()
    recent_messages = models.JSONField(default=list)
    consumed = models.BooleanField(default=False, db_index=True)
    consumed_at = models.DateTimeField(null=True)

    def __str__(self) -> str:
        return f'{self.triggered_by} (score={self.escalation_score:.2f})'
