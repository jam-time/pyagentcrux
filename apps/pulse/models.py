"""Pulse models for session management and messaging."""
from django.db import models

from apps.core.models import TimestampedModel


class PulseState(TimestampedModel):
    """Singleton-ish state tracker for the pulse service."""

    session_count = models.PositiveIntegerField(default=0)
    last_session_start = models.DateTimeField(null=True)
    last_session_end = models.DateTimeField(null=True)
    is_running = models.BooleanField(default=False)
    pid = models.PositiveIntegerField(null=True)
    mode = models.CharField(max_length=50, default='idle')

    class Meta:
        verbose_name_plural = 'pulse state'

    def __str__(self) -> str:
        return f'Pulse ({self.mode})'


class Message(TimestampedModel):
    """An inbound or outbound message in the pulse pipeline."""

    direction = models.CharField(max_length=10)  # 'inbound' | 'outbound'
    text = models.TextField()
    image_path = models.CharField(max_length=500, blank=True)
    sender = models.CharField(max_length=200, blank=True)
    processed = models.BooleanField(default=False, db_index=True)
    processed_at = models.DateTimeField(null=True)
    send_attempts = models.PositiveSmallIntegerField(default=0)
    send_failed = models.BooleanField(default=False, db_index=True)

    class Meta:
        ordering = ['created_at']
        indexes = [
            models.Index(fields=['direction', 'processed', 'created_at']),
        ]

    def __str__(self) -> str:
        return f'{self.direction}: {self.text[:80]}'


class ConsoleState(TimestampedModel):
    """Tracks console activity state."""

    last_activity = models.DateTimeField()
    is_active = models.BooleanField(default=False)

    class Meta:
        verbose_name_plural = 'console state'


class Session(TimestampedModel):
    """A brain inference session."""

    pid = models.PositiveIntegerField(null=True)
    model = models.CharField(max_length=200)
    session_type = models.CharField(max_length=50)
    started_at = models.DateTimeField()
    ended_at = models.DateTimeField(null=True)
    token_count = models.PositiveIntegerField(default=0)

    def __str__(self) -> str:
        return f'{self.session_type} session ({self.started_at})'
