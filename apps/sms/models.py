"""SMS models for gateway configuration and message tracking."""
from django.db import models

from apps.core.models import TimestampedModel


class GatewayConfig(TimestampedModel):
    """Configuration for an email-to-SMS gateway."""

    name = models.CharField(max_length=100, default='default')
    carrier_gateway = models.CharField(max_length=200, help_text='e.g., msg.fi.google.com')
    recipient_phone = models.CharField(max_length=20)
    smtp_host = models.CharField(max_length=200, default='smtp.gmail.com')
    smtp_port = models.PositiveIntegerField(default=587)
    is_active = models.BooleanField(default=True)

    def __str__(self) -> str:
        return self.name


class SMSMessage(TimestampedModel):
    """An SMS message sent or received via the gateway."""

    gateway = models.ForeignKey(GatewayConfig, on_delete=models.SET_NULL, null=True)
    direction = models.CharField(max_length=10)
    text = models.TextField()
    sent_at = models.DateTimeField(null=True)
    delivered = models.BooleanField(default=False)
    error = models.TextField(blank=True)

    class Meta:
        verbose_name = 'SMS message'

    def __str__(self) -> str:
        return f'{self.direction}: {self.text[:60]}'
