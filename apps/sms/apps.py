"""SMS app configuration."""
from django.apps import AppConfig


class SmsConfig(AppConfig):
    """SMS gateway integration via email-to-SMS."""

    default_auto_field = 'django.db.models.BigAutoField'
    name = 'apps.sms'
    verbose_name = 'SMS'
