"""Celery application configuration for pyagentcrux.

Only activates if Celery is installed and CELERY_BROKER_URL is configured.
Without Redis/Celery, heavy tasks run in threads/subprocesses instead.
"""
import contextlib
import os

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings.development')

app = None

with contextlib.suppress(ImportError):
    from celery import Celery
    from django.conf import settings

    if getattr(settings, 'CELERY_BROKER_URL', ''):
        app = Celery('pyagentcrux')
        app.config_from_object('django.conf:settings', namespace='CELERY')
        app.autodiscover_tasks()
