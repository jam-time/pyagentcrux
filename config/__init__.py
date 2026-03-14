"""Django project configuration for pyagentcrux."""
from config.celery import app as celery_app  # noqa: F401 — may be None if Celery not installed

__all__ = ['celery_app']
