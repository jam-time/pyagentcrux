"""Development settings for pyagentcrux.

SQLite + in-memory Channels are inherited from base.py — zero config needed.
"""
from config.settings.base import *  # noqa: F401, F403

DEBUG = True

# Django 6 always wraps APP_DIRS loaders in cached.Loader — bypass it in dev
# by switching to explicit loaders (no caching wrapper), same directories.
TEMPLATES[0]['APP_DIRS'] = False  # noqa: F405
TEMPLATES[0]['OPTIONS']['loaders'] = [  # noqa: F405
    'django.template.loaders.filesystem.Loader',
    'django.template.loaders.app_directories.Loader',
]

# WhiteNoise: serve static files directly from STATICFILES_DIRS in dev (no collectstatic needed)
WHITENOISE_USE_FINDERS = True

ALLOWED_HOSTS = ['localhost', '127.0.0.1', '::1', '192.168.4.37']

LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'timestamped': {
            'format': '%(asctime)s %(levelname)-8s %(name)s: %(message)s',
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'timestamped',
        },
    },
    'root': {
        'handlers': ['console'],
        'level': 'WARNING',
    },
    'loggers': {
        'apps': {'level': 'INFO', 'propagate': True},
        'regions': {'level': 'INFO', 'propagate': True},
        'django.request': {'level': 'WARNING', 'propagate': True},
        'daphne': {'level': 'WARNING', 'propagate': True},
    },
}
