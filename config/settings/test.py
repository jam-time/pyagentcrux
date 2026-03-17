"""Test settings for pyagentcrux.

Inherits from base with overrides for fast, isolated test runs:
- SQLite in-memory database
- No external service calls (Ollama, IMAP, SMTP disabled)
- Minimal logging
"""
import os

# Ensure agent config returns empty dict during tests
os.environ.setdefault('AGENT_CONFIG_FILE', '')

from config.settings.base import *  # noqa: F401, F403, E402

DEBUG = False

# ---------------------------------------------------------------------------
# Database — in-memory SQLite for speed
# ---------------------------------------------------------------------------

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': ':memory:',
    },
}

# ---------------------------------------------------------------------------
# Password hashing — fast hasher for tests
# ---------------------------------------------------------------------------

PASSWORD_HASHERS = [
    'django.contrib.auth.hashers.MD5PasswordHasher',
]

# ---------------------------------------------------------------------------
# Caches — local memory
# ---------------------------------------------------------------------------

CACHES = {
    'default': {
        'BACKEND': 'django.core.cache.backends.locmem.LocMemCache',
    },
}

# ---------------------------------------------------------------------------
# Channels — in-memory only
# ---------------------------------------------------------------------------

CHANNEL_LAYERS = {
    'default': {
        'BACKEND': 'channels.layers.InMemoryChannelLayer',
    },
}

# ---------------------------------------------------------------------------
# Disable external services
# ---------------------------------------------------------------------------

PYAGENTCRUX_INFERENCE_BACKEND = 'test'
PYAGENTCRUX_OLLAMA_URL = ''

PYAGENTCRUX_IMAP_HOST = ''
PYAGENTCRUX_IMAP_USERNAME = ''
PYAGENTCRUX_IMAP_PASSWORD = ''
PYAGENTCRUX_SMTP_HOST = ''
PYAGENTCRUX_SMTP_USERNAME = ''
PYAGENTCRUX_SMTP_PASSWORD = ''

# ---------------------------------------------------------------------------
# Logging — minimal, errors only
# ---------------------------------------------------------------------------

LOGGING = {
    'version': 1,
    'disable_existing_loggers': True,
    'handlers': {
        'null': {
            'class': 'logging.NullHandler',
        },
    },
    'root': {
        'handlers': ['null'],
        'level': 'CRITICAL',
    },
}
