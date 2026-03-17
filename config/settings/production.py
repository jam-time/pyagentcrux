"""Production settings for pyagentcrux.

Expects PostgreSQL + Redis for scale. Set these environment variables:
  DATABASE_URL=postgres://user:pass@host:5432/pyagentcrux
  REDIS_CHANNEL_URL=redis://localhost:6379/0
  REDIS_CACHE_URL=redis://localhost:6379/1
  CELERY_BROKER_URL=redis://localhost:6379/2
"""
import environ  # noqa: E402

from config.settings.base import *  # noqa: F401, F403

env = environ.Env()

DEBUG = False

ALLOWED_HOSTS = env.list('ALLOWED_HOSTS')

# Security
SECURE_HSTS_SECONDS = 31536000
SECURE_HSTS_INCLUDE_SUBDOMAINS = True
SECURE_HSTS_PRELOAD = True
SECURE_SSL_REDIRECT = env.bool('SECURE_SSL_REDIRECT', default=True)
SESSION_COOKIE_SECURE = True
CSRF_COOKIE_SECURE = True
SECURE_BROWSER_XSS_FILTER = True
SECURE_CONTENT_TYPE_NOSNIFF = True
X_FRAME_OPTIONS = 'DENY'

# Production should use PostgreSQL — enforce via DATABASE_URL
DATABASES = {  # noqa: F811
    'default': env.db('DATABASE_URL'),
}

# Production should use Redis for Channels
CHANNEL_LAYERS = {  # noqa: F811
    'default': {
        'BACKEND': 'channels_redis.core.RedisChannelLayer',
        'CONFIG': {
            'hosts': [env('REDIS_CHANNEL_URL', default='redis://localhost:6379/0')],
        },
    },
}

# Production should use Redis for cache
CACHES = {  # noqa: F811
    'default': {
        'BACKEND': 'django.core.cache.backends.redis.RedisCache',
        'LOCATION': env('REDIS_CACHE_URL', default='redis://localhost:6379/1'),
    },
}
