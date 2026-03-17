"""Base Django settings for pyagentcrux."""
from pathlib import Path

import environ

from apps.core import agent_config

BASE_DIR = Path(__file__).resolve().parent.parent.parent

env = environ.Env(
    DEBUG=(bool, False),
    ALLOWED_HOSTS=(list, []),
)

env.read_env(BASE_DIR / '.env', overwrite=False)

SECRET_KEY = env('SECRET_KEY')

DEBUG = env('DEBUG')

ALLOWED_HOSTS = env('ALLOWED_HOSTS')

# HTTPS support — trust CSRF from local network HTTPS
CSRF_TRUSTED_ORIGINS = [
    'https://localhost:8443',
]

# ---------------------------------------------------------------------------
# Application definition
# ---------------------------------------------------------------------------

INSTALLED_APPS = [
    # Django
    'daphne',
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    # Third-party
    'rest_framework',
    'channels',
    # Apps
    'apps.core',
    'apps.brain',
    'apps.kb',
    'apps.memory',
    'apps.pulse',
    'apps.dashboard',
    'apps.identity',
    'apps.voice',
    'apps.sms',
]

# Auto-discover pluggable apps from agent config (zero base code modification needed).
# Users add plugins to their agent_config.yaml:
#   plugins:
#     - assessment
#     - my_custom_app
for _app in agent_config.get('plugins', []):
    try:
        __import__(_app)
        INSTALLED_APPS.append(_app)
    except ImportError:
        import logging as _logging
        _logging.getLogger(__name__).warning('Plugin %r listed in config but not installed — skipping', _app)

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'whitenoise.middleware.WhiteNoiseMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'config.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

ASGI_APPLICATION = 'config.asgi.application'
WSGI_APPLICATION = 'config.wsgi.application'

# ---------------------------------------------------------------------------
# Database — SQLite by default, PostgreSQL via DATABASE_URL
# ---------------------------------------------------------------------------

DATABASES = {
    'default': env.db('DATABASE_URL', default=f'sqlite:///{BASE_DIR / "db.sqlite3"}'),
}

# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

# ---------------------------------------------------------------------------
# Internationalization
# ---------------------------------------------------------------------------

LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_I18N = True
USE_TZ = True

# ---------------------------------------------------------------------------
# Static files
# ---------------------------------------------------------------------------

STATIC_URL = '/static/'
STATIC_ROOT = BASE_DIR / 'static' / 'collected'
STATICFILES_DIRS = [
    BASE_DIR / 'static',
]

# ---------------------------------------------------------------------------
# Channels / WebSocket — in-memory by default, Redis via env
# ---------------------------------------------------------------------------

CHANNEL_LAYERS = {
    'default': {
        'BACKEND': 'channels.layers.InMemoryChannelLayer',
    },
}

# Override with Redis if REDIS_CHANNEL_URL is set
_redis_channel_url = env('REDIS_CHANNEL_URL', default='')
if _redis_channel_url:
    CHANNEL_LAYERS = {
        'default': {
            'BACKEND': 'channels_redis.core.RedisChannelLayer',
            'CONFIG': {
                'hosts': [_redis_channel_url],
            },
        },
    }

# ---------------------------------------------------------------------------
# Cache — local memory by default, Redis via env
# ---------------------------------------------------------------------------

_redis_cache_url = env('REDIS_CACHE_URL', default='')
if _redis_cache_url:
    CACHES = {
        'default': {
            'BACKEND': 'django.core.cache.backends.redis.RedisCache',
            'LOCATION': _redis_cache_url,
        },
    }
else:
    CACHES = {
        'default': {
            'BACKEND': 'django.core.cache.backends.locmem.LocMemCache',
        },
    }

# ---------------------------------------------------------------------------
# Celery — only configured if CELERY_BROKER_URL is set (requires Redis)
# ---------------------------------------------------------------------------

_celery_broker_url = env('CELERY_BROKER_URL', default='')
if _celery_broker_url:
    CELERY_BROKER_URL = _celery_broker_url
    CELERY_RESULT_BACKEND = _celery_broker_url
    CELERY_ACCEPT_CONTENT = ['json']
    CELERY_TASK_SERIALIZER = 'json'
    CELERY_RESULT_SERIALIZER = 'json'
    CELERY_TIMEZONE = TIME_ZONE

# ---------------------------------------------------------------------------
# Django REST Framework
# ---------------------------------------------------------------------------

REST_FRAMEWORK = {
    'DEFAULT_AUTHENTICATION_CLASSES': [
        'apps.core.authentication.LocalhostOrTokenAuth',
        'rest_framework.authentication.SessionAuthentication',
    ],
    'DEFAULT_PERMISSION_CLASSES': [
        'rest_framework.permissions.IsAuthenticated',
    ],
    'DEFAULT_PAGINATION_CLASS': 'rest_framework.pagination.PageNumberPagination',
    'PAGE_SIZE': 50,
    'DEFAULT_THROTTLE_RATES': {
        'anon': '100/hour',
        'sms_send': '30/minute',
    },
}

# ---------------------------------------------------------------------------
# API Authentication tokens
# ---------------------------------------------------------------------------

AGENT_API_TOKEN = env('AGENT_API_TOKEN', default='')
HUBITAT_WEBHOOK_TOKEN = env('HUBITAT_WEBHOOK_TOKEN', default='')

# ---------------------------------------------------------------------------
# Default primary key
# ---------------------------------------------------------------------------

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# ---------------------------------------------------------------------------
# Agent config — all agent-specific settings from AGENT_CONFIG_FILE
# ---------------------------------------------------------------------------

_agent_dir = Path(agent_config.get('paths.agent_dir', '~/.agent_data')).expanduser()

AGENT_NAME = agent_config.get('agent_name', 'Agent')
AGENT_DIR = _agent_dir
AGENT_STATE_DIR = Path(agent_config.get('paths.state_dir', str(_agent_dir / 'brain-state'))).expanduser()
LIVING_IDENTITY_PATH = AGENT_STATE_DIR / 'living_identity.md'
TOUCHSTONES_PATH = AGENT_STATE_DIR / 'touchstones.md'

# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

PYAGENTCRUX_INFERENCE_BACKEND = agent_config.get('inference.backend', 'ollama')
PYAGENTCRUX_OLLAMA_URL = agent_config.get('inference.ollama_url', 'http://localhost:11434')
PYAGENTCRUX_STATE_DIR = Path(agent_config.get('paths.state_dir', str(_agent_dir / 'brain-state'))).expanduser()

# ---------------------------------------------------------------------------
# Agent paths — used by brain regions (amygdala, prefrontal_cortex, etc.)
# ---------------------------------------------------------------------------

PYAGENTCRUX_MEMORY_DIR = Path(agent_config.get('paths.memory_dir', str(_agent_dir / 'memories'))).expanduser()
PYAGENTCRUX_AVATAR_DIR = Path(
    agent_config.get('paths.avatar_dir', str(_agent_dir / 'identity' / 'avatar'))
).expanduser()
PYAGENTCRUX_FREE_TIME_DIR = Path(
    agent_config.get('paths.free_time_dir', str(_agent_dir / 'toolbelt' / 'free_time'))
).expanduser()

# ---------------------------------------------------------------------------
# Brain daemon — region configuration
# ---------------------------------------------------------------------------

PYAGENTCRUX_OPERATOR_NAME = agent_config.get('operator_name', 'Operator')
PYAGENTCRUX_ESCALATION_THRESHOLD = float(agent_config.get('escalation_threshold', 0.75))
PYAGENTCRUX_HUBITAT_URL = agent_config.get('hubitat.url', '')
PYAGENTCRUX_HUBITAT_TOKEN = agent_config.get('hubitat.token', '')

# ---------------------------------------------------------------------------
# Brain region model overrides
# ---------------------------------------------------------------------------

PFC_MODEL = agent_config.get('models.pfc', 'qwen2.5:3b')
SOCIAL_CORTEX_MODEL = agent_config.get('models.social_cortex', 'qwen2.5:7b')
AMYGDALA_MODEL = agent_config.get('models.amygdala', 'qwen2.5:7b')
CONVERSATION_CORTEX_MODEL = agent_config.get('models.conversation_cortex', 'qwen2.5:3b')
KB_DATA_DIR = Path(agent_config.get('kb.data_dir', '')).expanduser() if agent_config.get('kb.data_dir') else None

# Collection prefix for ChromaDB — derived from agent name (e.g. "agent" -> "agent_memories")
KB_COLLECTION_PREFIX = agent_config.get('kb.collection_prefix', AGENT_NAME.lower())

# ---------------------------------------------------------------------------
# Pulse daemon — IMAP inbound SMS polling
# ---------------------------------------------------------------------------

PYAGENTCRUX_IMAP_HOST = agent_config.get('imap.host', '')
PYAGENTCRUX_IMAP_USERNAME = agent_config.get('imap.username', '')
PYAGENTCRUX_IMAP_PASSWORD = agent_config.get('imap.password', '')
PYAGENTCRUX_IMAP_POLL_INTERVAL = int(agent_config.get('imap.poll_interval', 60))
PYAGENTCRUX_SMS_SENDER = agent_config.get('sms.sender', '')

# ---------------------------------------------------------------------------
# Pulse daemon — SMTP outbound SMS via carrier gateway
# ---------------------------------------------------------------------------

PYAGENTCRUX_SMTP_HOST = agent_config.get('smtp.host', 'smtp.gmail.com')
PYAGENTCRUX_SMTP_PORT = int(agent_config.get('smtp.port', 587))
PYAGENTCRUX_SMTP_USERNAME = agent_config.get('smtp.username', '')
PYAGENTCRUX_SMTP_PASSWORD = agent_config.get('smtp.password', '')
PYAGENTCRUX_SMS_CARRIER_GATEWAY = agent_config.get('sms.carrier_gateway', '')
PYAGENTCRUX_SMS_RECIPIENT = agent_config.get('sms.recipient', '')

# ---------------------------------------------------------------------------
# Pulse daemon — model configuration
# ---------------------------------------------------------------------------

PULSE_MODEL = agent_config.get('models.pulse', 'claude-opus-4-6')

# ---------------------------------------------------------------------------
# Services — call URL for SMS invitations
# ---------------------------------------------------------------------------

AGENT_CALL_URL = agent_config.get('call_url', 'http://localhost:8088')
