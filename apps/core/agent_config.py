"""Agent configuration loader.

Reads agent identity, paths, model config, and service settings from
an external YAML/JSON config file. Set AGENT_CONFIG_FILE env var to the
path of the config file. All other agent-specific settings flow through here.
"""
from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

__all__ = ['load', 'get']

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load() -> dict[str, Any]:
    """Load and cache agent config from AGENT_CONFIG_FILE.

    Returns empty dict if the env var is unset or file is missing/unreadable.
    Supports .yaml, .yml, and .json.
    """
    path_str = os.environ.get('AGENT_CONFIG_FILE', '')
    if not path_str:
        logger.warning('AGENT_CONFIG_FILE not set -- running with empty agent config')
        return {}

    path = Path(path_str).expanduser()
    if not path.exists():
        logger.warning('AGENT_CONFIG_FILE %s does not exist', path)
        return {}

    try:
        text = path.read_text(encoding='utf-8')
        if path.suffix in ('.yaml', '.yml'):
            import yaml
            return yaml.safe_load(text) or {}
        return json.loads(text)
    except Exception as exc:
        logger.error('Failed to load agent config from %s: %s', path, exc)
        return {}


_SENTINEL = object()


def get(key: str, default: Any = None) -> Any:
    """Get a value from the loaded config.

    Supports dot notation for nested access: ``get('paths.state_dir')``.

    Args:
        key: Dot-separated config key.
        default: Value returned when the key is missing.

    Returns:
        The config value, or *default* if not found.
    """
    cfg = load()
    parts = key.split('.')
    val: Any = cfg
    for part in parts:
        if not isinstance(val, dict):
            return default
        val = val.get(part, _SENTINEL)
        if val is _SENTINEL:
            return default
    return val
