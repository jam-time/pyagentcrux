"""Fernet-encrypted secrets vault for pyagentcrux.

Raw secret values should NEVER flow through LLM context.
Use apps.core.auth for pre-authenticated clients instead.
"""
from __future__ import annotations

import contextlib
import json
import logging
import threading
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken
from django.conf import settings

logger = logging.getLogger(__name__)


def _vault_dir() -> Path:
    """Resolve the vault directory from AGENT_DIR/toolbelt."""
    try:
        candidate = Path(settings.AGENT_DIR) / 'toolbelt'
        if (candidate / 'secrets.key').exists() or (candidate / 'secrets.enc').exists():
            return candidate
    except Exception as exc:
        logger.debug('Could not read AGENT_DIR from settings: %s', exc)
    # Last resort default
    return Path.home() / '.agent_data' / 'toolbelt'


def _key_path() -> Path:
    return _vault_dir() / 'secrets.key'


def _enc_path() -> Path:
    return _vault_dir() / 'secrets.enc'


def _ensure_key() -> bytes:
    """Return the Fernet key, generating one if it does not exist yet."""
    kp = _key_path()
    if kp.exists():
        return kp.read_bytes().strip()
    kp.parent.mkdir(parents=True, exist_ok=True)
    key = Fernet.generate_key()
    kp.write_bytes(key + b'\n')
    with contextlib.suppress(OSError):
        kp.chmod(0o600)
    return key


def _load_fernet() -> Fernet:
    return Fernet(_ensure_key())


_store_cache: dict[str, str] | None = None
_cache_lock = threading.Lock()


def _load_store() -> dict[str, str]:
    """Decrypt and return the secrets dict (cached after first load)."""
    global _store_cache
    with _cache_lock:
        if _store_cache is not None:
            return _store_cache
        ep = _enc_path()
        if not ep.exists():
            return {}
        fernet = _load_fernet()
        try:
            plaintext = fernet.decrypt(ep.read_bytes())
        except InvalidToken as err:
            raise RuntimeError(
                'Vault decryption failed -- wrong key or corrupt vault. '
                'Check secrets.key matches secrets.enc.'
            ) from err
        _store_cache = json.loads(plaintext)
        return _store_cache


def _invalidate_cache() -> None:
    global _store_cache
    with _cache_lock:
        _store_cache = None


def _save_store(store: dict[str, str]) -> None:
    with _cache_lock:
        fernet = _load_fernet()
        plaintext = json.dumps(store, sort_keys=True).encode('utf-8')
        _enc_path().write_bytes(fernet.encrypt(plaintext))
    _invalidate_cache()


def get_secret(key: str) -> str:
    """Return the decrypted value for *key*.

    WARNING: Only call from server-side code that needs raw credentials.
    Never expose in API responses.
    """
    store = _load_store()
    if key not in store:
        raise KeyError(f'Secret {key!r} not found in vault')
    return store[key]


def set_secret(key: str, value: str) -> None:
    store = _load_store()
    store[key] = value
    _save_store(store)


def remove_secret(key: str) -> None:
    store = _load_store()
    if key not in store:
        raise KeyError(f'Secret {key!r} not found in vault')
    del store[key]
    _save_store(store)


def list_secrets() -> list[str]:
    """Return sorted list of all secret key names (values never exposed)."""
    return sorted(_load_store().keys())
