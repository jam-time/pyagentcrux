"""Tests for apps.core.secrets -- Fernet-encrypted secrets vault."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from apps.core import secrets


@pytest.fixture(autouse=True)
def _reset_secrets_cache() -> None:
    """Invalidate the module-level cache between tests."""
    secrets._invalidate_cache()


@pytest.fixture()
def vault_dir(tmp_path):
    """Patch _vault_dir to use a temp directory and return it."""
    with patch.object(secrets, '_vault_dir', return_value=tmp_path):
        yield tmp_path


class TestSecrets:
    """Tests for the Fernet secrets vault."""

    def test_encrypt_decrypt_roundtrip(self, vault_dir) -> None:
        secrets.set_secret('api_key', 'sk-test-12345')
        result = secrets.get_secret('api_key')
        assert result == 'sk-test-12345'

    def test_multiple_secrets_roundtrip(self, vault_dir) -> None:
        secrets.set_secret('key_a', 'value_a')
        secrets.set_secret('key_b', 'value_b')
        assert secrets.get_secret('key_a') == 'value_a'
        assert secrets.get_secret('key_b') == 'value_b'

    def test_missing_secret_raises_key_error(self, vault_dir) -> None:
        with pytest.raises(KeyError, match='nonexistent'):
            secrets.get_secret('nonexistent')

    def test_list_secrets(self, vault_dir) -> None:
        secrets.set_secret('beta', 'b')
        secrets.set_secret('alpha', 'a')
        result = secrets.list_secrets()
        assert result == ['alpha', 'beta']

    def test_remove_secret(self, vault_dir) -> None:
        secrets.set_secret('temp', 'value')
        secrets.remove_secret('temp')
        with pytest.raises(KeyError, match='temp'):
            secrets.get_secret('temp')

    def test_remove_nonexistent_raises_key_error(self, vault_dir) -> None:
        with pytest.raises(KeyError, match='ghost'):
            secrets.remove_secret('ghost')

    def test_missing_key_file_generates_new_key(self, vault_dir) -> None:
        """When no key file exists, _ensure_key generates one and writes it."""
        key = secrets._ensure_key()
        assert isinstance(key, bytes)
        assert len(key) > 0
        key_file = vault_dir / 'secrets.key'
        assert key_file.exists()
