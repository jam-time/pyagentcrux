"""Tests for apps.core.agent_config -- YAML/JSON config loader."""
from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest

from apps.core import agent_config


@pytest.fixture(autouse=True)
def _clear_config_cache() -> None:
    """Clear the lru_cache between tests so each test gets a fresh load."""
    agent_config.load.cache_clear()


class TestAgentConfig:
    """Tests for load() and get() functions."""

    def test_load_valid_yaml(self, tmp_path) -> None:
        config_file = tmp_path / 'config.yaml'
        config_file.write_text(
            'agent_name: TestBot\ninference:\n  backend: ollama\n',
            encoding='utf-8',
        )
        with patch.dict('os.environ', {'AGENT_CONFIG_FILE': str(config_file)}):
            result = agent_config.load()

        assert result['agent_name'] == 'TestBot'
        assert result['inference']['backend'] == 'ollama'

    def test_load_valid_json(self, tmp_path) -> None:
        config_file = tmp_path / 'config.json'
        config_file.write_text(
            json.dumps({'agent_name': 'JsonBot', 'version': 2}),
            encoding='utf-8',
        )
        with patch.dict('os.environ', {'AGENT_CONFIG_FILE': str(config_file)}):
            result = agent_config.load()

        assert result['agent_name'] == 'JsonBot'
        assert result['version'] == 2

    def test_load_missing_file_returns_empty(self, tmp_path) -> None:
        missing = tmp_path / 'nonexistent.yaml'
        with patch.dict('os.environ', {'AGENT_CONFIG_FILE': str(missing)}):
            result = agent_config.load()

        assert result == {}

    def test_load_unset_env_returns_empty(self) -> None:
        with patch.dict('os.environ', {'AGENT_CONFIG_FILE': ''}):
            result = agent_config.load()

        assert result == {}

    def test_nested_key_access(self, tmp_path) -> None:
        config_file = tmp_path / 'config.yaml'
        config_file.write_text(
            'paths:\n  state_dir: /tmp/state\n  memory_dir: /tmp/mem\n',
            encoding='utf-8',
        )
        with patch.dict('os.environ', {'AGENT_CONFIG_FILE': str(config_file)}):
            assert agent_config.get('paths.state_dir') == '/tmp/state'
            assert agent_config.get('paths.memory_dir') == '/tmp/mem'

    def test_brain_thresholds_section_parsing(self, tmp_path) -> None:
        config_file = tmp_path / 'config.yaml'
        config_file.write_text(
            'brain:\n  thresholds:\n    escalation: 0.7\n    cooldown: 30\n',
            encoding='utf-8',
        )
        with patch.dict('os.environ', {'AGENT_CONFIG_FILE': str(config_file)}):
            result = agent_config.load()

        assert result['brain']['thresholds']['escalation'] == 0.7
        assert result['brain']['thresholds']['cooldown'] == 30

    def test_default_values_for_missing_keys(self, tmp_path) -> None:
        config_file = tmp_path / 'config.yaml'
        config_file.write_text('agent_name: Bot\n', encoding='utf-8')
        with patch.dict('os.environ', {'AGENT_CONFIG_FILE': str(config_file)}):
            assert agent_config.get('nonexistent') is None
            assert agent_config.get('nonexistent', 'fallback') == 'fallback'
            assert agent_config.get('deep.nested.key', 42) == 42
