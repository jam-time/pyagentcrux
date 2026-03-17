"""Tests for apps.pulse.context_builder."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest


class TestGetConfig:
    """Tests for the _get_config dot-notation accessor."""

    def test_simple_key(self) -> None:
        from apps.pulse.context_builder import _get_config
        assert _get_config({'agent_name': 'Bot'}, 'agent_name') == 'Bot'

    def test_nested_key(self) -> None:
        from apps.pulse.context_builder import _get_config
        config = {'paths': {'state_dir': '/tmp/state'}}
        assert _get_config(config, 'paths.state_dir') == '/tmp/state'

    def test_missing_key_returns_default(self) -> None:
        from apps.pulse.context_builder import _get_config
        assert _get_config({}, 'missing.key', 'fallback') == 'fallback'

    def test_partial_path_returns_default(self) -> None:
        from apps.pulse.context_builder import _get_config
        config = {'paths': 'not_a_dict'}
        assert _get_config(config, 'paths.state_dir', 'nope') == 'nope'

    def test_none_value_returns_default(self) -> None:
        from apps.pulse.context_builder import _get_config
        config = {'paths': {'state_dir': None}}
        assert _get_config(config, 'paths.state_dir', '/default') == '/default'


class TestReadAmygdalaState:
    """Tests for _read_amygdala_state."""

    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _read_amygdala_state
        assert _read_amygdala_state(tmp_path / 'nonexistent.json') == ''

    def test_valid_state(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _read_amygdala_state
        state_file = tmp_path / 'amygdala_state.json'
        state_file.write_text(json.dumps({
            'description': 'warmly engaged',
            'valence': 0.6,
            'arousal': 0.4,
            'curiosity': 0.7,
            'warmth': 0.8,
            'desire': 0.1,
            'creativity': 0.5,
        }), encoding='utf-8')
        result = _read_amygdala_state(state_file)
        assert 'warmly engaged' in result
        assert 'valence=0.60' in result
        assert 'curiosity=0.70' in result

    def test_empty_description_returns_empty(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _read_amygdala_state
        state_file = tmp_path / 'amygdala_state.json'
        state_file.write_text(json.dumps({'description': '', 'valence': 0.5}), encoding='utf-8')
        assert _read_amygdala_state(state_file) == ''

    def test_malformed_json_returns_empty(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _read_amygdala_state
        state_file = tmp_path / 'amygdala_state.json'
        state_file.write_text('{bad json', encoding='utf-8')
        assert _read_amygdala_state(state_file) == ''


class TestReadFileIfExists:
    """Tests for _read_file_if_exists."""

    def test_missing_file(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _read_file_if_exists
        assert _read_file_if_exists(tmp_path / 'nope.txt') == ''

    def test_existing_file(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _read_file_if_exists
        f = tmp_path / 'test.txt'
        f.write_text('  hello world  ', encoding='utf-8')
        assert _read_file_if_exists(f) == 'hello world'

    def test_empty_file(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _read_file_if_exists
        f = tmp_path / 'empty.txt'
        f.write_text('', encoding='utf-8')
        assert _read_file_if_exists(f) == ''


class TestReadEssenceFiles:
    """Tests for _read_essence_files."""

    def test_no_memories_dir(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _read_essence_files
        assert _read_essence_files(tmp_path / 'nonexistent') == ''

    def test_with_essence_files(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _read_essence_files
        journal_dir = tmp_path / 'journal'
        journal_dir.mkdir()
        (journal_dir / 'ESSENCE.md').write_text('Journal essence content', encoding='utf-8')

        moments_dir = tmp_path / 'moments'
        moments_dir.mkdir()
        (moments_dir / 'ESSENCE.md').write_text('Moments essence content', encoding='utf-8')

        result = _read_essence_files(tmp_path)
        assert '### Journal' in result
        assert 'Journal essence content' in result
        assert '### Moments' in result
        assert 'Moments essence content' in result

    def test_skips_empty_essence(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _read_essence_files
        journal_dir = tmp_path / 'journal'
        journal_dir.mkdir()
        (journal_dir / 'ESSENCE.md').write_text('', encoding='utf-8')

        result = _read_essence_files(tmp_path)
        assert result == ''


class TestLoadIdentity:
    """Tests for _load_identity."""

    def test_inline_instructions(self) -> None:
        from apps.pulse.context_builder import _load_identity
        config = {'identity': {'inline_instructions': 'Be helpful.'}}
        result = _load_identity(config)
        assert result == 'Be helpful.'

    def test_context_files(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _load_identity
        f1 = tmp_path / 'identity.md'
        f1.write_text('I am Bot.', encoding='utf-8')
        f2 = tmp_path / 'protocols.md'
        f2.write_text('Follow rules.', encoding='utf-8')

        config = {'identity': {'context_files': [str(f1), str(f2)]}}
        result = _load_identity(config)
        assert 'I am Bot.' in result
        assert 'Follow rules.' in result
        assert '---' in result  # separator between files

    def test_missing_context_file_warns(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _load_identity
        config = {'identity': {'context_files': [str(tmp_path / 'missing.md')]}}
        result = _load_identity(config)
        assert result == ''

    def test_string_context_files_coerced_to_list(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _load_identity
        f = tmp_path / 'id.md'
        f.write_text('content', encoding='utf-8')
        config = {'identity': {'context_files': str(f)}}
        result = _load_identity(config)
        assert result == 'content'

    def test_no_identity_config(self) -> None:
        from apps.pulse.context_builder import _load_identity
        assert _load_identity({}) == ''


class TestBuildOperationalContext:
    """Tests for _build_operational_context (requires Django settings mock)."""

    def test_core_identity_always_present(self, settings) -> None:
        from apps.pulse.context_builder import _build_operational_context
        settings.INSTALLED_APPS = ['apps.core']
        result = _build_operational_context({'agent_name': 'TestBot', 'operator_name': 'Tester'})
        assert 'You are TestBot' in result
        assert 'Your operator is Tester' in result

    def test_sms_section_when_installed(self, settings) -> None:
        from apps.pulse.context_builder import _build_operational_context
        settings.INSTALLED_APPS = ['apps.sms']
        result = _build_operational_context({})
        assert '## SMS' in result
        assert 'urllib.request' in result

    def test_brain_section_with_regions(self, settings) -> None:
        from apps.pulse.context_builder import _build_operational_context
        with patch('apps.pulse.context_builder._get_active_regions', return_value=['amygdala', 'sensory']):
            settings.INSTALLED_APPS = ['apps.brain']
            result = _build_operational_context({})
        assert '## Brain' in result
        assert 'amygdala, sensory' in result

    def test_plugins_section(self, settings) -> None:
        from apps.pulse.context_builder import _build_operational_context
        settings.INSTALLED_APPS = []
        result = _build_operational_context({'plugins': ['assessment', 'custom']})
        assert '## Plugins' in result
        assert 'assessment, custom' in result


class TestBuildSessionContext:
    """Tests for the top-level build_session_context function."""

    def test_empty_config_produces_minimal_output(self, settings) -> None:
        from apps.pulse.context_builder import build_session_context
        settings.INSTALLED_APPS = []
        result = build_session_context({})
        assert '# Operational Context' in result
        assert 'You are Agent' in result

    def test_all_sections_present(self, tmp_path: Path, settings) -> None:
        from apps.pulse.context_builder import build_session_context

        # Create identity file
        identity_file = tmp_path / 'identity.md'
        identity_file.write_text('I am TestBot.', encoding='utf-8')

        # Create state dir with amygdala
        state_dir = tmp_path / 'state'
        state_dir.mkdir()
        (state_dir / 'amygdala_state.json').write_text(
            json.dumps({'description': 'calm', 'valence': 0.5, 'arousal': 0.3}),
            encoding='utf-8',
        )

        config = {
            'agent_name': 'TestBot',
            'operator_name': 'Tester',
            'identity': {'context_files': [str(identity_file)]},
            'paths': {'state_dir': str(state_dir)},
        }

        settings.INSTALLED_APPS = []
        result = build_session_context(config)

        assert '# Operational Context' in result
        assert '# Agent Identity' in result
        assert 'I am TestBot.' in result
        assert '# Current State' in result
        assert 'calm' in result


class TestLoadRuntimeState:
    """Tests for _load_runtime_state."""

    def test_no_paths_returns_empty(self) -> None:
        from apps.pulse.context_builder import _load_runtime_state
        assert _load_runtime_state({}) == ''

    def test_reads_dream_and_amygdala(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _load_runtime_state
        state_dir = tmp_path / 'state'
        state_dir.mkdir()
        (state_dir / 'last_dream_summary.txt').write_text('Dreamed of clouds', encoding='utf-8')
        (state_dir / 'amygdala_state.json').write_text(
            json.dumps({'description': 'happy', 'valence': 0.8, 'arousal': 0.5}),
            encoding='utf-8',
        )

        config = {'paths': {'state_dir': str(state_dir)}}
        result = _load_runtime_state(config)
        assert 'Dreamed of clouds' in result
        assert 'happy' in result

    def test_reads_essence_files(self, tmp_path: Path) -> None:
        from apps.pulse.context_builder import _load_runtime_state
        agent_dir = tmp_path / 'agent'
        memories_dir = agent_dir / 'memories' / 'journal'
        memories_dir.mkdir(parents=True)
        (memories_dir / 'ESSENCE.md').write_text('Journal summary', encoding='utf-8')

        config = {'paths': {'agent_dir': str(agent_dir)}}
        result = _load_runtime_state(config)
        assert 'Journal' in result
        assert 'Journal summary' in result

    def test_operational_overrides(self) -> None:
        from apps.pulse.context_builder import _load_runtime_state
        config = {'identity': {'operational_overrides': {'sms': 'Always use emojis'}}}
        result = _load_runtime_state(config)
        assert '**sms**' in result
        assert 'Always use emojis' in result
