"""Tests for apps.brain.state_io — atomic JSON file writes."""
from __future__ import annotations

import json
from pathlib import Path

from apps.brain.state_io import save_json_atomic


class TestSaveJsonAtomic:
    """Tests for save_json_atomic — tmp+rename JSON persistence."""

    def test_writes_valid_json(self, tmp_path: Path) -> None:
        """Written file contains valid, deserializable JSON."""
        target = tmp_path / 'state.json'
        data = {'mood': 'calm', 'score': 0.8}
        save_json_atomic(target, data)

        loaded = json.loads(target.read_text(encoding='utf-8'))
        assert loaded == data

    def test_tmp_file_does_not_persist(self, tmp_path: Path) -> None:
        """The intermediate .tmp file is removed after rename."""
        target = tmp_path / 'state.json'
        save_json_atomic(target, {'key': 'value'})

        tmp_file = target.with_suffix('.tmp')
        assert not tmp_file.exists()
        assert target.exists()

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        """Missing parent directories are created automatically."""
        target = tmp_path / 'deep' / 'nested' / 'dir' / 'state.json'
        save_json_atomic(target, {'created': True})

        assert target.exists()
        loaded = json.loads(target.read_text(encoding='utf-8'))
        assert loaded == {'created': True}

    def test_indent_parameter(self, tmp_path: Path) -> None:
        """The indent parameter controls JSON formatting."""
        target = tmp_path / 'pretty.json'
        data = {'a': 1, 'b': 2}
        save_json_atomic(target, data, indent=2)

        raw = target.read_text(encoding='utf-8')
        # Indented JSON should contain newlines and spaces
        assert '\n' in raw
        assert '  ' in raw
        loaded = json.loads(raw)
        assert loaded == data

    def test_compact_by_default(self, tmp_path: Path) -> None:
        """Without indent, JSON is written compact (no newlines)."""
        target = tmp_path / 'compact.json'
        save_json_atomic(target, {'x': 1})

        raw = target.read_text(encoding='utf-8')
        assert '\n' not in raw

    def test_overwrites_existing_file(self, tmp_path: Path) -> None:
        """Writing to an existing path replaces the content atomically."""
        target = tmp_path / 'state.json'
        save_json_atomic(target, {'version': 1})
        save_json_atomic(target, {'version': 2})

        loaded = json.loads(target.read_text(encoding='utf-8'))
        assert loaded == {'version': 2}
