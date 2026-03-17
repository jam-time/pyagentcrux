"""Tests for apps.brain.loader -- region plugin discovery."""
from __future__ import annotations

import importlib
import logging
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from apps.brain.loader import discover_regions
from apps.brain.region import BaseRegion


# ── Helpers ──────────────────────────────────────────────────────────

class _FakeRegionA(BaseRegion):
    name = 'fake_a'
    modes = ('low_op', 'full')

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        return None


class _FakeRegionB(BaseRegion):
    name = 'fake_b'
    modes = ('full',)

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        return None


class _FakeRegionContinuous(BaseRegion):
    """Simulates a *_continuous.py variant for fake_a."""
    name = 'fake_a'
    modes = ('full',)

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        return None


class _NoNameRegion(BaseRegion):
    """Region with empty name -- should be skipped."""
    name = ''

    async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        return None


class _NotARegion:
    """Plain class that is not a BaseRegion subclass."""
    name = 'impostor'


def _make_module(name: str, members: dict[str, Any]) -> types.ModuleType:
    """Build a synthetic module with the given members."""
    mod = types.ModuleType(name)
    for k, v in members.items():
        setattr(mod, k, v)
    return mod


def _make_py_file(directory: Path, stem: str) -> Path:
    """Create an empty .py file in a directory."""
    p = directory / f'{stem}.py'
    p.touch()
    return p


# ── Tests ────────────────────────────────────────────────────────────

@pytest.mark.django_db
class TestDiscoverRegions:
    """Tests for the discover_regions function."""

    def test_discovers_regions_from_directory(self, tmp_path: Path):
        """Should find region classes from .py files in the regions/ directory."""
        regions_dir = tmp_path / 'regions'
        regions_dir.mkdir()
        _make_py_file(regions_dir, 'fake_a')
        _make_py_file(regions_dir, 'fake_b')

        def _import_side_effect(module_name: str) -> types.ModuleType:
            if module_name == 'regions.fake_a':
                return _make_module('regions.fake_a', {'FakeRegionA': _FakeRegionA, 'BaseRegion': BaseRegion})
            if module_name == 'regions.fake_b':
                return _make_module('regions.fake_b', {'FakeRegionB': _FakeRegionB, 'BaseRegion': BaseRegion})
            raise ImportError(f'Unexpected module: {module_name}')

        import apps.brain.loader as loader_mod
        original_file = loader_mod.__file__
        try:
            loader_mod.__file__ = str(tmp_path / 'apps' / 'brain' / 'loader.py')
            with patch('apps.brain.loader._continuous_region_names', return_value=set()), \
                 patch.object(importlib, 'import_module', side_effect=_import_side_effect):
                result = discover_regions()
        finally:
            loader_mod.__file__ = original_file

        assert 'fake_a' in result
        assert 'fake_b' in result
        assert result['fake_a'] is _FakeRegionA
        assert result['fake_b'] is _FakeRegionB

    def test_skips_dunder_files(self, tmp_path: Path):
        """Files starting with _ (like __init__.py) should be skipped."""
        regions_dir = tmp_path / 'regions'
        regions_dir.mkdir()
        _make_py_file(regions_dir, '__init__')
        _make_py_file(regions_dir, '_private')
        _make_py_file(regions_dir, 'fake_a')

        def _import_side_effect(module_name: str) -> types.ModuleType:
            if module_name == 'regions.fake_a':
                return _make_module('regions.fake_a', {'FakeRegionA': _FakeRegionA, 'BaseRegion': BaseRegion})
            raise ImportError(f'Should not import: {module_name}')

        import apps.brain.loader as loader_mod
        original_file = loader_mod.__file__
        try:
            loader_mod.__file__ = str(tmp_path / 'apps' / 'brain' / 'loader.py')
            with patch('apps.brain.loader._continuous_region_names', return_value=set()), \
                 patch.object(importlib, 'import_module', side_effect=_import_side_effect):
                result = discover_regions()
        finally:
            loader_mod.__file__ = original_file

        assert len(result) == 1
        assert 'fake_a' in result

    def test_handles_import_failure_gracefully(self, tmp_path: Path, caplog: pytest.LogCaptureFixture):
        """A module that fails to import should be logged and skipped."""
        regions_dir = tmp_path / 'regions'
        regions_dir.mkdir()
        _make_py_file(regions_dir, 'broken')
        _make_py_file(regions_dir, 'fake_a')

        def _import_side_effect(module_name: str) -> types.ModuleType:
            if module_name == 'regions.broken':
                raise SyntaxError('invalid syntax')
            if module_name == 'regions.fake_a':
                return _make_module('regions.fake_a', {'FakeRegionA': _FakeRegionA, 'BaseRegion': BaseRegion})
            raise ImportError(f'Unexpected: {module_name}')

        import apps.brain.loader as loader_mod
        original_file = loader_mod.__file__
        try:
            loader_mod.__file__ = str(tmp_path / 'apps' / 'brain' / 'loader.py')
            with patch('apps.brain.loader._continuous_region_names', return_value=set()), \
                 patch.object(importlib, 'import_module', side_effect=_import_side_effect), \
                 caplog.at_level(logging.WARNING, logger='apps.brain.loader'):
                result = discover_regions()
        finally:
            loader_mod.__file__ = original_file

        assert 'fake_a' in result
        assert 'broken' not in [r.name for r in result.values()]
        assert any('Failed to import' in r.message for r in caplog.records)

    def test_no_region_subclass_in_module_logs_warning(self, tmp_path: Path, caplog: pytest.LogCaptureFixture):
        """Module with no BaseRegion subclass should produce a warning."""
        regions_dir = tmp_path / 'regions'
        regions_dir.mkdir()
        _make_py_file(regions_dir, 'empty_mod')

        def _import_side_effect(module_name: str) -> types.ModuleType:
            return _make_module('regions.empty_mod', {'SomeHelper': _NotARegion})

        import apps.brain.loader as loader_mod
        original_file = loader_mod.__file__
        try:
            loader_mod.__file__ = str(tmp_path / 'apps' / 'brain' / 'loader.py')
            with patch('apps.brain.loader._continuous_region_names', return_value=set()), \
                 patch.object(importlib, 'import_module', side_effect=_import_side_effect), \
                 caplog.at_level(logging.WARNING, logger='apps.brain.loader'):
                result = discover_regions()
        finally:
            loader_mod.__file__ = original_file

        assert len(result) == 0
        assert any('No BaseRegion subclass found' in r.message for r in caplog.records)

    def test_module_with_empty_name_region_skipped(self, tmp_path: Path, caplog: pytest.LogCaptureFixture):
        """Region class with name='' should be filtered out (cls.name is falsy)."""
        regions_dir = tmp_path / 'regions'
        regions_dir.mkdir()
        _make_py_file(regions_dir, 'noname')

        def _import_side_effect(module_name: str) -> types.ModuleType:
            return _make_module('regions.noname', {
                'NoNameRegion': _NoNameRegion,
                'BaseRegion': BaseRegion,
            })

        import apps.brain.loader as loader_mod
        original_file = loader_mod.__file__
        try:
            loader_mod.__file__ = str(tmp_path / 'apps' / 'brain' / 'loader.py')
            with patch('apps.brain.loader._continuous_region_names', return_value=set()), \
                 patch.object(importlib, 'import_module', side_effect=_import_side_effect), \
                 caplog.at_level(logging.WARNING, logger='apps.brain.loader'):
                result = discover_regions()
        finally:
            loader_mod.__file__ = original_file

        assert len(result) == 0
        assert any('No BaseRegion subclass found' in r.message for r in caplog.records)

    def test_multiple_classes_uses_first_and_warns(self, tmp_path: Path, caplog: pytest.LogCaptureFixture):
        """Module with multiple BaseRegion subclasses should use the first and log a warning."""
        regions_dir = tmp_path / 'regions'
        regions_dir.mkdir()
        _make_py_file(regions_dir, 'multi')

        class _Extra(BaseRegion):
            name = 'extra'
            async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
                return None

        def _import_side_effect(module_name: str) -> types.ModuleType:
            return _make_module('regions.multi', {
                'FakeRegionA': _FakeRegionA,
                'Extra': _Extra,
                'BaseRegion': BaseRegion,
            })

        import apps.brain.loader as loader_mod
        original_file = loader_mod.__file__
        try:
            loader_mod.__file__ = str(tmp_path / 'apps' / 'brain' / 'loader.py')
            with patch('apps.brain.loader._continuous_region_names', return_value=set()), \
                 patch.object(importlib, 'import_module', side_effect=_import_side_effect), \
                 caplog.at_level(logging.WARNING, logger='apps.brain.loader'):
                result = discover_regions()
        finally:
            loader_mod.__file__ = original_file

        # Should have used the first candidate
        assert len(result) >= 1
        assert any('Multiple BaseRegion subclasses' in r.message for r in caplog.records)

    def test_continuous_variant_replaces_tick_based_when_enabled(self, tmp_path: Path):
        """When continuous mode is enabled for a region, the *_continuous.py file should be loaded instead."""
        regions_dir = tmp_path / 'regions'
        regions_dir.mkdir()
        _make_py_file(regions_dir, 'fake_a')
        _make_py_file(regions_dir, 'fake_a_continuous')

        def _import_side_effect(module_name: str) -> types.ModuleType:
            if module_name == 'regions.fake_a':
                return _make_module('regions.fake_a', {'FakeRegionA': _FakeRegionA, 'BaseRegion': BaseRegion})
            if module_name == 'regions.fake_a_continuous':
                return _make_module('regions.fake_a_continuous', {
                    'FakeRegionContinuous': _FakeRegionContinuous,
                    'BaseRegion': BaseRegion,
                })
            raise ImportError(f'Unexpected: {module_name}')

        import apps.brain.loader as loader_mod
        original_file = loader_mod.__file__
        try:
            loader_mod.__file__ = str(tmp_path / 'apps' / 'brain' / 'loader.py')
            with patch('apps.brain.loader._continuous_region_names', return_value={'fake_a'}), \
                 patch.object(importlib, 'import_module', side_effect=_import_side_effect):
                result = discover_regions()
        finally:
            loader_mod.__file__ = original_file

        assert 'fake_a' in result
        assert result['fake_a'] is _FakeRegionContinuous

    def test_continuous_variant_skipped_when_not_enabled(self, tmp_path: Path):
        """When continuous mode is disabled, *_continuous.py files should be skipped."""
        regions_dir = tmp_path / 'regions'
        regions_dir.mkdir()
        _make_py_file(regions_dir, 'fake_a')
        _make_py_file(regions_dir, 'fake_a_continuous')

        def _import_side_effect(module_name: str) -> types.ModuleType:
            if module_name == 'regions.fake_a':
                return _make_module('regions.fake_a', {'FakeRegionA': _FakeRegionA, 'BaseRegion': BaseRegion})
            if module_name == 'regions.fake_a_continuous':
                return _make_module('regions.fake_a_continuous', {
                    'FakeRegionContinuous': _FakeRegionContinuous,
                    'BaseRegion': BaseRegion,
                })
            raise ImportError(f'Unexpected: {module_name}')

        import apps.brain.loader as loader_mod
        original_file = loader_mod.__file__
        try:
            loader_mod.__file__ = str(tmp_path / 'apps' / 'brain' / 'loader.py')
            with patch('apps.brain.loader._continuous_region_names', return_value=set()), \
                 patch.object(importlib, 'import_module', side_effect=_import_side_effect):
                result = discover_regions()
        finally:
            loader_mod.__file__ = original_file

        assert 'fake_a' in result
        assert result['fake_a'] is _FakeRegionA

    def test_region_name_uniqueness_last_wins(self, tmp_path: Path):
        """If two different files produce the same region name, the last one (sorted) wins."""
        regions_dir = tmp_path / 'regions'
        regions_dir.mkdir()
        _make_py_file(regions_dir, 'aaa_first')
        _make_py_file(regions_dir, 'zzz_second')

        class _SameNameFirst(BaseRegion):
            name = 'duplicate'
            async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
                return None

        class _SameNameSecond(BaseRegion):
            name = 'duplicate'
            async def _process(self, recent_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
                return None

        def _import_side_effect(module_name: str) -> types.ModuleType:
            if module_name == 'regions.aaa_first':
                return _make_module('regions.aaa_first', {'First': _SameNameFirst, 'BaseRegion': BaseRegion})
            if module_name == 'regions.zzz_second':
                return _make_module('regions.zzz_second', {'Second': _SameNameSecond, 'BaseRegion': BaseRegion})
            raise ImportError(f'Unexpected: {module_name}')

        import apps.brain.loader as loader_mod
        original_file = loader_mod.__file__
        try:
            loader_mod.__file__ = str(tmp_path / 'apps' / 'brain' / 'loader.py')
            with patch('apps.brain.loader._continuous_region_names', return_value=set()), \
                 patch.object(importlib, 'import_module', side_effect=_import_side_effect):
                result = discover_regions()
        finally:
            loader_mod.__file__ = original_file

        # Files are sorted, so zzz_second comes last and overwrites aaa_first
        assert result['duplicate'] is _SameNameSecond

    def test_empty_regions_directory(self, tmp_path: Path):
        """Empty regions directory should return an empty dict."""
        regions_dir = tmp_path / 'regions'
        regions_dir.mkdir()

        import apps.brain.loader as loader_mod
        original_file = loader_mod.__file__
        try:
            loader_mod.__file__ = str(tmp_path / 'apps' / 'brain' / 'loader.py')
            with patch('apps.brain.loader._continuous_region_names', return_value=set()):
                result = discover_regions()
        finally:
            loader_mod.__file__ = original_file

        assert result == {}


class TestContinuousRegionNames:
    """Tests for the _continuous_region_names helper."""

    def test_returns_empty_set_when_disabled(self):
        """Should return empty set when continuous.enabled is False."""
        from apps.brain.loader import _continuous_region_names

        with patch('apps.brain.loader.agent_config') as mock_cfg:
            mock_cfg.load.return_value = {'brain': {'continuous': {'enabled': False, 'regions': ['amygdala']}}}
            result = _continuous_region_names()

        assert result == set()

    def test_returns_empty_set_when_no_config(self):
        """Should return empty set when brain.continuous section is missing."""
        from apps.brain.loader import _continuous_region_names

        with patch('apps.brain.loader.agent_config') as mock_cfg:
            mock_cfg.load.return_value = {}
            result = _continuous_region_names()

        assert result == set()

    def test_returns_region_names_when_enabled(self):
        """Should return the configured region names when enabled."""
        from apps.brain.loader import _continuous_region_names

        with patch('apps.brain.loader.agent_config') as mock_cfg:
            mock_cfg.load.return_value = {
                'brain': {'continuous': {'enabled': True, 'regions': ['amygdala', 'sensory']}},
            }
            result = _continuous_region_names()

        assert result == {'amygdala', 'sensory'}
