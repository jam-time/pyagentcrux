"""Plugin discovery for brain regions.

Discovers region plugins by scanning ``regions/*.py`` for BaseRegion subclasses.
When continuous brain mode is enabled, ``*_continuous.py`` variants replace
their tick-based counterparts for configured regions.
"""
from __future__ import annotations

import importlib
import inspect
import logging
from pathlib import Path

from apps.brain.region import BaseRegion
from apps.core import agent_config

__all__ = ['discover_regions']

logger = logging.getLogger(__name__)


def _continuous_region_names() -> set[str]:
    """Return region names that should use continuous variants, or empty set if disabled."""
    cfg = agent_config.load()
    brain_cfg = cfg.get('brain', {}).get('continuous', {})
    if not brain_cfg.get('enabled', False):
        return set()
    return set(brain_cfg.get('regions', []))


def discover_regions() -> dict[str, type[BaseRegion]]:
    """Discover all brain region plugins.

    Scans ``regions/*.py`` for modules containing a BaseRegion subclass
    with a non-empty ``name`` attribute. When continuous mode is enabled,
    continuous variants (``*_continuous.py``) take priority for configured
    regions, and the tick-based originals are skipped.

    Returns:
        Dict mapping region name to region class.
    """
    continuous_names = _continuous_region_names()
    if continuous_names:
        logger.info('Continuous brain enabled for regions: %s', ', '.join(sorted(continuous_names)))

    regions: dict[str, type[BaseRegion]] = {}
    regions_dir = Path(__file__).parent.parent.parent / 'regions'

    for path in sorted(regions_dir.glob('*.py')):
        if path.name.startswith('_'):
            continue

        stem = path.stem
        is_continuous_file = stem.endswith('_continuous')

        module_name = f'regions.{stem}'
        try:
            mod = importlib.import_module(module_name)
        except Exception:
            logger.exception('Failed to import region module %s', module_name)
            continue

        candidates: list[type[BaseRegion]] = [
            cls
            for _, cls in inspect.getmembers(mod, inspect.isclass)
            if issubclass(cls, BaseRegion) and cls is not BaseRegion and cls.name
        ]

        if not candidates:
            logger.warning('No BaseRegion subclass found in %s', module_name)
            continue

        if len(candidates) > 1:
            logger.warning(
                'Multiple BaseRegion subclasses in %s: %s — using %s',
                module_name,
                ', '.join(c.__qualname__ for c in candidates),
                candidates[0].__qualname__,
            )

        chosen = candidates[0]
        region_name = chosen.name

        # Decide whether to use this class based on continuous mode
        if is_continuous_file and region_name not in continuous_names:
            # Continuous file exists but this region isn't enabled for continuous
            logger.debug('Skipping continuous variant %s (not enabled)', module_name)
            continue

        if not is_continuous_file and region_name in continuous_names:
            # Tick-based file for a region that should be continuous — skip it
            # (the continuous variant will be loaded from the *_continuous.py file)
            logger.info('Skipping tick-based %s (continuous mode enabled)', module_name)
            continue

        regions[region_name] = chosen
        variant = 'continuous' if is_continuous_file else 'tick-based'
        logger.info('Discovered region: %s -> %s (%s)', region_name, chosen.__qualname__, variant)

    logger.info('Total regions discovered: %d (%s)', len(regions), ', '.join(sorted(regions)))
    return regions
