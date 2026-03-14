"""Plugin discovery for brain regions.

Discovers region plugins by scanning ``regions/*.py`` for BaseRegion subclasses.
"""
from __future__ import annotations

import importlib
import inspect
import logging
from pathlib import Path

from apps.brain.region import BaseRegion

__all__ = ['discover_regions']

logger = logging.getLogger(__name__)


def discover_regions() -> dict[str, type[BaseRegion]]:
    """Discover all brain region plugins.

    Scans ``regions/*.py`` for modules containing a BaseRegion subclass
    with a non-empty ``name`` attribute. If a module contains multiple
    eligible subclasses, the first one is used and a warning is logged.

    Returns:
        Dict mapping region name to region class.
    """
    regions: dict[str, type[BaseRegion]] = {}
    regions_dir = Path(__file__).parent.parent.parent / 'regions'

    for path in sorted(regions_dir.glob('*.py')):
        if path.name.startswith('_'):
            continue
        module_name = f'regions.{path.stem}'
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
        regions[chosen.name] = chosen
        logger.info('Discovered region: %s -> %s', chosen.name, chosen.__qualname__)

    logger.info('Total regions discovered: %d (%s)', len(regions), ', '.join(sorted(regions)))
    return regions
