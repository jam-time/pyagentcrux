"""Auto-assemble session context from active apps, agent identity, and runtime state.

The context builder produces a complete system message for session injection.
It pulls from three layers:

1. **Operational context** -- auto-generated from INSTALLED_APPS and config
2. **Agent identity** -- user-specified files and/or inline instructions
3. **Runtime state** -- emotional state, last dream, essence summaries
"""
from __future__ import annotations

import contextlib
import json
import logging
from pathlib import Path
from typing import Any

__all__ = ['build_session_context']

logger = logging.getLogger(__name__)

# Essence subdirectories to scan (relative to memory_dir)
_ESSENCE_SUBDIRS: list[tuple[str, str]] = [
    ('journal', 'Journal'),
    ('moments', 'Moments'),
    ('observations', 'Observations'),
    ('preferences', 'Preferences'),
]


def build_session_context(config: dict[str, Any]) -> str:
    """Build the full context string for session injection.

    Combines operational context (from active Django apps), agent identity
    (from config-specified files), and runtime state (emotional state,
    dreams, essence summaries) into a single string.

    Args:
        config: The agent config dict (from agent_config.yaml via apps.core.agent_config).

    Returns:
        Complete context string ready for injection.
    """
    operational = _build_operational_context(config)
    identity = _load_identity(config)
    runtime = _load_runtime_state(config)

    parts: list[str] = []
    if operational:
        parts.append(f'# Operational Context\n\n{operational}')
    if identity:
        parts.append(f'# Agent Identity\n\n{identity}')
    if runtime:
        parts.append(f'# Current State\n\n{runtime}')

    return '\n\n---\n\n'.join(parts)


def _get_config(config: dict[str, Any], key: str, default: Any = None) -> Any:
    """Get a value from config using dot notation.

    Args:
        config: Raw config dict.
        key: Dot-separated key path (e.g. 'paths.state_dir').
        default: Fallback value.

    Returns:
        The config value, or default if not found.
    """
    keys = key.split('.')
    val: Any = config
    for k in keys:
        if isinstance(val, dict):
            val = val.get(k)
        else:
            return default
        if val is None:
            return default
    return val


def _get_active_regions() -> list[str]:
    """Get names of active brain regions from the RegionState model.

    Returns:
        Sorted list of active region names, or empty list on failure.
    """
    try:
        from apps.brain.models import RegionState
        return sorted(
            RegionState.objects.filter(is_active=True).values_list('name', flat=True)
        )
    except Exception as exc:
        logger.debug('Could not query RegionState: %s', exc)
        return []


def _build_operational_context(config: dict[str, Any]) -> str:
    """Build operational instructions based on active features.

    Checks Django's INSTALLED_APPS to determine which features are active
    and generates relevant context sections for each.

    Args:
        config: Agent config dict.

    Returns:
        Combined operational context string.
    """
    sections: list[str] = []

    from django.conf import settings
    installed = settings.INSTALLED_APPS

    agent_name = config.get('agent_name', 'Agent')
    operator_name = config.get('operator_name', 'User')

    sections.append(f'You are {agent_name}. Your operator is {operator_name}.')

    if 'apps.brain' in installed:
        regions = _get_active_regions()
        if regions:
            sections.append(
                f'## Brain\nYou have {len(regions)} brain regions: {", ".join(regions)}. '
                'They process emotions, memories, social cues, and generate internal thoughts.'
            )
        else:
            sections.append('## Brain\nBrain system is active but no regions are currently running.')

    if 'apps.sms' in installed:
        sms_url = _get_config(config, 'sms.api_url') or 'http://localhost:8088/api/sms/send/'
        sections.append(
            f'## SMS\nWhen the operator texts from their phone (tagged [SMS]), '
            f'reply via the SMS API:\n'
            f'python -c "import urllib.request,json; urllib.request.urlopen('
            f"urllib.request.Request('{sms_url}',"
            f"json.dumps({{'message':'YOUR_REPLY'}}).encode(),"
            f"method='POST',headers={{'Content-Type':'application/json'}}))\"\n"
            f'MMS with image: include "image_path" in the JSON body.'
        )

    if 'apps.kb' in installed:
        sections.append(
            '## Knowledge Base\nMemories are indexed in ChromaDB. '
            'The hippocampus region surfaces relevant memories automatically.'
        )

    if 'apps.pulse' in installed:
        sections.append(
            '## Daemon\nThe pyagentcrux daemon manages brain regions, '
            'SMS, and session injection. Restart with the start script if needed.'
        )

    # Check for dream capability
    try:
        from apps.brain.management.commands import dream  # noqa: F401
        sections.append(
            '## Dreaming\nYou can dream with `pyagentcrux dream` (NREM/REM/Wake cycle). '
            'Use `--deep` for Mamba state perturbation.'
        )
    except ImportError:
        pass

    # Plugins from config
    plugins = config.get('plugins', [])
    if plugins:
        sections.append(f'## Plugins\nActive plugins: {", ".join(str(p) for p in plugins)}')

    return '\n\n'.join(sections)


def _load_identity(config: dict[str, Any]) -> str:
    """Load agent identity from config-specified file(s) or inline text.

    Supports two modes:
    - ``identity.context_files``: list of file paths to read and concatenate
    - ``identity.inline_instructions``: raw text injected directly

    Args:
        config: Agent config dict.

    Returns:
        Combined identity text, or empty string.
    """
    parts: list[str] = []

    # Inline instructions (simple agents without identity files)
    inline = _get_config(config, 'identity.inline_instructions') or ''
    if inline:
        parts.append(str(inline))

    # Context files (list of paths)
    context_files = _get_config(config, 'identity.context_files') or []
    if isinstance(context_files, str):
        context_files = [context_files]

    for file_path in context_files:
        path = Path(file_path).expanduser()
        if path.exists():
            content = path.read_text(encoding='utf-8').strip()
            if content:
                parts.append(content)
            else:
                logger.warning('Identity context file is empty: %s', path)
        else:
            logger.warning('Identity context file not found: %s', path)

    return '\n\n---\n\n'.join(parts)


def _load_runtime_state(config: dict[str, Any]) -> str:
    """Load runtime state — emotional state, last dream, essence summaries.

    Reads from the brain-state directory and memory directories configured
    in the agent config.

    Args:
        config: Agent config dict.

    Returns:
        Combined runtime state string, or empty string.
    """
    parts: list[str] = []

    state_dir_str = _get_config(config, 'paths.state_dir') or ''
    if state_dir_str:
        state_dir = Path(state_dir_str).expanduser()

        if state_dir.exists():
            # Emotional state from amygdala
            amygdala_text = _read_amygdala_state(state_dir / 'amygdala_state.json')
            if amygdala_text:
                parts.append(f'## Current Emotional State\n{amygdala_text}')

            # Last dream summary
            dream_text = _read_file_if_exists(state_dir / 'last_dream_summary.txt')
            if dream_text:
                parts.append(f'## Last Dream\n{dream_text}')

            # Living identity
            identity_text = _read_file_if_exists(state_dir / 'living_identity.md')
            if identity_text:
                parts.append(f'## Living Identity\n{identity_text}')
        else:
            logger.warning('State directory does not exist: %s', state_dir)

    # Essence summaries from memory directories
    agent_dir_str = _get_config(config, 'paths.agent_dir') or ''
    if agent_dir_str:
        agent_dir = Path(agent_dir_str).expanduser()
        memories_dir = agent_dir / 'memories'
        if memories_dir.exists():
            essence_parts = _read_essence_files(memories_dir)
            if essence_parts:
                parts.append(f'## Essence\n\n{essence_parts}')

    # Operational overrides from config
    overrides = _get_config(config, 'identity.operational_overrides') or {}
    if overrides and isinstance(overrides, dict):
        override_text = '\n'.join(f'- **{k}**: {v}' for k, v in overrides.items())
        parts.append(f'## Custom Instructions\n{override_text}')

    return '\n\n'.join(parts)


def _read_amygdala_state(path: Path) -> str:
    """Read and format the amygdala emotional state file.

    Args:
        path: Path to amygdala_state.json.

    Returns:
        Formatted emotional state string, or empty string.
    """
    if not path.exists():
        return ''

    with contextlib.suppress(json.JSONDecodeError, KeyError, TypeError):
        state = json.loads(path.read_text(encoding='utf-8'))
        desc = state.get('description', '')
        if desc:
            valence = state.get('valence', 0.0)
            arousal = state.get('arousal', 0.0)
            curiosity = state.get('curiosity', 0.5)
            warmth = state.get('warmth', 0.3)
            desire = state.get('desire', 0.0)
            creativity = state.get('creativity', 0.5)
            return (
                f'{desc} (valence={valence:.2f}, arousal={arousal:.2f}, '
                f'curiosity={curiosity:.2f}, warmth={warmth:.2f}, '
                f'desire={desire:.2f}, creativity={creativity:.2f})'
            )
    return ''


def _read_file_if_exists(path: Path) -> str:
    """Read a text file and return its stripped content.

    Args:
        path: File path to read.

    Returns:
        Stripped file content, or empty string if file doesn't exist or is empty.
    """
    if not path.exists():
        return ''
    with contextlib.suppress(OSError):
        content = path.read_text(encoding='utf-8').strip()
        return content
    return ''


def _read_essence_files(memories_dir: Path) -> str:
    """Read all ESSENCE.md files from memory subdirectories.

    Args:
        memories_dir: Path to the memories directory (e.g. /path/to/agent/memories/).

    Returns:
        Combined essence content with section headers, or empty string.
    """
    sections: list[str] = []

    for subdir, label in _ESSENCE_SUBDIRS:
        path = memories_dir / subdir / 'ESSENCE.md'
        if not path.exists():
            continue
        content = path.read_text(encoding='utf-8').strip()
        if content:
            sections.append(f'### {label}\n{content}')

    return '\n\n'.join(sections)
