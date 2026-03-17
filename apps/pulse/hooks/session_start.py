#!/usr/bin/env python3
"""Generic SessionStart hook for pyagentcrux.

Reads agent_config.yaml (via AGENT_CONFIG_FILE env var), builds operational +
identity + runtime context, and injects it as a system message wrapped in an
agent-specific XML tag.

Works for any agent — no hardcoded agent names, paths, or behaviors. All
customization comes from the config file.

This hook runs OUTSIDE Django (no ORM, no settings). It reads YAML and
files directly. For the Django-aware context builder (used by internal
callers), see apps.pulse.context_builder.
"""
import contextlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

__all__ = ['main']

logger = logging.getLogger(__name__)

# Essence subdirectories to scan (relative to memories dir under agent_dir)
_ESSENCE_SUBDIRS: list[tuple[str, str]] = [
    ('journal', 'Journal'),
    ('moments', 'Moments'),
    ('observations', 'Observations'),
    ('preferences', 'Preferences'),
]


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


def _read_file_if_exists(path: Path) -> str:
    """Read a text file and return its stripped content.

    Args:
        path: File path to read.

    Returns:
        Stripped file content, or empty string if file doesn't exist.
    """
    if not path.exists():
        return ''
    with contextlib.suppress(OSError):
        return path.read_text(encoding='utf-8').strip()
    return ''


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


def _build_operational_sections(config: dict[str, Any]) -> list[str]:
    """Build operational instruction sections based on config.

    Since this hook runs outside Django, we check config keys rather than
    INSTALLED_APPS to determine what's active.

    Args:
        config: Agent config dict.

    Returns:
        List of operational context section strings.
    """
    sections: list[str] = []

    agent_name = config.get('agent_name', 'Agent')
    operator_name = config.get('operator_name', 'User')
    sections.append(f'You are {agent_name}. Your operator is {operator_name}.')

    # SMS
    sms_config = _get_config(config, 'sms')
    if sms_config is not None:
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

    # Brain regions
    brain_config = _get_config(config, 'brain')
    if brain_config:
        regions = _get_config(config, 'brain.continuous.regions') or []
        if regions:
            region_names = [r if isinstance(r, str) else r.get('name', '') for r in regions]
            sections.append(
                f'## Brain\nActive brain regions: {", ".join(region_names)}. '
                'They process emotions, memories, social cues, and generate internal thoughts.'
            )

    # Dreaming
    continuous = _get_config(config, 'brain.continuous')
    if continuous:
        sections.append(
            '## Dreaming\nYou can dream with `pyagentcrux dream` (NREM/REM/Wake cycle). '
            'Use `--deep` for Mamba state perturbation.'
        )

    # Knowledge base
    kb_config = _get_config(config, 'kb')
    if kb_config is not None:
        sections.append(
            '## Knowledge Base\nMemories are indexed in ChromaDB. '
            'The hippocampus region surfaces relevant memories automatically.'
        )

    # Plugins
    plugins = config.get('plugins', [])
    if plugins:
        sections.append(f'## Plugins\nActive plugins: {", ".join(str(p) for p in plugins)}')

    return sections


def _build_identity_sections(config: dict[str, Any]) -> list[str]:
    """Load agent identity from config-specified files and/or inline text.

    Args:
        config: Agent config dict.

    Returns:
        List of identity content strings.
    """
    parts: list[str] = []

    # Inline instructions (simple agents without identity files)
    inline = _get_config(config, 'identity.inline_instructions') or ''
    if inline:
        parts.append(str(inline))

    # Context files (list of file paths)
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
                print(f'[WARNING] Identity context file is empty: {path}', file=sys.stderr)
        else:
            print(f'[WARNING] Identity context file not found: {path}', file=sys.stderr)

    return parts


def _build_runtime_sections(config: dict[str, Any]) -> list[str]:
    """Load runtime state — emotional state, dreams, essence summaries.

    Args:
        config: Agent config dict.

    Returns:
        List of runtime state section strings.
    """
    parts: list[str] = []

    # Brain state directory
    state_dir_str = _get_config(config, 'paths.state_dir') or ''
    if state_dir_str:
        state_dir = Path(state_dir_str).expanduser()
        if state_dir.exists():
            # Emotional state
            amygdala_text = _read_amygdala_state(state_dir / 'amygdala_state.json')
            if amygdala_text:
                parts.append(f'## Current Emotional State\n{amygdala_text}')

            # Last dream
            dream_text = _read_file_if_exists(state_dir / 'last_dream_summary.txt')
            if dream_text:
                parts.append(f'## Last Dream\n{dream_text}')

            # Living identity
            identity_text = _read_file_if_exists(state_dir / 'living_identity.md')
            if identity_text:
                parts.append(f'## Living Identity\n{identity_text}')

    # Essence summaries from memory directories
    agent_dir_str = _get_config(config, 'paths.agent_dir') or ''
    if agent_dir_str:
        memories_dir = Path(agent_dir_str).expanduser() / 'memories'
        if memories_dir.exists():
            essence_sections: list[str] = []
            for subdir, label in _ESSENCE_SUBDIRS:
                essence_path = memories_dir / subdir / 'ESSENCE.md'
                content = _read_file_if_exists(essence_path)
                if content:
                    essence_sections.append(f'### {label}\n{content}')
            if essence_sections:
                joined = chr(10).join(chr(10).join([''] + [s]) for s in essence_sections).strip()
                parts.append(f'## Essence\n\n{joined}')

    # Operational overrides
    overrides = _get_config(config, 'identity.operational_overrides') or {}
    if overrides and isinstance(overrides, dict):
        override_text = '\n'.join(f'- **{k}**: {v}' for k, v in overrides.items())
        parts.append(f'## Custom Instructions\n{override_text}')

    return parts


def main() -> None:
    """Read stdin event payload and print assembled context as a system message.

    Entry point for the Claude Code SessionStart hook. Reads the agent config
    from AGENT_CONFIG_FILE, assembles all context layers, and outputs a JSON
    systemMessage to stdout.
    """
    # Consume stdin (Claude Code sends event payload; we don't need it)
    with contextlib.suppress(json.JSONDecodeError, EOFError):
        json.loads(sys.stdin.read() or '{}')

    # Load agent config
    config_path = os.environ.get('AGENT_CONFIG_FILE', '')
    if not config_path or not Path(config_path).exists():
        return  # No config = no injection

    try:
        import yaml
    except ImportError:
        print('[ERROR] PyYAML not installed -- cannot load agent config', file=sys.stderr)
        return

    with open(config_path, encoding='utf-8') as f:
        config: dict[str, Any] = yaml.safe_load(f) or {}

    # Build all context layers
    operational_sections = _build_operational_sections(config)
    identity_sections = _build_identity_sections(config)
    runtime_sections = _build_runtime_sections(config)

    # Assemble final context
    parts: list[str] = []

    if operational_sections:
        parts.append('\n\n'.join(operational_sections))

    if identity_sections:
        parts.append('\n\n---\n\n'.join(identity_sections))

    if runtime_sections:
        parts.append('\n\n'.join(runtime_sections))

    combined = '\n\n---\n\n'.join(p for p in parts if p)
    if combined:
        # Use agent name as XML tag (lowercase, hyphens for spaces)
        tag = config.get('agent_name', 'agent')
        tag = str(tag).lower().replace(' ', '-')
        print(json.dumps({'systemMessage': f'<{tag}-context>\n{combined}\n</{tag}-context>'}))


if __name__ == '__main__':
    main()
