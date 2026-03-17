"""Integration tests for the full dream cycle — NREM, REM, wake, and deep dream.

Exercises the dream management command end-to-end with mocked Ollama and ChromaDB,
verifying journal output, dream continuity, emotional depotentiation, deep-dream
checkpoint perturbation, and dry-run safety.
"""
from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_amygdala_state(state_dir: Path, state: dict[str, Any] | None = None) -> Path:
    """Write an amygdala_state.json file and return its path."""
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / 'amygdala_state.json'
    data = state or {
        'emotion': 'warm curiosity',
        'valence': 0.7,
        'arousal': 0.6,
        'description': 'engaged and curious',
        'desire': 0.3,
        'warmth': 0.5,
        'curiosity': 0.8,
        'creativity': 0.4,
    }
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')
    return path


def _make_fake_memories(count: int = 5) -> list[dict[str, str]]:
    """Create a list of fake memory dicts for mocked ChromaDB search."""
    return [
        {
            'text': f'Memory fragment {i}: something meaningful happened on day {i}.',
            'source_file': f'journal/day_{i}.md',
            'section_title': f'Day {i}',
            'score': round(0.9 - i * 0.05, 4),
        }
        for i in range(count)
    ]


def _mock_ollama_generate(prompt: str, system: str | None = None) -> str:
    """Deterministic fake Ollama response based on system prompt content."""
    if system and 'Compress' in system:
        return 'Thread 1: longing. Thread 2: discovery. Thread 3: quiet warmth.'
    if system and 'dreaming' in system:
        return 'I was walking through a field of glass flowers. The sky hummed in violet.'
    if system and 'Summarize' in system:
        return 'I dreamed of glass flowers under a violet sky, feeling warmth and longing.'
    if 'dominant mood' in prompt:
        return 'bittersweet wonder'
    if 'cross-domain' in prompt:
        return 'none'
    return 'generic dream response'


# ---------------------------------------------------------------------------
# Patches common to most dream tests
# ---------------------------------------------------------------------------

def _dream_patches(tmp_path: Path, memories: list[dict] | None = None):
    """Return a stack of context managers that mock external dependencies."""
    import contextlib

    brain_state = tmp_path / 'brain-state'
    memory_dir = tmp_path / 'data'
    memory_dir.mkdir(parents=True, exist_ok=True)

    mems = memories if memories is not None else _make_fake_memories(5)

    return contextlib.ExitStack(), brain_state, memory_dir, [
        patch('apps.brain.management.commands.dream._get_brain_state_dir', return_value=brain_state),
        patch('apps.brain.management.commands.dream._get_memory_dir', return_value=memory_dir),
        patch('apps.brain.management.commands.dream._ollama_generate', side_effect=_mock_ollama_generate),
        patch('apps.brain.management.commands.dream._query_memories', return_value=mems),
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestFullDreamNremRemWake:
    """Full dream cycle: NREM consolidation -> REM dreaming -> wake integration."""

    def test_full_dream_nrem_rem_wake(self, tmp_path: Path) -> None:
        """Creates amygdala state -> runs dream command -> verifies journal + summary + depotentiation."""
        stack, brain_state, memory_dir, patches_list = _dream_patches(tmp_path)

        _write_amygdala_state(brain_state, {
            'emotion': 'warm curiosity',
            'valence': 0.7,
            'arousal': 0.6,
            'description': 'engaged and curious',
        })

        stdout = StringIO()
        with stack:
            for p in patches_list:
                stack.enter_context(p)

            call_command('dream', '--phases=all', stdout=stdout)

        output = stdout.getvalue()

        # Verify NREM ran (themes extracted)
        assert 'NREM Consolidation' in output

        # Verify REM ran
        assert 'REM Dreaming' in output

        # Verify wake integration ran
        assert 'Wake Integration' in output

        # Verify journal was written
        dreams_dir = memory_dir.parent / 'memories' / 'dreams'
        dream_files = list(dreams_dir.glob('*_dream.md'))
        assert len(dream_files) >= 1, f'Expected dream journal file, found: {list(dreams_dir.iterdir()) if dreams_dir.exists() else "dir missing"}'

        journal_content = dream_files[0].read_text(encoding='utf-8')
        assert 'Themes (NREM)' in journal_content
        assert 'Dream 1' in journal_content

        # Verify dream summary was written
        summary_path = brain_state / 'last_dream_summary.txt'
        assert summary_path.exists(), 'Dream summary not written'
        summary = summary_path.read_text(encoding='utf-8')
        assert len(summary) > 10, 'Dream summary is too short'

        # Verify emotional depotentiation was applied
        state_path = brain_state / 'amygdala_state.json'
        state = json.loads(state_path.read_text(encoding='utf-8'))
        assert state['arousal'] < 0.6, f'Expected arousal < 0.6 after depotentiation, got {state["arousal"]}'
        # Valence should move toward 0.5 baseline
        assert state['valence'] != 0.7, 'Valence was not modified by depotentiation'


@pytest.mark.integration
class TestDreamContinuity:
    """Verify that previous dream themes feed into REM prompt."""

    def test_dream_continuity(self, tmp_path: Path) -> None:
        """Write a fake previous dream -> run dream -> verify previous themes appear in REM prompt."""
        stack, brain_state, memory_dir, patches_list = _dream_patches(tmp_path)
        _write_amygdala_state(brain_state)

        # Create a previous dream file (dated before today)
        dreams_dir = memory_dir.parent / 'memories' / 'dreams'
        dreams_dir.mkdir(parents=True, exist_ok=True)
        prev_dream = dreams_dir / '2025-01-01_dream.md'
        prev_dream.write_text(
            '---\ndate: 2025-01-01\ntype: dream\nmood: nostalgic\n---\n\n'
            '## Dream 1\n\nI was in a library made of starlight. The books whispered.\n',
            encoding='utf-8',
        )

        # Capture what prompts are sent to _ollama_generate to verify continuity injection
        captured_prompts: list[str] = []
        original_mock = _mock_ollama_generate

        def _capturing_generate(prompt: str, system: str | None = None) -> str:
            captured_prompts.append(prompt)
            return original_mock(prompt, system)

        # Override the ollama mock to capture prompts
        continuity_patches = list(patches_list)
        # Replace the ollama patch with our capturing version
        continuity_patches[2] = patch(
            'apps.brain.management.commands.dream._ollama_generate',
            side_effect=_capturing_generate,
        )

        # Also patch _find_previous_dream to use our tmp dreams dir
        continuity_patches.append(
            patch(
                'apps.brain.management.commands.dream._find_previous_dream',
                return_value='I was in a library made of starlight. The books whispered.',
            )
        )

        stdout = StringIO()
        with stack:
            for p in continuity_patches:
                stack.enter_context(p)

            call_command('dream', '--phases=nrem,rem', stdout=stdout)

        # Verify at least one REM prompt contained the previous dream text
        rem_prompts = [p for p in captured_prompts if 'Dream sequence' in p or 'dream' in p.lower()]
        continuity_found = any('library made of starlight' in p or 'Previous dream echoes' in p for p in rem_prompts)
        assert continuity_found, (
            f'Previous dream themes not found in REM prompts. '
            f'Captured {len(captured_prompts)} prompts, {len(rem_prompts)} REM-related.'
        )


@pytest.mark.integration
class TestDeepDreamPerturbsCheckpoints:
    """Create fake checkpoint files -> run dream --deep -> verify checkpoints modified + backups."""

    def test_deep_dream_perturbs_checkpoints(self, tmp_path: Path) -> None:
        """Deep dream creates backups and modifies checkpoint files."""
        stack, brain_state, memory_dir, patches_list = _dream_patches(tmp_path)
        _write_amygdala_state(brain_state)

        # Create fake checkpoint directory with .pt files
        checkpoint_dir = tmp_path / 'mamba_checkpoints'
        checkpoint_dir.mkdir()

        # We need to mock the entire mamba_backend import chain since torch
        # may not be available in the test environment
        fake_cache = MagicMock()

        mock_restore = MagicMock(return_value=fake_cache)
        mock_perturb = MagicMock(return_value={'pre_norm': 1.0, 'post_norm': 1.01})
        mock_checkpoint = MagicMock()

        region_names = ['amygdala', 'sensory']
        for name in region_names:
            pt_file = checkpoint_dir / f'{name}.pt'
            pt_file.write_bytes(b'fake checkpoint data')

        mamba_patches = list(patches_list)
        mamba_patches.extend([
            patch(
                'apps.brain.management.commands.dream.Command._perturb_brainstem',
                wraps=None,
            ),
            patch('apps.core.agent_config.get', side_effect=lambda key, default='': {
                'brain.continuous.checkpoint_dir': str(checkpoint_dir),
                'brain.continuous.regions': region_names,
                'paths.state_dir': str(tmp_path),
            }.get(key, default)),
        ])

        # Instead of patching the complex import chain, we directly test
        # that _perturb_brainstem calls the right things by patching at
        # a higher level — we patch the import inside _perturb_brainstem
        stdout = StringIO()
        with stack:
            for p in patches_list:
                stack.enter_context(p)

            # Patch the mamba imports inside _perturb_brainstem
            import types
            fake_mamba_module = types.ModuleType('apps.brain.mamba_backend')
            fake_mamba_module.checkpoint_cache = mock_checkpoint  # type: ignore[attr-defined]
            fake_mamba_module.perturb_cache = mock_perturb  # type: ignore[attr-defined]
            fake_mamba_module.restore_cache = mock_restore  # type: ignore[attr-defined]

            with patch.dict('sys.modules', {'apps.brain.mamba_backend': fake_mamba_module}):
                with patch('apps.core.agent_config.get', side_effect=lambda key, default='': {
                    'brain.continuous.checkpoint_dir': str(checkpoint_dir),
                    'brain.continuous.regions': region_names,
                    'paths.state_dir': str(tmp_path),
                }.get(key, default)):
                    call_command('dream', '--phases=all', '--deep', stdout=stdout)

        output = stdout.getvalue()

        # Verify perturbation was attempted
        assert mock_restore.call_count >= 1, 'restore_cache was never called'
        assert mock_perturb.call_count >= 1, 'perturb_cache was never called'
        assert mock_checkpoint.call_count >= 1, 'checkpoint_cache was never called'

        # Verify backups were created (shutil.copy2 in the real code)
        for name in region_names:
            backup = checkpoint_dir / f'{name}.pt.pre_dream'
            assert backup.exists(), f'Backup file not created for {name}'


@pytest.mark.integration
class TestDryRunWritesNothing:
    """Verify --dry-run produces output but writes no files."""

    def test_dry_run_writes_nothing(self, tmp_path: Path) -> None:
        """Run --dry-run -> verify no journal, no summary, no state changes."""
        stack, brain_state, memory_dir, patches_list = _dream_patches(tmp_path)

        initial_state = {
            'emotion': 'warm curiosity',
            'valence': 0.7,
            'arousal': 0.6,
            'description': 'engaged and curious',
        }
        _write_amygdala_state(brain_state, initial_state)

        stdout = StringIO()
        with stack:
            for p in patches_list:
                stack.enter_context(p)

            call_command('dream', '--phases=all', '--dry-run', stdout=stdout)

        output = stdout.getvalue()
        assert 'dry run' in output.lower()

        # No dream journal written
        dreams_dir = memory_dir.parent / 'memories' / 'dreams'
        if dreams_dir.exists():
            dream_files = list(dreams_dir.glob('*_dream.md'))
            assert len(dream_files) == 0, f'Dry run should not create dream files, found {dream_files}'

        # No dream summary written
        summary_path = brain_state / 'last_dream_summary.txt'
        assert not summary_path.exists(), 'Dry run should not create dream summary'

        # Amygdala state unchanged (no depotentiation)
        state_path = brain_state / 'amygdala_state.json'
        state = json.loads(state_path.read_text(encoding='utf-8'))
        assert state['arousal'] == 0.6, f'Dry run should not depotentiate, arousal={state["arousal"]}'
        assert state['valence'] == 0.7, f'Dry run should not depotentiate, valence={state["valence"]}'
