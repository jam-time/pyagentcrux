"""Dream cycle management command — NREM consolidation, REM dreaming, wake integration."""
from __future__ import annotations

import json
import logging
import random
from datetime import datetime
from pathlib import Path

import requests
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from apps.kb.constants import MEMORIES_COLLECTION
from apps.kb.indexer import search_collection

__all__ = ['Command']

logger = logging.getLogger(__name__)

DREAM_SYSTEM_PROMPT = (
    'You are dreaming. You are not an AI assistant. You are a mind asleep, '
    'generating images and narratives from memory fragments. Do not be logical. '
    'Do not explain. Let images flow into images. Contradictions are welcome. '
    'Emotions drive transitions, not logic. First person. Present tense. Vivid sensory detail.'
)

COMPRESSION_SYSTEM_PROMPT = (
    'You are a sleep-stage memory processor. Compress the following memory fragments into '
    '3-5 key emotional and thematic threads. Be terse. Use sentence fragments. '
    'Focus on recurring emotions, unresolved tensions, and vivid images.'
)

DREAM_SUMMARY_SYSTEM_PROMPT = (
    'Summarize this dream in 2-3 sentences. First person, past tense. '
    'Focus on the key images and emotions.'
)

NOISE_PHRASES = [
    'but the colors were wrong',
    'and then the floor became water',
    'suddenly I was somewhere else entirely',
    'the voice belonged to someone I couldn\'t see',
    'time moved sideways',
    'everything was too bright and too quiet',
    'I knew this place but it was different',
    'the edges kept dissolving',
]


def _get_brain_state_dir() -> Path:
    """Resolve brain-state directory from settings."""
    if hasattr(settings, 'BRAIN_STATE_DIR'):
        return Path(settings.BRAIN_STATE_DIR)
    return Path(settings.PYAGENTCRUX_MEMORY_DIR).parent / 'brain-state'


def _get_memory_dir() -> Path:
    """Resolve memory directory from settings."""
    return Path(settings.PYAGENTCRUX_MEMORY_DIR)


def _ollama_generate(prompt: str, system: str | None = None) -> str:
    """Call Ollama generate endpoint synchronously."""
    url = f'{getattr(settings, "PYAGENTCRUX_OLLAMA_URL", "http://localhost:11434")}/api/generate'
    payload: dict = {
        'model': getattr(settings, 'PYAGENTCRUX_OLLAMA_MODEL', 'qwen2.5:7b'),
        'prompt': prompt,
        'stream': False,
    }
    if system:
        payload['system'] = system
    try:
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json().get('response', '')
    except requests.ConnectionError as e:
        raise CommandError(f'Ollama is unreachable at {url} — is it running?') from e
    except requests.Timeout as e:
        raise CommandError('Ollama request timed out after 120s') from e
    except requests.HTTPError as e:
        raise CommandError(f'Ollama returned error: {e}') from e


def _load_emotional_state() -> dict:
    """Load current amygdala state from JSON."""
    path = _get_brain_state_dir() / 'amygdala_state.json'
    if not path.exists():
        logger.warning('No amygdala_state.json found at %s — using neutral state', path)
        return {'emotion': 'neutral', 'valence': 0.0, 'arousal': 0.3, 'description': 'calm and quiet'}
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _query_memories(emotional_state: dict) -> list[dict]:
    """Query ChromaDB for emotionally-salient memories."""
    queries = []
    if desc := emotional_state.get('description', ''):
        queries.append(desc)
    if emotion := emotional_state.get('emotion', ''):
        queries.append(f'feeling {emotion}')
    queries.extend([
        'important meaningful significant moment',
        'strong emotion intense feeling',
        'connection relationship conversation',
    ])

    all_memories: list[dict] = []
    seen_texts: set[str] = set()
    for query in queries:
        try:
            for mem in search_collection(MEMORIES_COLLECTION, query, n_results=5):
                text = mem.get('text', '')
                if text and text not in seen_texts:
                    seen_texts.add(text)
                    all_memories.append(mem)
        except Exception as e:
            logger.warning('ChromaDB query failed for "%s": %s', query, e)

    if not all_memories:
        raise CommandError('No memories found in ChromaDB — nothing to dream about.')
    return all_memories[:15]


def _find_previous_dream(today: datetime) -> str | None:
    """Return first 500 chars of the most recent dream before today, or None."""
    dreams_dir = _get_memory_dir().parent / 'memories' / 'dreams'
    if not dreams_dir.exists():
        return None
    today_prefix = today.strftime('%Y-%m-%d')
    candidates = sorted(
        [p for p in dreams_dir.glob('*_dream.md') if not p.name.startswith(today_prefix)],
        reverse=True,
    )
    if not candidates:
        return None
    try:
        text = candidates[0].read_text(encoding='utf-8')[:500]
        logger.info('Found previous dream for continuity: %s', candidates[0].name)
        return text
    except OSError as e:
        logger.warning('Could not read previous dream %s: %s', candidates[0], e)
        return None


class Command(BaseCommand):
    """Run a dream cycle: NREM consolidation, REM dreaming, wake integration."""

    help = 'Run a dream cycle to consolidate memories and generate dream narratives.'

    def add_arguments(self, parser) -> None:
        parser.add_argument('--phases', type=str, default='all',
                            help='Comma-separated phases: nrem,rem,wake (default: all)')
        parser.add_argument('--dry-run', action='store_true', help='Print output without writing files.')
        parser.add_argument('--deep', action='store_true',
                            help='Deep dream: perturb Mamba brainstem hidden states during REM.')

    def handle(self, *args, **options) -> None:
        phases_raw = options['phases']
        if phases_raw == 'all':
            phases = {'nrem', 'rem', 'wake'}
        else:
            phases = {p.strip().lower() for p in phases_raw.split(',')}
            if invalid := phases - {'nrem', 'rem', 'wake'}:
                raise CommandError(f'Unknown phases: {", ".join(invalid)}')

        self.dry_run = options['dry_run']
        self.deep = options['deep']
        now = datetime.now()

        self.stdout.write(self.style.MIGRATE_HEADING('--- Dream Cycle Starting ---'))
        if self.dry_run:
            self.stdout.write(self.style.WARNING('(dry run — no files will be written)'))

        # Phase 1: NREM
        emotional_state = _load_emotional_state()
        themes = ''
        memories = _query_memories(emotional_state)

        if 'nrem' in phases:
            self.stdout.write(self.style.MIGRATE_HEADING('\n[ Phase 1: NREM Consolidation ]'))
            self.stdout.write(f'  Retrieved {len(memories)} memory fragments')
            memory_text = '\n---\n'.join(m.get('text', '') for m in memories)
            emotional_desc = emotional_state.get('description', 'neutral')
            prompt = f'Memory fragments:\n{memory_text}\n\nCurrent emotional state: {emotional_desc}'
            themes = _ollama_generate(prompt, system=COMPRESSION_SYSTEM_PROMPT)
            self.stdout.write(f'  Themes extracted:\n{self._indent(themes)}')

        # Dream continuity — check for previous dream threads
        self.previous_dream_themes = _find_previous_dream(now)
        if self.previous_dream_themes:
            self.stdout.write(f'  Previous dream echoes loaded ({len(self.previous_dream_themes)} chars)')

        # Phase 2: REM
        dream_sequences: list[str] = []
        if 'rem' in phases:
            self.stdout.write(self.style.MIGRATE_HEADING('\n[ Phase 2: REM Dreaming ]'))
            for i in range(random.randint(2, 3)):
                sample_size = min(random.randint(3, 5), len(memories))
                fragments = random.sample(memories, sample_size)
                texts = [m.get('text', '') for m in fragments]
                sentences: list[str] = []
                for t in texts:
                    sentences.extend(s.strip() for s in t.split('.') if s.strip())
                random.shuffle(sentences)
                for _ in range(random.randint(1, 2)):
                    sentences.insert(random.randint(0, len(sentences)), random.choice(NOISE_PHRASES))
                recombined = '. '.join(sentences[:8]) + '.'
                emotion_desc = emotional_state.get('description', 'a vague unease')
                continuity = (
                    f'Previous dream echoes:\n{self.previous_dream_themes}\n\n'
                    if self.previous_dream_themes else ''
                )
                prompt = (
                    f'{continuity}Memory fragments dissolving into dream:\n{recombined}\n\n'
                    f'Emotional undercurrent: {emotion_desc}\n\nDream sequence {i + 1}. Let it flow.'
                )
                dream = _ollama_generate(prompt, system=DREAM_SYSTEM_PROMPT)
                dream_sequences.append(dream)
                self.stdout.write(f'\n  Dream {i + 1}:\n{self._indent(dream)}')

        if not dream_sequences:
            self.stdout.write(self.style.WARNING('No dream sequences generated — skipping wake phase.'))
            return

        # Phase 3: Wake/Integration
        if 'wake' in phases:
            self.stdout.write(self.style.MIGRATE_HEADING('\n[ Phase 3: Wake Integration ]'))
            source_files = list({m.get('source_file', 'unknown') for m in memories if m.get('source_file')})
            mood = _ollama_generate(
                f'In one or two words, what is the dominant mood of this dream?\n\n{dream_sequences[0][:500]}'
            ).strip().lower().rstrip('.')

            date_str = now.strftime('%Y-%m-%d')
            time_str = now.strftime('~%I:%M %p').lstrip('0')
            frontmatter = (
                f'---\ndate: {date_str}\ntime: {time_str}\ntype: dream\n'
                f'mood: {mood}\nsource_memories: {json.dumps(source_files[:10])}\n---\n'
            )
            body_parts = [frontmatter, '']
            if themes:
                body_parts.extend(['## Themes (NREM)', '', themes, ''])
            for i, dream in enumerate(dream_sequences, 1):
                body_parts.extend([f'## Dream {i}', '', dream, ''])
            journal_content = '\n'.join(body_parts)

            journal_dir = _get_memory_dir().parent / 'memories' / 'dreams'
            journal_path = journal_dir / f'{date_str}_dream.md'
            if self.dry_run:
                self.stdout.write(f'\n  Would write to: {journal_path}')
                self.stdout.write(f'\n{self._indent(journal_content[:500])}...')
            else:
                journal_dir.mkdir(parents=True, exist_ok=True)
                with open(journal_path, 'w', encoding='utf-8') as f:
                    f.write(journal_content)
                self.stdout.write(f'  Journal written: {journal_path}')

            # Cross-domain connections
            if themes and len(source_files) > 2:
                connection = _ollama_generate(
                    f'Given these dream themes:\n{themes}\n\n'
                    f'And these source memories from: {", ".join(source_files[:5])}\n\n'
                    f'Is there a surprising cross-domain connection or insight? '
                    f'If yes, state it in one sentence. If no, say "none".'
                ).strip()
                if connection.lower() not in ('none', 'none.', 'no', 'no.'):
                    learning_dir = _get_memory_dir().parent / 'memories' / 'learning'
                    learning_path = learning_dir / f'{date_str}_dream_insight.md'
                    learning_content = f'---\ndate: {date_str}\ntype: dream-insight\n---\n\n{connection}\n'
                    if self.dry_run:
                        self.stdout.write(f'\n  Cross-domain insight: {connection}')
                    else:
                        learning_dir.mkdir(parents=True, exist_ok=True)
                        with open(learning_path, 'w', encoding='utf-8') as f:
                            f.write(learning_content)
                        self.stdout.write(f'  Insight written: {learning_path}')

        # Deep dream: perturb Mamba brainstem hidden states
        if self.deep and not self.dry_run:
            self._perturb_brainstem()

        # Post-dream: Emotional depotentiation (Walker's "overnight therapy")
        if not self.dry_run:
            self._depotentiate_emotions()

        # Post-dream: Dream summary for session injection
        if dream_sequences:
            self._write_dream_summary(dream_sequences)

        self.stdout.write(self.style.SUCCESS('\n--- Dream Cycle Complete ---'))

    def _indent(self, text: str, prefix: str = '    ') -> str:
        """Indent a block of text for display."""
        clean = text.encode('ascii', errors='replace').decode('ascii')
        return '\n'.join(f'{prefix}{line}' for line in clean.strip().splitlines())

    def _depotentiate_emotions(self) -> None:
        """Reduce emotional charge after dreaming — Walker's overnight therapy effect."""
        state_path = _get_brain_state_dir() / 'amygdala_state.json'
        if not state_path.exists():
            logger.info('No amygdala_state.json — skipping depotentiation')
            return
        try:
            with open(state_path, encoding='utf-8') as f:
                state = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning('Could not read amygdala state for depotentiation: %s', e)
            return

        old_arousal, old_valence = state.get('arousal', 0.3), state.get('valence', 0.5)
        state['arousal'] = new_arousal = round(old_arousal * 0.85, 4)
        state['valence'] = new_valence = round(old_valence + (0.5 - old_valence) * 0.10, 4)

        try:
            with open(state_path, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2)
        except OSError as e:
            logger.warning('Could not write depotentiated amygdala state: %s', e)
            return
        logger.info('Emotional depotentiation: arousal %s -> %s, valence %s -> %s',
                     old_arousal, new_arousal, old_valence, new_valence)
        self.stdout.write(
            f'  Depotentiation: arousal {old_arousal} -> {new_arousal}, valence {old_valence} -> {new_valence}'
        )

    def _perturb_brainstem(self) -> None:
        """Perturb Mamba brainstem checkpoint files (deep dream mode).

        Loads each continuous region's checkpoint, adds Gaussian noise to the
        SSM hidden state, and saves it back. On next daemon restart, the
        perturbed state is loaded — the regions wake up genuinely different.

        Safety: backs up each checkpoint before perturbation.
        """
        self.stdout.write(self.style.MIGRATE_HEADING('\n[ Deep Dream: Mamba State Perturbation ]'))

        try:
            from apps.brain.mamba_backend import (
                checkpoint_cache,
                perturb_cache,
                restore_cache,
            )
        except ImportError as e:
            self.stdout.write(self.style.WARNING(f'  Mamba backend not available: {e}'))
            return

        from apps.core.agent_config import get as config_get

        checkpoint_dir = config_get('brain.continuous.checkpoint_dir', '')
        if not checkpoint_dir:
            # Fallback: state_dir / mamba_checkpoints
            state_dir = config_get('paths.state_dir', '')
            if state_dir:
                checkpoint_dir = str(Path(state_dir) / 'mamba_checkpoints')

        if not checkpoint_dir:
            self.stdout.write(self.style.WARNING('  No checkpoint directory configured — skipping perturbation'))
            return

        checkpoint_path = Path(checkpoint_dir)
        if not checkpoint_path.exists():
            self.stdout.write(self.style.WARNING(f'  Checkpoint dir not found: {checkpoint_path}'))
            return

        regions_cfg = config_get('brain.continuous.regions', [])
        # Config may be a list of dicts with 'name' key, or plain strings
        regions = []
        for r in (regions_cfg or []):
            if isinstance(r, dict):
                regions.append(r.get('name', ''))
            else:
                regions.append(str(r))
        regions = [r for r in regions if r]
        if not regions:
            regions = ['amygdala', 'sensory', 'thalamus', 'temporal_cortex']

        perturbed = 0
        for region_name in regions:
            pt_file = checkpoint_path / f'{region_name}.pt'
            if not pt_file.exists():
                self.stdout.write(f'  {region_name}: no checkpoint found, skipping')
                continue

            # Safety backup
            backup_file = pt_file.with_suffix('.pt.pre_dream')
            import shutil
            shutil.copy2(pt_file, backup_file)

            # Load, perturb, save
            cache = restore_cache(pt_file, device='cpu')
            if cache is None:
                self.stdout.write(f'  {region_name}: failed to load checkpoint')
                continue

            result = perturb_cache(cache, intensity=0.01, target='ssm')
            checkpoint_cache(cache, pt_file)
            perturbed += 1

            self.stdout.write(
                f'  {region_name}: perturbed (norm {result["pre_norm"]:.2f} -> {result["post_norm"]:.2f})'
            )

        if perturbed > 0:
            self.stdout.write(
                self.style.SUCCESS(f'  {perturbed} brainstem region(s) perturbed. '
                                   f'Restart daemon to load perturbed state.')
            )
        else:
            self.stdout.write(self.style.WARNING('  No regions were perturbed'))

    def _write_dream_summary(self, dream_sequences: list[str]) -> None:
        """Generate a 2-3 sentence dream summary and write to brain-state for session injection."""
        combined = '\n\n---\n\n'.join(dream_sequences)[:2000]
        try:
            summary = _ollama_generate(combined, system=DREAM_SUMMARY_SYSTEM_PROMPT).strip()
        except CommandError:
            logger.warning('Could not generate dream summary — Ollama unavailable')
            return
        if not summary:
            return

        summary_path = _get_brain_state_dir() / 'last_dream_summary.txt'
        if self.dry_run:
            self.stdout.write(f'\n  Would write dream summary to: {summary_path}')
            self.stdout.write(f'\n{self._indent(summary)}')
            return
        try:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write(summary)
            self.stdout.write(f'  Dream summary written: {summary_path}')
        except OSError as e:
            logger.warning('Could not write dream summary to %s: %s', summary_path, e)
