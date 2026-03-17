"""Management command to retroactively annotate memory chunks with emotional dimensions.

Reads all existing memory chunks from ChromaDB and uses Ollama to estimate
emotional dimensions (valence, arousal, desire, warmth, curiosity, creativity),
then writes those values back as metadata.
"""
from __future__ import annotations

import json
import logging

import requests
from django.conf import settings
from django.core.management.base import BaseCommand

from apps.kb.constants import MEMORIES_COLLECTION
from apps.kb.indexer import get_chroma_client, get_embedding_function

__all__: list[str] = []

logger = logging.getLogger(__name__)

EMOTION_KEYS = ('valence', 'arousal', 'desire', 'warmth', 'curiosity', 'creativity')

SYSTEM_PROMPT = (
    'Estimate the emotional dimensions of this text on a 0.0 to 1.0 scale. '
    'Return JSON only: {"valence": float, "arousal": float, "desire": float, '
    '"warmth": float, "curiosity": float, "creativity": float}. '
    'Valence: negative (0) to positive (1). Arousal: calm (0) to intense (1). '
    'Desire: none (0) to strong (1). Warmth: cold (0) to tender (1). '
    'Curiosity: none (0) to fascinated (1). Creativity: routine (0) to inventive (1).'
)

OLLAMA_MODEL = 'qwen2.5:3b'
BATCH_SIZE = 20
TEXT_TRUNCATE = 1000


def _estimate_emotions(text: str, ollama_url: str) -> dict[str, float] | None:
    """Call Ollama to estimate emotional dimensions from text.

    Args:
        text: The chunk text (will be truncated to TEXT_TRUNCATE chars).
        ollama_url: Base URL for the Ollama API.

    Returns:
        Dict of emotional dimension floats, or None on failure.
    """
    truncated = text[:TEXT_TRUNCATE]
    payload = {
        'model': OLLAMA_MODEL,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': truncated},
        ],
        'format': 'json',
        'stream': False,
    }
    try:
        resp = requests.post(f'{ollama_url}/api/chat', json=payload, timeout=30)
        resp.raise_for_status()
        content = resp.json()['message']['content']
        parsed = json.loads(content)
        return {
            k: round(float(parsed.get(k, 0.0)), 4)
            for k in EMOTION_KEYS
        }
    except (requests.RequestException, json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
        logger.warning('Ollama emotion estimation failed: %s', e)
        return None


class Command(BaseCommand):
    """Annotate existing memory chunks with estimated emotional dimensions."""

    help = 'Retroactively annotate memory chunks in ChromaDB with emotional dimensions via Ollama'

    def add_arguments(self, parser) -> None:  # type: ignore[override]
        parser.add_argument(
            '--dry-run',
            action='store_true',
            help='Estimate emotions but do not write to ChromaDB',
        )
        parser.add_argument(
            '--limit',
            type=int,
            default=0,
            help='Process only N chunks (0 = all)',
        )

    def handle(self, *args: object, **options: object) -> None:
        dry_run = bool(options['dry_run'])
        limit = int(options['limit'] or 0)
        ollama_url = getattr(settings, 'PYAGENTCRUX_OLLAMA_URL', 'http://localhost:11434')

        client = get_chroma_client()
        ef = get_embedding_function()

        try:
            collection = client.get_collection(name=MEMORIES_COLLECTION, embedding_function=ef)
        except (ValueError, Exception) as e:
            self.stderr.write(self.style.ERROR(f'Collection {MEMORIES_COLLECTION!r} not found: {e}'))
            return

        total_count = collection.count()
        if total_count == 0:
            self.stdout.write('No chunks in collection.')
            return

        # Fetch all documents with metadata
        result = collection.get(include=['documents', 'metadatas'])
        all_ids = result['ids']
        all_docs = result['documents'] or []
        all_metas = result['metadatas'] or []

        if limit > 0:
            all_ids = all_ids[:limit]
            all_docs = all_docs[:limit]
            all_metas = all_metas[:limit]

        process_count = len(all_ids)
        self.stdout.write(f'Processing {process_count}/{total_count} chunks (dry_run={dry_run})')

        annotated = 0
        skipped = 0

        for batch_start in range(0, process_count, BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, process_count)
            batch_ids: list[str] = []
            batch_metas: list[dict] = []

            for i in range(batch_start, batch_end):
                doc = all_docs[i]
                meta = dict(all_metas[i])  # copy to avoid mutating original

                emotions = _estimate_emotions(doc, ollama_url)
                if emotions is None:
                    skipped += 1
                    continue

                meta.update(emotions)
                batch_ids.append(all_ids[i])
                batch_metas.append(meta)
                annotated += 1

            if batch_ids and not dry_run:
                collection.update(ids=batch_ids, metadatas=batch_metas)

            self.stdout.write(f'Annotated {min(batch_end, process_count)}/{process_count} chunks...')

        status = 'DRY RUN complete' if dry_run else 'Done'
        self.stdout.write(self.style.SUCCESS(
            f'{status}: {annotated} annotated, {skipped} skipped'
        ))
