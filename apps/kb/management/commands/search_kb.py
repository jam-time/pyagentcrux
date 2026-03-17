"""Management command to search the KB via ChromaDB — used by hooks and CLI."""
from __future__ import annotations

import json
import sys

from django.core.management.base import BaseCommand

from apps.kb.constants import MEMORIES_COLLECTION
from apps.kb.indexer import search_collection


class Command(BaseCommand):
    """Search the knowledge base and output JSON results."""

    help = 'Search the KB and output JSON results'

    def add_arguments(self, parser) -> None:  # type: ignore[override]
        parser.add_argument('query', help='Search query text')
        parser.add_argument('--n', type=int, default=3, help='Number of results')
        parser.add_argument(
            '--collection',
            default=MEMORIES_COLLECTION,
            help=f'ChromaDB collection name (default: {MEMORIES_COLLECTION})',
        )

    def handle(self, *args: object, **options: object) -> None:
        query = str(options['query'])
        n = int(options['n'])
        collection = str(options['collection'])

        results = search_collection(collection, query, n_results=n)

        output = [
            {'text': r['text'][:400], 'source': r['source_file'], 'section': r['section_title']}
            for r in results
        ]
        json.dump(output, sys.stdout)
