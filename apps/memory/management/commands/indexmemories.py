"""Management command to index memory files into ChromaDB + Django ORM.

Usage:
    manage.py indexmemories
    manage.py indexmemories --directory /path/to/memories
    manage.py indexmemories --collection my_collection
    manage.py indexmemories --force
"""

from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

from apps.memory.indexer import index_directory


class Command(BaseCommand):
    """Index a directory of memory files into ChromaDB and Django ORM."""

    help = 'Index memory files into ChromaDB for semantic search'

    def add_arguments(self, parser) -> None:  # noqa: ANN001
        """Add command arguments."""
        parser.add_argument(
            '--directory', '-d',
            type=str,
            default=None,
            help='Directory to index (default: PYAGENTCRUX_MEMORY_DIR from settings)',
        )
        parser.add_argument(
            '--collection', '-c',
            type=str,
            default='agent_memories',
            help='Collection name (default: agent_memories)',
        )
        parser.add_argument(
            '--force', '-f',
            action='store_true',
            default=False,
            help='Force re-index even if files are unchanged',
        )
        parser.add_argument(
            '--patterns',
            nargs='+',
            type=str,
            default=None,
            help='File glob patterns to match (default: *.md *.py *.ts etc.)',
        )

    def handle(self, *args: object, **options: object) -> None:
        """Execute the indexing pipeline."""
        directory = options['directory']
        if directory is None:
            directory = getattr(settings, 'PYAGENTCRUX_MEMORY_DIR', None)
            if directory is None:
                self.stderr.write(self.style.ERROR(
                    'No directory specified. Use --directory or set PYAGENTCRUX_MEMORY_DIR in settings.'
                ))
                return

        directory = Path(directory).expanduser().resolve()

        if not directory.is_dir():
            self.stderr.write(self.style.ERROR(f'Directory not found: {directory}'))
            return

        collection_name = options['collection']
        force = options['force']
        patterns = options['patterns']

        self.stdout.write(f'Indexing {directory} into collection {collection_name!r}...')
        if force:
            self.stdout.write('  (force mode: re-indexing all files)')

        stats = index_directory(
            directory=directory,
            collection_name=collection_name,
            file_patterns=patterns,
            force=force,
        )

        self.stdout.write(self.style.SUCCESS(
            f'Done: {stats["indexed"]} files indexed, '
            f'{stats["skipped"]} skipped, '
            f'{stats["chunks"]} chunks created'
        ))
