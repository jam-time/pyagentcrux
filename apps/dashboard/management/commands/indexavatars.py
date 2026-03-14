"""Management command to index avatar images into ChromaDB for semantic search.

Usage:
    manage.py indexavatars
    manage.py indexavatars --force
"""

from django.conf import settings
from django.core.management.base import BaseCommand

from apps.dashboard.avatars import index_avatars


class Command(BaseCommand):
    """Index avatar metadata into ChromaDB for emotion-based semantic search."""

    help = 'Index avatar images and metadata into ChromaDB for semantic search'

    def add_arguments(self, parser) -> None:  # noqa: ANN001
        """Add command arguments."""
        parser.add_argument(
            '--force', '-f',
            action='store_true',
            default=False,
            help='Force re-index even if files are unchanged',
        )

    def handle(self, *args: object, **options: object) -> None:
        """Execute the avatar indexing pipeline."""
        avatar_dir = settings.PYAGENTCRUX_AVATAR_DIR
        force = options['force']

        self.stdout.write(f'Indexing avatars...')
        self.stdout.write(f'  Directory: {avatar_dir}')
        if force:
            self.stdout.write('  (force mode: re-indexing all files)')

        stats = index_avatars(force=force)

        self.stdout.write(self.style.SUCCESS(
            f'Done: {stats["indexed"]} indexed, {stats["skipped"]} skipped'
        ))
