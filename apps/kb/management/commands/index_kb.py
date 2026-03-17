"""Management command to index memories or project files into ChromaDB."""
from __future__ import annotations

from django.core.management.base import BaseCommand

from apps.kb.indexer import index_memories, index_project_files, list_indexed_projects


class Command(BaseCommand):
    """Index memories or project files into the knowledge base."""

    help = 'Index memories or project files into ChromaDB'

    def add_arguments(self, parser) -> None:  # type: ignore[override]
        parser.add_argument(
            '--memories',
            action='store_true',
            help='Re-index all memory directories',
        )
        parser.add_argument(
            '--project',
            type=str,
            help='Path to a project directory to index',
        )
        parser.add_argument(
            '--list',
            action='store_true',
            help='List all indexed projects',
        )

    def handle(self, *args: object, **options: object) -> None:
        if options['list']:
            projects = list_indexed_projects()
            if not projects:
                self.stdout.write('No indexed projects.')
                return
            for p in projects:
                self.stdout.write(f'  {p["name"]} ({p["chunk_count"]} chunks)')
            return

        if options['project']:
            path = str(options['project'])
            self.stdout.write(f'Indexing project: {path}')
            stats = index_project_files(path)
            self.stdout.write(self.style.SUCCESS(
                f'Done: {stats["files_found"]} files, {stats["chunks_indexed"]} chunks'
            ))
            return

        if options['memories']:
            self.stdout.write('Indexing memories...')
            stats = index_memories()
            total = sum(stats.values())
            self.stdout.write(self.style.SUCCESS(f'Done: {total} chunks indexed'))
            for dir_name, count in stats.items():
                self.stdout.write(f'  {dir_name}: {count}')
            return

        self.stdout.write('Specify --memories, --project <path>, or --list')
