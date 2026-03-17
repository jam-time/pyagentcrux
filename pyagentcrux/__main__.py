"""Allow running pyagentcrux as a module: python -m pyagentcrux [command] [args].

Usage:
    python -m pyagentcrux runagent --mode full
    python -m pyagentcrux migrate
    python -m pyagentcrux shell
    python -m pyagentcrux dream --deep
"""
import os
import sys


def main() -> None:
    """Entry point for python -m pyagentcrux."""
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings.development')
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Couldn't import Django. Install pyagentcrux with: pip install pyagentcrux"
        ) from exc
    execute_from_command_line(sys.argv)


if __name__ == '__main__':
    main()
