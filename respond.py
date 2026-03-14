#!/usr/bin/env python
"""CLI for routing outbound messages via the outbox system.

Usage:
    python respond.py web_chat "Hello from the dashboard"
    python respond.py sms "Hey, check this out" --image /path/to/photo.png

Requires DJANGO_SETTINGS_MODULE and AGENT_CONFIG_FILE env vars to be set.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main() -> int:
    """Parse args, bootstrap Django, and route the message."""
    parser = argparse.ArgumentParser(description='Route an outbound message via the outbox.')
    parser.add_argument('type', choices=['web_chat', 'sms'], help='Message channel type.')
    parser.add_argument('text', help='Message body text.')
    parser.add_argument('--image', default=None, help='Path to image file for MMS (sms only).')
    args = parser.parse_args()

    # Bootstrap Django
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings.development')
    if not os.environ.get('AGENT_CONFIG_FILE'):
        sys.stderr.write('Warning: AGENT_CONFIG_FILE not set -- using Django defaults\n')

    import django
    django.setup()

    from apps.dashboard.outbox import route_message

    metadata: dict | None = None
    if args.image:
        metadata = {'image_path': args.image}

    try:
        result = route_message(args.type, args.text, metadata)
        print(json.dumps(result))
        return 0
    except ValueError as exc:
        sys.stderr.write(f'Error: {exc}\n')
        return 1
    except Exception as exc:
        sys.stderr.write(f'Failed to send message: {exc}\n')
        return 1


if __name__ == '__main__':
    sys.exit(main())
