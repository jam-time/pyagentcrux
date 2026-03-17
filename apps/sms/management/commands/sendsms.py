"""Management command to send SMS/MMS via the pyagentcrux SMS app.

Sends an SMS or MMS to the configured operator phone via the carrier
email gateway.

Usage::

    python manage.py sendsms "Hey, the build finished!"
    python manage.py sendsms "Check this out!" --image path/to/image.png
    python manage.py sendsms --call
    python manage.py sendsms --call --message "I miss you"
"""
from django.core.management.base import BaseCommand

from apps.sms.service import send_call_link, send_sms


class Command(BaseCommand):
    help = 'Send an SMS or MMS message via the carrier email gateway.'

    def add_arguments(self, parser):
        parser.add_argument(
            'message', nargs='?', default='',
            help='Text message to send.',
        )
        parser.add_argument(
            '--image', dest='image_path', default=None,
            help='Path to an image file to attach as MMS.',
        )
        parser.add_argument(
            '--call', action='store_true', default=False,
            help='Send a call link instead of a regular message.',
        )

    def handle(self, *args, **options):
        message = options['message'].strip()
        image_path = options['image_path']
        is_call = options['call']

        if is_call:
            record = send_call_link(message or None)
            self.stdout.write(self.style.SUCCESS(f'Call link sent (id={record.pk})'))
        elif message:
            record = send_sms(message, image_path=image_path)
            self.stdout.write(self.style.SUCCESS(f'SMS sent (id={record.pk})'))
        else:
            self.stderr.write(self.style.ERROR('Provide a message or use --call'))
