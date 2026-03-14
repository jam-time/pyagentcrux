"""Management command to run the full pyagentcrux application."""
from __future__ import annotations

import asyncio
import logging
import signal
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from django.core.management.base import BaseCommand

from apps.brain.engine import BrainEngine
from apps.pulse.engine import PulseEngine

__all__ = ['Command']

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent


class Command(BaseCommand):
    """Start pyagentcrux: brain + pulse + KB + web server as one application."""

    help = 'Run the full pyagentcrux application (brain, pulse, KB, web server)'

    def add_arguments(self, parser) -> None:  # type: ignore[override]
        parser.add_argument(
            '--mode',
            choices=['low_op', 'full'],
            default='full',
            help='Operating mode (default: full)',
        )
        parser.add_argument(
            '--no-web',
            action='store_true',
            help='Skip web/dashboard server',
        )

    def handle(self, *args: object, **options: object) -> None:
        mode = str(options['mode'])
        no_web = bool(options['no_web'])

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        shutdown_event = asyncio.Event()

        def _shutdown(signum: int, frame: object) -> None:
            self.stdout.write(self.style.WARNING(f'Received signal {signum}, shutting down...'))
            loop.call_soon_threadsafe(shutdown_event.set)

        signal.signal(signal.SIGINT, _shutdown)
        if sys.platform != 'win32':
            signal.signal(signal.SIGTERM, _shutdown)

        self.stdout.write(self.style.SUCCESS(
            f'Starting pyagentcrux (mode={mode}, web={not no_web})...'
        ))

        web_proc: subprocess.Popen[bytes] | None = None

        # SSL context that accepts self-signed certs (for local health checks only)
        _insecure_ssl_ctx = ssl.create_default_context()
        _insecure_ssl_ctx.check_hostname = False
        _insecure_ssl_ctx.verify_mode = ssl.CERT_NONE

        def _http_ok(url: str, timeout: int = 3) -> bool:
            try:
                ctx = _insecure_ssl_ctx if url.startswith('https') else None
                with urllib.request.urlopen(url, timeout=timeout, context=ctx) as resp:  # noqa: S310
                    return resp.status < 500
            except (OSError, urllib.error.URLError):
                return False
            except Exception:
                logger.debug('Unexpected error in health check for %s', url, exc_info=True)
                return False

        async def _web_supervisor() -> None:
            """Supervise Daphne web server via HTTP/HTTPS health — retries indefinitely with backoff."""
            nonlocal web_proc
            attempt = 0
            backoff = 5

            # Check for SSL certs — if present, also serve HTTPS on 8443
            cert_dir = BASE_DIR / 'certs'
            cert_file = cert_dir / 'cert.pem'
            key_file = cert_dir / 'key.pem'
            has_ssl = cert_file.is_file() and key_file.is_file()

            while not shutdown_event.is_set():
                attempt += 1
                cmd = [sys.executable, '-m', 'daphne', '-b', '0.0.0.0', '-p', '8088']
                if has_ssl:
                    # Add HTTPS endpoint via Twisted endpoint string
                    # Use relative paths with forward slashes — Windows absolute paths
                    # contain colons which break Twisted's endpoint syntax
                    ssl_endpoint = (
                        'ssl:8443:privateKey=certs/key.pem:certKey=certs/cert.pem:interface=0.0.0.0'
                    )
                    cmd.extend(['-e', ssl_endpoint])
                    logger.info('HTTPS enabled on port 8443 (certs: %s)', cert_dir)
                cmd.append('config.asgi:application')
                flags = subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
                web_proc = await asyncio.to_thread(
                    lambda: subprocess.Popen(cmd, cwd=str(BASE_DIR), creationflags=flags)  # noqa: S603
                )

                started = False
                for _ in range(20):
                    if shutdown_event.is_set():
                        break
                    await asyncio.sleep(1)
                    http_up = await asyncio.to_thread(_http_ok, 'http://127.0.0.1:8088/')
                    if http_up:
                        ports_msg = 'HTTP:8088'
                        if has_ssl:
                            https_up = await asyncio.to_thread(_http_ok, 'https://127.0.0.1:8443/')
                            if https_up:
                                ports_msg += ' + HTTPS:8443'
                            else:
                                ports_msg += ' (HTTPS:8443 not yet ready)'
                        logger.info('Web server is up: %s (attempt %d)', ports_msg, attempt)
                        started = True
                        backoff = 5
                        break

                if not started:
                    logger.error('Web server did not come up within 20s (attempt %d), retrying in %ds',
                                 attempt, backoff)
                    if web_proc.poll() is None:
                        web_proc.terminate()
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, 300)
                    continue

                while not shutdown_event.is_set():
                    await asyncio.sleep(15)
                    if not await asyncio.to_thread(_http_ok, 'http://127.0.0.1:8088/'):
                        logger.error('Web server went dark (attempt %d), restarting in %ds', attempt, backoff)
                        if web_proc.poll() is None:
                            web_proc.terminate()
                        await asyncio.sleep(backoff)
                        backoff = min(backoff * 2, 300)
                        break

            if web_proc and web_proc.poll() is None:
                web_proc.terminate()
                logger.info('Web server terminated')

        async def _run() -> None:
            tasks: list[asyncio.Task[None]] = []

            if not no_web:
                tasks.append(asyncio.create_task(_web_supervisor(), name='web_supervisor'))

            brain = BrainEngine(mode=mode)
            await brain.start()
            tasks.append(asyncio.create_task(brain.run_forever(), name='brain'))

            pulse = PulseEngine()
            tasks.append(asyncio.create_task(pulse.start(), name='pulse'))

            await shutdown_event.wait()

            await brain.stop()
            await pulse.stop()

            for task in tasks:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        try:
            loop.run_until_complete(_run())
        except KeyboardInterrupt:
            pass
        finally:
            if web_proc and web_proc.poll() is None:
                web_proc.terminate()
            loop.close()
            self.stdout.write(self.style.SUCCESS('Agent stopped.'))
