"""IMAP polling watcher for incoming SMS messages."""
from __future__ import annotations

import asyncio
import email
import email.message
import email.utils
import functools
import imaplib
import inspect
import logging
import re
import socket
import sys
import time
from collections import OrderedDict
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from asgiref.sync import sync_to_async
from django.utils import timezone as dj_timezone

from apps.pulse.models import Message

logger = logging.getLogger(__name__)

_MAX_SEEN_IDS = 100
_POLL_FETCH_COUNT = 10


def _clean_text(text: str) -> str:
    return text.strip()


_HTML_ENTITIES = (('&amp;', '&'), ('&lt;', '<'), ('&gt;', '>'),
                  ('&quot;', '"'), ('&#39;', "'"), ('&nbsp;', ' '))

def _strip_html(html: str) -> str:
    text = re.sub(r'<[^>]+>', '', html)
    return functools.reduce(lambda t, ec: t.replace(*ec), _HTML_ENTITIES, text).strip()


def _extract_body(msg: email.message.Message) -> str:
    """Extract text body from an email, preferring text/plain over text/html."""
    if msg.is_multipart():
        parts_by_type = {p.get_content_type(): p for p in reversed(list(msg.walk()))}
        chosen = parts_by_type.get('text/plain') or parts_by_type.get('text/html')
        if chosen is None:
            return ''
        payload = chosen.get_payload(decode=True)
        charset = chosen.get_content_charset() or 'utf-8'
        decoded = payload.decode(charset, errors='replace')
        return _strip_html(decoded) if chosen.get_content_type() == 'text/html' else _clean_text(decoded)

    payload = msg.get_payload(decode=True)
    if payload is None:
        return ''
    charset = msg.get_content_charset() or 'utf-8'
    text = payload.decode(charset, errors='replace')
    return _strip_html(text) if msg.get_content_type() == 'text/html' else _clean_text(text)


def _extract_attachments(msg: email.message.Message, timestamp: datetime, attachment_dir: Path) -> list[str]:
    """Extract image attachments from an MMS email and save to disk."""
    if not msg.is_multipart():
        return []

    saved: list[str] = []
    epoch = int(timestamp.timestamp())
    counter = 0
    ext_map = {
        'image/jpeg': '.jpg', 'image/png': '.png', 'image/gif': '.gif',
        'image/webp': '.webp', 'image/heic': '.heic', 'image/bmp': '.bmp',
    }

    for part in msg.walk():
        ct = part.get_content_type()
        if not ct.startswith('image/'):
            continue
        payload = part.get_payload(decode=True)
        if not payload:
            continue

        raw_filename = part.get_filename()
        if raw_filename:
            safe_filename = re.sub(r'[^\w.\-]', '_', raw_filename)
        else:
            ext = ext_map.get(ct, '.jpg')
            safe_filename = f'attachment_{counter}{ext}'
            counter += 1

        dest_path = attachment_dir / f'{epoch}_{safe_filename}'
        try:
            attachment_dir.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(payload)
            saved.append(str(dest_path))
            logger.info('Saved MMS image attachment: %s (%d bytes)', dest_path, len(payload))
        except OSError as exc:
            logger.error('Failed to save MMS attachment %s: %s', safe_filename, exc)

    return saved


def _parse_date(msg: email.message.Message) -> datetime:
    """Parse the Date header, falling back to now(UTC)."""
    date_str = msg.get('Date', '')
    if date_str:
        try:
            dt = email.utils.parsedate_to_datetime(date_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except (ValueError, TypeError):
            logger.debug('Could not parse email Date header %r, falling back to now(UTC)', date_str)
    return datetime.now(timezone.utc)


class IMAPWatcher:
    """Polls IMAP for incoming SMS messages and creates Django Message records."""

    def __init__(
        self,
        host: str,
        username: str,
        password: str,
        sender_filter: str = '',
        poll_interval: int = 60,
        attachment_dir: Path | None = None,
        on_new_message: Callable[[str, str], None] | None = None,
    ) -> None:
        self._host = host
        self._username = username
        self._password = password
        self._sender_filter = sender_filter
        self._poll_interval = poll_interval
        self._attachment_dir = attachment_dir or (Path.home() / '.pyagentcrux' / 'inbox_attachments')
        self._on_new_message = on_new_message
        self._running = False
        self._mail: imaplib.IMAP4_SSL | None = None
        self._backoff = 1
        self._seen_ids: OrderedDict[str, None] = OrderedDict()

    def _connect(self) -> None:
        logger.debug('Connecting to IMAP %s', self._host)
        self._mail = imaplib.IMAP4_SSL(self._host)

        sock = self._mail.socket()
        sock.settimeout(30.0)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        if sys.platform == 'win32':
            try:
                sock.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 60_000, 10_000))
            except (AttributeError, OSError) as exc:
                logger.debug('Could not set SIO_KEEPALIVE_VALS (non-fatal): %s', exc)

        self._mail.login(self._username, self._password)
        self._mail.select('INBOX')
        logger.info('IMAP connected to %s, INBOX selected', self._host)

    def _disconnect(self) -> None:
        if self._mail is None:
            return
        import contextlib
        with contextlib.suppress(imaplib.IMAP4.error, OSError):
            self._mail.close()
        with contextlib.suppress(imaplib.IMAP4.error, OSError):
            self._mail.logout()
        self._mail = None

    def _fetch_message_id(self, uid: bytes) -> str | None:
        if self._mail is None:
            return None
        status, data = self._mail.fetch(uid, '(BODY.PEEK[HEADER.FIELDS (MESSAGE-ID)])')
        if status != 'OK' or not data or not data[0]:
            return None
        raw_header = data[0][1] if isinstance(data[0], tuple) else data[0]
        if isinstance(raw_header, bytes):
            header_str = raw_header.decode('utf-8', errors='replace')
            msg = email.message_from_string(header_str)
            return msg.get('Message-ID', '').strip() or None
        return None

    def _trim_seen_ids(self) -> None:
        while len(self._seen_ids) > _MAX_SEEN_IDS:
            self._seen_ids.popitem(last=False)

    def _rescue_spam(self) -> None:
        """Move operator messages from [Gmail]/Spam back to INBOX."""
        if self._mail is None:
            return
        try:
            status, _ = self._mail.select('[Gmail]/Spam')
            if status != 'OK':
                self._mail.select('INBOX')
                return

            status, data = self._mail.search(None, f'(FROM "{self._sender_filter}")')
            if status != 'OK' or not data or not data[0]:
                self._mail.select('INBOX')
                return

            spam_ids = data[0].split()
            if not spam_ids:
                self._mail.select('INBOX')
                return

            logger.warning('Found %d message(s) from operator in spam -- rescuing', len(spam_ids))
            for mid in spam_ids:
                self._mail.copy(mid, 'INBOX')
                self._mail.store(mid, '+FLAGS', '\\Deleted')
            self._mail.expunge()
            logger.info('Moved %d message(s) from spam to INBOX', len(spam_ids))
        except Exception as exc:
            logger.warning('Spam rescue failed (non-fatal): %s', exc)
        finally:
            self._mail.select('INBOX')

    def _poll_once(self) -> list[dict]:
        if self._mail is None:
            return []
        new_messages: list[dict] = []

        if self._sender_filter:
            self._rescue_spam()

        # Search UNSEEN only -- messages are marked \Seen after processing,
        # so this naturally handles restarts without any seeding logic.
        if self._sender_filter:
            search_criteria = f'(FROM "{self._sender_filter}" UNSEEN)'
        else:
            search_criteria = 'UNSEEN'

        status, data = self._mail.search(None, search_criteria)

        if status != 'OK' or not data or not data[0]:
            self._mail.noop()
            return new_messages

        all_uids = data[0].split()
        # Process oldest first, cap at _POLL_FETCH_COUNT to avoid bursts
        recent_uids = sorted(all_uids, key=lambda x: int(x))[:_POLL_FETCH_COUNT]

        for uid in recent_uids:
            try:
                message_id = self._fetch_message_id(uid)
                if message_id is not None and message_id in self._seen_ids:
                    # Already processed in this session -- mark seen and skip
                    self._mail.store(uid, '+FLAGS', '\\Seen')
                    continue

                status, msg_data = self._mail.fetch(uid, '(RFC822)')
                if status != 'OK' or not msg_data or not msg_data[0]:
                    continue

                raw_email = msg_data[0][1]
                msg = email.message_from_bytes(raw_email)
                sender = msg.get('From', '')
                body = _extract_body(msg)
                timestamp = _parse_date(msg)
                image_paths = _extract_attachments(msg, timestamp, self._attachment_dir)

                if body or image_paths:
                    new_messages.append({
                        'uid': uid,
                        'message_id': message_id,
                        'text': body,
                        'sender': sender,
                        'image_path': image_paths[0] if image_paths else '',
                        'timestamp': timestamp,
                    })
                    logger.info('Incoming message from %s: %s', sender, body[:80])
                else:
                    # No content -- mark seen so we don't revisit
                    self._mail.store(uid, '+FLAGS', '\\Seen')
                    if message_id:
                        self._seen_ids[message_id] = None
                        self._trim_seen_ids()
            except Exception as exc:
                logger.error('Error processing message UID %s: %s', uid, exc)

        self._mail.noop()
        return new_messages

    async def poll(self) -> list[Message]:
        """Check for new messages and create Django Message records.

        Marks IMAP messages as \\Seen only after the Django record is
        successfully created, so a crash between IMAP fetch and DB write
        doesn't silently lose messages.

        Content-dedup: Google Fi (and some carriers) occasionally deliver
        the same SMS as 2-3 identical emails. We skip any message whose
        exact text already exists in the DB within the last 5 minutes.
        """
        raw_messages = await sync_to_async(self._poll_once)()
        created: list[Message] = []

        for msg_data in raw_messages:
            try:
                text = msg_data['text']
                recent_cutoff = datetime.now(timezone.utc) - timedelta(minutes=5)
                is_dup = await sync_to_async(
                    Message.objects.filter(
                        direction='inbound',
                        text=text,
                        created_at__gte=recent_cutoff,
                    ).exists
                )()
                if is_dup:
                    uid = msg_data.get('uid')
                    message_id = msg_data.get('message_id')
                    logger.info('Skipping duplicate inbound SMS (carrier re-delivery): %r', text[:60])
                    if uid is not None:
                        await sync_to_async(self._mark_seen)(uid, message_id)
                    continue

                msg = await sync_to_async(Message.objects.create)(
                    direction='inbound',
                    text=text,
                    sender=msg_data['sender'],
                    image_path=msg_data.get('image_path', ''),
                )
                # DB write succeeded -- now safe to mark Seen on IMAP
                uid = msg_data.get('uid')
                message_id = msg_data.get('message_id')
                if uid is not None:
                    await sync_to_async(self._mark_seen)(uid, message_id)
                created.append(msg)
            except Exception as exc:
                logger.error('Failed to create Message record: %s', exc)

        return created

    def _mark_seen(self, uid: bytes, message_id: str | None) -> None:
        """Mark a single IMAP message as \\Seen and update in-memory dedup set."""
        if self._mail is None:
            return
        try:
            self._mail.store(uid, '+FLAGS', '\\Seen')
        except Exception as exc:
            logger.warning('Could not mark UID %s as seen: %s', uid, exc)
        if message_id:
            self._seen_ids[message_id] = None
            self._trim_seen_ids()

    async def start(self) -> None:
        """Start the IMAP polling loop with exponential backoff on failure."""
        self._running = True
        logger.info('IMAP watcher starting (host=%s, sender=%s)', self._host, self._sender_filter)

        while self._running:
            try:
                await sync_to_async(self._connect)()
                self._backoff = 1

                while self._running:
                    new_messages = await self.poll()
                    if new_messages:
                        logger.info('IMAP poll: %d new message(s)', len(new_messages))
                        if self._on_new_message is not None:
                            for msg in new_messages:
                                try:
                                    text = msg.text
                                    if msg.image_path:
                                        text = f'{text}\n[attachment: {msg.image_path}]'
                                    result = self._on_new_message(text, msg.sender)
                                    if inspect.isawaitable(result):
                                        await result
                                except Exception as exc:
                                    logger.error('on_new_message callback failed: %s', exc)
                    await asyncio.sleep(self._poll_interval)

            except Exception as exc:
                logger.warning('IMAP error: %s, reconnecting in %ds', exc, self._backoff)
                await asyncio.sleep(self._backoff)
                self._backoff = min(self._backoff * 2, 300)
            finally:
                await sync_to_async(self._disconnect)()

        logger.info('IMAP watcher stopped')

    async def stop(self) -> None:
        self._running = False
