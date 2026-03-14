"""Claude Code CLI session manager for pyagentcrux pulse.

Manages a single long-lived Claude Code CLI subprocess. The session
is spawned once and used until it dies -- the daemon's defibrillator
pattern handles respawning. Follow-up messages and free-time nudges
are injected via WriteConsoleInputW into the existing session.

Features:
    - Spawn Claude CLI as interactive subprocess with visible console window
    - Adopt existing sessions (find by process tree / window ownership)
    - Long-lived session -- spawned once, used until death
    - Inject messages via WriteConsoleInputW (no focus stealing)
    - SendInput fallback for Windows Terminal / ConPTY sessions
    - Find/reuse existing heartbeat windows via Win32 API
"""

import logging
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from apps.pulse.win32_process import (
    _find_agent_session,
    _is_process_alive,
    find_heartbeat_window,
    find_window_by_pid,
)
from apps.pulse.win32_types import (
    FILE_SHARE_READ,
    FILE_SHARE_WRITE,
    GENERIC_READ,
    GENERIC_WRITE,
    INPUT_KEYBOARD,
    INPUT_RECORD,
    INVALID_HANDLE,
    KEY_EVENT,
    KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE,
    OPEN_EXISTING,
    SENDINPUT,
    VK_RETURN,
)

__all__ = [
    'ClaudeSession',
    'SessionConfig',
    'find_heartbeat_window',
    'find_window_by_pid',
]

logger = logging.getLogger(__name__)

# Mutex for session adoption -- prevents concurrent callers from racing
_adoption_lock = threading.Lock()
_ADOPTION_LOCK_TIMEOUT = 5.0  # seconds

# Windows process creation flag for new console window
_CREATE_NEW_CONSOLE = 0x00000010


if sys.platform == 'win32':
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.windll.kernel32


def _make_key_event(char: str, key_down: bool = True) -> 'INPUT_RECORD':
    """Build a KEY_EVENT input record for a single Unicode character.

    Args:
        char: The character to encode.
        key_down: True for key-down, False for key-up.

    Returns:
        A populated INPUT_RECORD struct.
    """
    rec = INPUT_RECORD()
    rec.EventType = KEY_EVENT
    rec.Event.KeyEvent.bKeyDown = key_down
    rec.Event.KeyEvent.wRepeatCount = 1
    rec.Event.KeyEvent.wVirtualKeyCode = VK_RETURN if char == '\r' else 0
    rec.Event.KeyEvent.wVirtualScanCode = 0
    rec.Event.KeyEvent.UnicodeChar = char
    rec.Event.KeyEvent.dwControlKeyState = 0
    return rec


def _write_console_input(target_pid: int, text: str) -> bool:
    """Inject text + Enter into a process's console input buffer.

    Detaches from our own console, attaches to the target process's console,
    opens CONIN$, writes Unicode key events via WriteConsoleInputW, then
    detaches and reattaches to our own console.

    Args:
        target_pid: PID of the target process.
        text: The message to type.

    Returns:
        True on success, False on any failure.
    """
    if sys.platform != 'win32':
        logger.warning('Console input injection is only supported on Windows')
        return False

    # Free our own console so we can attach to the target's
    _kernel32.FreeConsole()
    try:
        if not _kernel32.AttachConsole(target_pid):
            err = ctypes.get_last_error()
            logger.error('AttachConsole(%d) failed: error %d', target_pid, err)
            return False

        # Open the console input buffer directly
        handle = _kernel32.CreateFileW(
            'CONIN$',
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            None,
            OPEN_EXISTING,
            0,
            None,
        )
        if handle == INVALID_HANDLE or handle == 0:
            err = ctypes.get_last_error()
            logger.error('Failed to open CONIN$: error %d', err)
            _kernel32.FreeConsole()
            return False

        try:
            # Build key-down + key-up events for each character
            records: list[INPUT_RECORD] = []
            for ch in text:
                code = ord(ch)
                if code > 0xFFFF:
                    # Emoji / supplementary plane: encode as UTF-16 surrogate pair
                    code -= 0x10000
                    high = 0xD800 + (code >> 10)
                    low = 0xDC00 + (code & 0x3FF)
                    for surrogate in (chr(high), chr(low)):
                        records.append(_make_key_event(surrogate, True))
                        records.append(_make_key_event(surrogate, False))
                else:
                    records.append(_make_key_event(ch, True))
                    records.append(_make_key_event(ch, False))

            # Write in chunks to avoid console input buffer overflow
            CHUNK_SIZE = 256
            total_written = 0

            for i in range(0, len(records), CHUNK_SIZE):
                chunk = records[i:i + CHUNK_SIZE]
                arr = (INPUT_RECORD * len(chunk))(*chunk)
                written = wintypes.DWORD()
                result = _kernel32.WriteConsoleInputW(
                    handle, arr, len(chunk), ctypes.byref(written),
                )
                if not result:
                    err = ctypes.get_last_error()
                    logger.error('WriteConsoleInputW failed at chunk %d: error %d', i // CHUNK_SIZE, err)
                    return False
                total_written += written.value
                time.sleep(0.01)

            # Send Enter key twice with a delay
            for _attempt in range(2):
                time.sleep(0.5)
                enter_records = [_make_key_event('\r', True), _make_key_event('\r', False)]
                arr = (INPUT_RECORD * 2)(*enter_records)
                written = wintypes.DWORD()
                _kernel32.WriteConsoleInputW(handle, arr, 2, ctypes.byref(written))
                total_written += written.value

            logger.debug(
                'WriteConsoleInputW: %d events written for %d chars',
                total_written, len(text),
            )
            return True

        finally:
            _kernel32.CloseHandle(handle)
    finally:
        # Always detach -- failure to do so blocks future AttachConsole calls
        _kernel32.FreeConsole()


def _send_input_keystrokes(hwnd: int, text: str) -> bool:
    """Inject text into a window via SendInput + KEYEVENTF_UNICODE.

    Works with Windows Terminal / ConPTY where AttachConsole fails.
    Temporarily brings the target window to the foreground, sends Unicode
    key events for each character, then presses Enter.

    Args:
        hwnd: Target window handle.
        text: Text to inject.

    Returns:
        True on success, False on any failure.
    """
    if sys.platform != 'win32':
        logger.warning('SendInput injection is only supported on Windows')
        return False

    user32 = ctypes.windll.user32

    # Bring target window to foreground so SendInput routes there
    prev_hwnd = user32.GetForegroundWindow()
    if not user32.SetForegroundWindow(hwnd):
        logger.warning('SetForegroundWindow(%#x) failed -- SendInput may go to wrong window', hwnd)
    time.sleep(0.15)

    try:
        records: list[SENDINPUT] = []

        def _add_char(scan: int, flags: int) -> None:
            for phase in (flags, flags | KEYEVENTF_KEYUP):
                rec = SENDINPUT()
                rec.type = INPUT_KEYBOARD
                rec._input.ki.wVk = 0
                rec._input.ki.wScan = scan
                rec._input.ki.dwFlags = phase
                rec._input.ki.time = 0
                rec._input.ki.dwExtraInfo = 0
                records.append(rec)

        for ch in text:
            code = ord(ch)
            if code > 0xFFFF:
                # Encode as UTF-16 surrogate pair
                code -= 0x10000
                _add_char(0xD800 + (code >> 10), KEYEVENTF_UNICODE)
                _add_char(0xDC00 + (code & 0x3FF), KEYEVENTF_UNICODE)
            else:
                _add_char(code, KEYEVENTF_UNICODE)

        # Press Enter (VK_RETURN, no UNICODE flag)
        for flag in (0, KEYEVENTF_KEYUP):
            rec = SENDINPUT()
            rec.type = INPUT_KEYBOARD
            rec._input.ki.wVk = VK_RETURN
            rec._input.ki.wScan = 0
            rec._input.ki.dwFlags = flag
            rec._input.ki.time = 0
            rec._input.ki.dwExtraInfo = 0
            records.append(rec)

        # Send in chunks to avoid dropping events
        CHUNK = 32
        cbsize = ctypes.sizeof(SENDINPUT)
        for i in range(0, len(records), CHUNK):
            chunk = records[i:i + CHUNK]
            arr = (SENDINPUT * len(chunk))(*chunk)
            sent = user32.SendInput(len(chunk), arr, cbsize)
            if sent != len(chunk):
                err = ctypes.windll.kernel32.GetLastError()
                logger.error('SendInput sent %d/%d at chunk %d: error %d', sent, len(chunk), i // CHUNK, err)
                return False
            time.sleep(0.01)

        logger.debug('SendInput: %d records for %d chars to hwnd=%#x', len(records), len(text), hwnd)
        return True

    finally:
        # Restore previous foreground window
        if prev_hwnd and prev_hwnd != hwnd:
            time.sleep(0.05)
            user32.SetForegroundWindow(prev_hwnd)


@dataclass
class SessionConfig:
    """Configuration for a Claude Code CLI session."""

    working_dir: Path = field(default_factory=lambda: Path.home() / '.pyagentcrux')
    executable: str = 'claude'
    window_title: str = 'AgentPulse Heartbeat'
    injection_delay_seconds: float = 3.0


class ClaudeSession:
    """Manages a single long-lived Claude Code CLI subprocess.

    Spawns one interactive claude CLI session in a visible console window
    on Windows. The session is spawned once and lives until it dies -- the
    daemon respawns via the defibrillator pattern. Follow-up messages and
    free-time nudges are injected directly into the console input buffer
    using Win32 WriteConsoleInputW, avoiding focus stealing.

    One window, one agent, always.
    """

    def __init__(self, config: SessionConfig | None = None) -> None:
        self._config = config or SessionConfig()
        self._process: subprocess.Popen | None = None
        self._adopted_pid: int | None = None
        self._session_id: str = ''
        self._hwnd: int | None = None

    @property
    def session_id(self) -> str:
        """Current session ID."""
        return self._session_id

    @property
    def pid(self) -> int | None:
        """Process ID -- works for both spawned and adopted sessions."""
        if self._process is not None:
            return self._process.pid
        return self._adopted_pid

    @property
    def process(self) -> subprocess.Popen | None:
        """Underlying subprocess, if any."""
        return self._process

    @property
    def is_adopted(self) -> bool:
        """Whether this session was adopted rather than spawned."""
        return self._adopted_pid is not None and self._process is None

    def start(self, continue_session: bool = False) -> str:
        """Spawn a new interactive Claude Code session in a visible console window.

        Opens a new console window running ``claude --dangerously-skip-permissions``
        interactively WITHOUT an initial prompt. The caller injects the boot
        prompt via ``inject_text()`` after the configured delay.

        Args:
            continue_session: If True, pass ``-c`` to resume the most recent
                conversation.

        Returns:
            The session ID for this session.

        Raises:
            RuntimeError: If a session is already running.
        """
        if self.is_alive():
            raise RuntimeError('Session already running -- kill it first')

        self._session_id = self._generate_session_id()

        cmd = self._build_interactive_command(continue_session=continue_session)

        creationflags = _CREATE_NEW_CONSOLE if sys.platform == 'win32' else 0

        logger.info('Starting interactive session %s', self._session_id)
        logger.debug('Command: %s', ' '.join(cmd))

        self._process = subprocess.Popen(
            cmd,
            cwd=str(self._config.working_dir),
            creationflags=creationflags,
        )

        logger.debug('Process spawned with PID %d', self._process.pid)

        self._hwnd = self._wait_for_window(timeout=10.0, poll_interval=0.25)
        if self._hwnd:
            logger.info('Captured window handle hwnd=%#x for session %s', self._hwnd, self._session_id)
        else:
            logger.warning('Could not capture window handle -- window tracking may be limited')

        return self._session_id

    @classmethod
    def adopt_existing(cls, config: SessionConfig | None = None) -> 'ClaudeSession | None':
        """Try to find and adopt an existing agent Claude Code session.

        Searches for running claude.exe / node.exe processes that own a
        visible console window. If found, creates a ClaudeSession that
        wraps it -- injection and alive checks work identically.

        Thread-safe: uses a module-level lock to prevent concurrent callers
        from racing on adoption. If the lock cannot be acquired within the
        timeout, returns None (caller should fall through to stimulus queue).

        Args:
            config: Session configuration.

        Returns:
            A ClaudeSession wrapping the found process, or None.
        """
        acquired = _adoption_lock.acquire(timeout=_ADOPTION_LOCK_TIMEOUT)
        if not acquired:
            logger.warning(
                'Session adoption lock timed out after %.1fs -- concurrent adoption in progress',
                _ADOPTION_LOCK_TIMEOUT,
            )
            return None

        try:
            return cls._adopt_existing_locked(config)
        finally:
            _adoption_lock.release()

    @classmethod
    def _adopt_existing_locked(cls, config: SessionConfig | None = None) -> 'ClaudeSession | None':
        """Inner adoption logic, called under _adoption_lock.

        Args:
            config: Session configuration.

        Returns:
            A ClaudeSession wrapping the found process, or None.
        """
        config = config or SessionConfig()

        logger.info('Searching for existing agent Claude Code session to adopt...')

        result = _find_agent_session()
        if result is None:
            logger.info('No existing agent session found -- adoption failed')
            return None

        pid = result['pid']
        hwnd = result['hwnd']

        # Verify the process is actually alive
        if not _is_process_alive(pid):
            logger.warning('Found agent session PID %d but process is not alive -- skipping', pid)
            return None

        # Build the adopted session
        session = cls(config)
        session._adopted_pid = pid
        session._hwnd = hwnd
        session._session_id = f'adopted-{uuid.uuid4().hex[:8]}'

        logger.info(
            'Adopted existing agent session: PID=%d, hwnd=%#x, session_id=%s',
            pid, hwnd, session._session_id,
        )
        return session

    def inject_text(self, text: str) -> bool:
        """Inject text into the running session's console input buffer.

        Primary method: writes directly via WriteConsoleInputW.
        Fallback: SendInput via window handle for ConPTY sessions.

        Args:
            text: Message text to inject.

        Returns:
            True if the text was delivered.
        """
        if not self.is_alive():
            logger.error('No live process for text injection')
            return False

        return self._inject_text_to_window(text)

    def _wait_for_window(self, timeout: float = 10.0, poll_interval: float = 0.25) -> int | None:
        """Poll for the heartbeat console window until it appears or timeout.

        Args:
            timeout: Maximum seconds to wait.
            poll_interval: Seconds between search attempts.

        Returns:
            Window handle as int, or None if not found in time.
        """
        deadline = time.monotonic() + timeout
        title = self._config.window_title
        pid = self._process.pid if self._process else None

        while time.monotonic() < deadline:
            # Strategy 1: find by PID (most reliable)
            if pid:
                hwnd = find_window_by_pid(pid)
                if hwnd:
                    logger.debug('Found window by PID %d: hwnd=%#x', pid, hwnd)
                    return hwnd

            # Strategy 2: find by title substring match
            hwnd = find_heartbeat_window(title)
            if hwnd:
                logger.debug('Found window by title %r: hwnd=%#x', title, hwnd)
                return hwnd

            time.sleep(poll_interval)

        logger.warning('Window did not appear within %.1fs (PID=%s, title=%r)', timeout, pid, title)
        return None

    def _inject_text_to_window(self, text: str, delay_before: float = 0.0) -> bool:
        """Inject text into the Claude CLI console input buffer, then press Enter.

        Args:
            text: The text to type into the console.
            delay_before: Seconds to wait before injecting.

        Returns:
            True if the text was written successfully.
        """
        if delay_before > 0:
            logger.debug('Waiting %.1fs before console input injection', delay_before)
            time.sleep(delay_before)
        if not self.is_alive():
            logger.error('No live process for console input injection')
            return False

        pid = self.pid
        logger.debug('Injecting %d chars via WriteConsoleInputW to PID %s', len(text), pid)

        try:
            ok = _write_console_input(pid, text)
            if ok:
                logger.info('Successfully injected %d chars + Enter via console buffer (PID %s)', len(text), pid)
                return True
        except Exception as exc:
            logger.error('Console input injection failed: %s', exc, exc_info=True)

        # Fallback: SendInput via window handle (works for Windows Terminal / ConPTY)
        if self._hwnd:
            logger.info(
                'Console buffer failed for PID %s, falling back to SendInput (hwnd=%#x)',
                pid, self._hwnd,
            )
            try:
                ok = _send_input_keystrokes(self._hwnd, text)
                if ok:
                    logger.info('Injected %d chars via SendInput (hwnd=%#x)', len(text), self._hwnd)
                    return ok
                logger.warning('SendInput injection also failed for hwnd=%#x', self._hwnd)
            except Exception as exc:
                logger.error('SendInput injection failed: %s', exc, exc_info=True)
        else:
            logger.warning('Console buffer failed and no hwnd available for SendInput fallback')

        return False

    def is_alive(self) -> bool:
        """Check if the Claude Code process is still running.

        Returns:
            True if the process exists and hasn't exited.
        """
        if self._process is not None:
            return self._process.poll() is None
        if self._adopted_pid is not None:
            return _is_process_alive(self._adopted_pid)
        return False

    def kill(self, force: bool = False) -> None:
        """Terminate the Claude Code process.

        For spawned sessions: attempts graceful termination first.
        For adopted sessions: normally just releases. Pass ``force=True``
        to actually kill the process.
        """
        if self._process is None and self._adopted_pid is None:
            return

        pid = self.pid
        logger.info('Terminating session %s (PID %s)', self._session_id, pid)

        if self._process is not None:
            try:
                self._process.terminate()
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger.warning('Process %s did not terminate gracefully, killing', pid)
                self._process.kill()
                self._process.wait(timeout=5)
            except OSError as e:
                logger.error('Error terminating process %s: %s', pid, e)
            self._process = None
        elif self._adopted_pid is not None:
            if force:
                logger.info('Force-killing adopted session PID %s', pid)
                try:
                    import subprocess as _sp
                    _sp.run(
                        ['taskkill', '/F', '/T', '/PID', str(pid)],
                        capture_output=True,
                    )
                except OSError as e:
                    logger.warning('taskkill failed for PID %s: %s', pid, e)
            else:
                logger.info('Releasing adopted session PID %s (not terminating)', pid)
            self._adopted_pid = None

        self._hwnd = None

    def _build_interactive_command(self, continue_session: bool = False) -> list[str]:
        """Build the command list for an interactive Claude session.

        Args:
            continue_session: If True, append ``-c`` to resume.

        Returns:
            Command list suitable for subprocess.Popen.
        """
        claude_args = [
            self._config.executable,
            '--dangerously-skip-permissions',
        ]

        if continue_session:
            claude_args.append('-c')

        if sys.platform == 'win32':
            # Sanitize window title to prevent command injection via shell metacharacters
            safe_title = re.sub(r'[^a-zA-Z0-9 _\-]', '', self._config.window_title)
            return ['cmd', '/k', f'title {safe_title} && {" ".join(claude_args)}']

        return claude_args

    @staticmethod
    def _generate_session_id() -> str:
        """Generate a unique session ID.

        Returns:
            Session ID string in format ``heartbeat-<hex8>``.
        """
        return f'heartbeat-{uuid.uuid4().hex[:8]}'
