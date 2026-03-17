"""Win32 process enumeration and window discovery for Claude Code sessions.

Provides helpers to find running Claude Code processes by scanning the
process tree and matching visible console windows via Win32 APIs.
"""
import ctypes
import logging
import sys

from apps.pulse.win32_types import (
    INVALID_HANDLE,
    PROCESSENTRY32W,
    TH32CS_SNAPPROCESS,
)

__all__ = [
    'find_heartbeat_window',
    'find_window_by_pid',
]

logger = logging.getLogger(__name__)

if sys.platform == 'win32':
    from ctypes import wintypes

    _kernel32 = ctypes.windll.kernel32


def _is_process_alive(pid: int) -> bool:
    """Check if a process is still running by PID using Win32 OpenProcess.

    Args:
        pid: Process ID to check.

    Returns:
        True if the process exists and is running.
    """
    if sys.platform != 'win32':
        return False

    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _STILL_ACTIVE = 259

    handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False

    try:
        exit_code = wintypes.DWORD()
        if _kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return exit_code.value == _STILL_ACTIVE
        return False
    finally:
        _kernel32.CloseHandle(handle)


def _enumerate_claude_processes() -> list[dict]:
    """Enumerate running processes and find Claude Code candidates.

    Uses Win32 CreateToolhelp32Snapshot to find processes named
    'claude.exe' or 'node.exe'.

    Returns:
        List of dicts with keys: pid, name, parent_pid.
    """
    if sys.platform != 'win32':
        return []

    candidates: list[dict] = []
    target_names = {'claude.exe', 'node.exe'}

    snapshot = _kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snapshot == INVALID_HANDLE or snapshot == 0:
        logger.warning('CreateToolhelp32Snapshot failed')
        return candidates

    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)

        if not _kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
            return candidates

        while True:
            exe_name = entry.szExeFile.lower()
            if exe_name in target_names:
                candidates.append({
                    'pid': entry.th32ProcessID,
                    'name': entry.szExeFile,
                    'parent_pid': entry.th32ParentProcessID,
                })

            if not _kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                break

    finally:
        _kernel32.CloseHandle(snapshot)

    return candidates


def _get_window_title(hwnd: int) -> str:
    """Get the title text of a window handle.

    Args:
        hwnd: Window handle.

    Returns:
        Window title string, or empty string on failure.
    """
    if sys.platform != 'win32':
        return ''

    user32 = ctypes.windll.user32
    buf = ctypes.create_unicode_buffer(512)
    length = user32.GetWindowTextW(hwnd, buf, 512)
    return buf.value if length > 0 else ''


def _enumerate_all_pids() -> dict[int, int]:
    """Enumerate all processes and return a PID -> parent PID map.

    Returns:
        Dict mapping each PID to its parent PID.
    """
    if sys.platform != 'win32':
        return {}

    pid_map: dict[int, int] = {}

    snapshot = _kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snapshot == INVALID_HANDLE or snapshot == 0:
        return pid_map

    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)

        if not _kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
            return pid_map

        while True:
            pid_map[entry.th32ProcessID] = entry.th32ParentProcessID
            if not _kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                break

    finally:
        _kernel32.CloseHandle(snapshot)

    return pid_map


def find_heartbeat_window(title: str = 'AgentPulse Heartbeat') -> int | None:
    """Find an existing heartbeat console window by title (substring match).

    Args:
        title: Window title substring to search for.

    Returns:
        Window handle as int, or None if not found.
    """
    if sys.platform != 'win32':
        return None

    try:
        import ctypes
        import ctypes.wintypes

        user32 = ctypes.windll.user32

        # Try exact match first (fast path)
        hwnd = user32.FindWindowW(None, title)
        if hwnd:
            return hwnd

        # Fallback: enumerate all windows and do substring match
        result_hwnd = None
        buf = ctypes.create_unicode_buffer(512)

        @ctypes.WINFUNCTYPE(ctypes.wintypes.BOOL, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)
        def _enum_callback(hwnd_candidate, _lparam):
            nonlocal result_hwnd
            if user32.IsWindowVisible(hwnd_candidate):
                length = user32.GetWindowTextW(hwnd_candidate, buf, 512)
                if length > 0 and title in buf.value:
                    result_hwnd = hwnd_candidate
                    return False  # stop enumeration
            return True  # continue

        user32.EnumWindows(_enum_callback, 0)
        return result_hwnd

    except (AttributeError, OSError) as exc:
        logger.debug('find_heartbeat_window failed (Win32 API unavailable): %s', exc)
        return None


def find_window_by_pid(pid: int) -> int | None:
    """Find a visible console window owned by a specific process ID.

    Args:
        pid: Process ID to search for.

    Returns:
        Window handle as int, or None if not found.
    """
    if sys.platform != 'win32':
        return None

    try:
        import ctypes
        import ctypes.wintypes

        user32 = ctypes.windll.user32
        result_hwnd = None

        @ctypes.WINFUNCTYPE(ctypes.wintypes.BOOL, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)
        def _enum_callback(hwnd_candidate, _lparam):
            nonlocal result_hwnd
            if user32.IsWindowVisible(hwnd_candidate):
                found_pid = ctypes.wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd_candidate, ctypes.byref(found_pid))
                if found_pid.value == pid:
                    result_hwnd = hwnd_candidate
                    return False  # stop enumeration
            return True  # continue

        user32.EnumWindows(_enum_callback, 0)
        return result_hwnd

    except (AttributeError, OSError) as exc:
        logger.debug('find_window_by_pid(%d) failed (Win32 API unavailable): %s', pid, exc)
        return None


def _find_agent_session() -> dict | None:
    """Find an existing agent Claude Code session by process tree and window ownership.

    Returns:
        Dict with 'pid' and 'hwnd' keys, or None if no session found.
    """
    if sys.platform != 'win32':
        return None

    candidates = _enumerate_claude_processes()

    if not candidates:
        logger.debug('No claude.exe / node.exe processes found')
        return None

    logger.debug('Found %d claude/node process candidate(s)', len(candidates))

    # Build a PID -> parent_pid map for tree walking
    all_procs = _enumerate_all_pids()

    for proc in candidates:
        pid = proc['pid']

        # Strategy 1: Check window directly owned by this PID
        hwnd = find_window_by_pid(pid)
        if hwnd:
            logger.debug('Found session by direct PID window: PID=%d, hwnd=%#x', pid, hwnd)
            return {'pid': pid, 'hwnd': hwnd}

        # Strategy 2: Walk up the process tree and check ancestor windows
        visited: set[int] = {pid}
        current_pid = proc['parent_pid']

        for _ in range(5):  # max 5 levels up
            if current_pid in visited or current_pid == 0:
                break
            visited.add(current_pid)

            hwnd = find_window_by_pid(current_pid)
            if hwnd:
                logger.debug(
                    'Found session via parent tree: claude PID=%d, '
                    'ancestor PID=%d, hwnd=%#x',
                    pid, current_pid, hwnd,
                )
                return {'pid': pid, 'hwnd': hwnd}

            # Move up
            current_pid = all_procs.get(current_pid, 0)

    logger.debug('No session found among candidates')
    return None
