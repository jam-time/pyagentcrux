"""Win32 ctypes structure definitions for console input injection.

Pure data definitions for Windows kernel32/user32 interop. These structs
are used by the session manager and process enumeration modules.
"""
import sys

__all__ = [
    'KEY_EVENT',
    'GENERIC_READ',
    'GENERIC_WRITE',
    'FILE_SHARE_READ',
    'FILE_SHARE_WRITE',
    'OPEN_EXISTING',
    'INVALID_HANDLE',
    'VK_RETURN',
    'INPUT_KEYBOARD',
    'KEYEVENTF_UNICODE',
    'KEYEVENTF_KEYUP',
    'TH32CS_SNAPPROCESS',
    'MAX_PATH',
]

# Windows constants
KEY_EVENT = 0x0001
GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
FILE_SHARE_READ = 1
FILE_SHARE_WRITE = 2
OPEN_EXISTING = 3
VK_RETURN = 0x0D
INPUT_KEYBOARD = 1
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_KEYUP = 0x0002
TH32CS_SNAPPROCESS = 0x00000002
MAX_PATH = 260

if sys.platform == 'win32':
    import ctypes
    from ctypes import wintypes

    INVALID_HANDLE = ctypes.c_void_p(-1).value
    ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

    class KEY_EVENT_RECORD(ctypes.Structure):
        """Win32 KEY_EVENT_RECORD structure."""

        _fields_ = [
            ('bKeyDown', wintypes.BOOL),
            ('wRepeatCount', wintypes.WORD),
            ('wVirtualKeyCode', wintypes.WORD),
            ('wVirtualScanCode', wintypes.WORD),
            ('UnicodeChar', wintypes.WCHAR),
            ('dwControlKeyState', wintypes.DWORD),
        ]

    class INPUT_RECORD_UNION(ctypes.Union):
        """Union for INPUT_RECORD event data."""

        _fields_ = [('KeyEvent', KEY_EVENT_RECORD)]

    class INPUT_RECORD(ctypes.Structure):
        """Win32 INPUT_RECORD structure for console input."""

        _fields_ = [
            ('EventType', wintypes.WORD),
            ('Event', INPUT_RECORD_UNION),
        ]

    class MOUSEINPUT(ctypes.Structure):
        """Win32 MOUSEINPUT structure for SendInput."""

        _fields_ = [
            ('dx', ctypes.c_long),
            ('dy', ctypes.c_long),
            ('mouseData', wintypes.DWORD),
            ('dwFlags', wintypes.DWORD),
            ('time', wintypes.DWORD),
            ('dwExtraInfo', ULONG_PTR),
        ]

    class KEYBDINPUT(ctypes.Structure):
        """Win32 KEYBDINPUT structure for SendInput."""

        _fields_ = [
            ('wVk', wintypes.WORD),
            ('wScan', wintypes.WORD),
            ('dwFlags', wintypes.DWORD),
            ('time', wintypes.DWORD),
            ('dwExtraInfo', ULONG_PTR),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        """Win32 HARDWAREINPUT structure for SendInput."""

        _fields_ = [
            ('uMsg', wintypes.DWORD),
            ('wParamL', wintypes.WORD),
            ('wParamH', wintypes.WORD),
        ]

    class INPUT_UNION(ctypes.Union):
        """Union for SENDINPUT event data."""

        _fields_ = [
            ('mi', MOUSEINPUT),
            ('ki', KEYBDINPUT),
            ('hi', HARDWAREINPUT),
        ]

    class SENDINPUT(ctypes.Structure):
        """Win32 INPUT structure for SendInput API."""

        _fields_ = [
            ('type', wintypes.DWORD),
            ('_input', INPUT_UNION),
        ]

    class PROCESSENTRY32W(ctypes.Structure):
        """Win32 PROCESSENTRY32W structure for process enumeration."""

        _fields_ = [
            ('dwSize', wintypes.DWORD),
            ('cntUsage', wintypes.DWORD),
            ('th32ProcessID', wintypes.DWORD),
            ('th32DefaultHeapID', ctypes.POINTER(ctypes.c_ulong)),
            ('th32ModuleID', wintypes.DWORD),
            ('cntThreads', wintypes.DWORD),
            ('th32ParentProcessID', wintypes.DWORD),
            ('pcPriClassBase', ctypes.c_long),
            ('dwFlags', wintypes.DWORD),
            ('szExeFile', ctypes.c_wchar * MAX_PATH),
        ]

else:
    # Stubs for non-Windows platforms so imports don't break
    INVALID_HANDLE = -1
    ULONG_PTR = None
    KEY_EVENT_RECORD = None  # type: ignore[assignment, misc]
    INPUT_RECORD_UNION = None  # type: ignore[assignment, misc]
    INPUT_RECORD = None  # type: ignore[assignment, misc]
    MOUSEINPUT = None  # type: ignore[assignment, misc]
    KEYBDINPUT = None  # type: ignore[assignment, misc]
    HARDWAREINPUT = None  # type: ignore[assignment, misc]
    INPUT_UNION = None  # type: ignore[assignment, misc]
    SENDINPUT = None  # type: ignore[assignment, misc]
    PROCESSENTRY32W = None  # type: ignore[assignment, misc]
