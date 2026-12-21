"""Win32 ctypes process inspection helpers (no subprocess overhead on Windows)."""

import ctypes
import datetime
import os

_WIN32_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_WIN32_STILL_ACTIVE = 259
_WIN32_ERROR_ACCESS_DENIED = 5
_WIN32_EPOCH_OFFSET_100NS = 116444736000000000
_WIN32_KERNEL32 = None
_WIN32_FILETIME_CLS = None


def _win32_kernel32():
    """Carga y configura kernel32.dll con cache para consultas rapidas de PID en Windows."""
    global _WIN32_KERNEL32, _WIN32_FILETIME_CLS
    if _WIN32_KERNEL32 is not None:
        return _WIN32_KERNEL32, _WIN32_FILETIME_CLS
    if os.name != "nt":
        return None, None
    from ctypes import wintypes

    class _FILETIME(ctypes.Structure):
        _fields_ = [
            ("dwLowDateTime", wintypes.DWORD),
            ("dwHighDateTime", wintypes.DWORD),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
    ]
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    _WIN32_KERNEL32 = k32
    _WIN32_FILETIME_CLS = _FILETIME
    return k32, _FILETIME


def _win32_pid_alive(pid):
    """Comprueba si un PID sigue vivo en Windows via Win32 API (sin subprocesos)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    k32, _ = _win32_kernel32()
    if k32 is None:
        return False
    handle = k32.OpenProcess(_WIN32_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ctypes.get_last_error() == _WIN32_ERROR_ACCESS_DENIED
    try:
        exit_code = ctypes.c_ulong(0)
        if not k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return False
        return exit_code.value == _WIN32_STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def _win32_process_starttime(pid):
    """Hora de creacion UTC ISO-8601 de un PID en Windows via GetProcessTimes."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    k32, filetime_cls = _win32_kernel32()
    if k32 is None or filetime_cls is None:
        return None
    handle = k32.OpenProcess(_WIN32_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        creation = filetime_cls()
        exit_t = filetime_cls()
        kernel_t = filetime_cls()
        user_t = filetime_cls()
        if not k32.GetProcessTimes(
            handle,
            ctypes.byref(creation),
            ctypes.byref(exit_t),
            ctypes.byref(kernel_t),
            ctypes.byref(user_t),
        ):
            return None
        ticks = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
        unix_100ns = ticks - _WIN32_EPOCH_OFFSET_100NS
        if unix_100ns < 0:
            return None
        secs, rem_100ns = divmod(unix_100ns, 10_000_000)
        dt = datetime.datetime.fromtimestamp(secs, tz=datetime.timezone.utc)
        return f"{dt.strftime('%Y-%m-%dT%H:%M:%S')}.{rem_100ns:07d}Z"
    except (OSError, OverflowError, ValueError):
        return None
    finally:
        k32.CloseHandle(handle)
