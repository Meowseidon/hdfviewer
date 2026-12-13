"""Share a small payload between HDF Viewer windows through the OS clipboard.

Windows uses a private clipboard format, so copying a tree object does not put
text on the clipboard (table paste and other applications ignore it). Other
platforms fall back to Tk's text clipboard. Windows failures stay local rather
than exposing an internal token to ordinary text paste.
"""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes

CLIPBOARD_FORMAT_NAME = "HdfViewer.Clipboard"
GMEM_MOVEABLE = 0x0002
OPEN_ATTEMPTS = 5
OPEN_DELAY_SECONDS = 0.02
MAX_PAYLOAD_BYTES = 1024 * 1024

if sys.platform == "win32":
    _user32 = ctypes.windll.user32
    _kernel32 = ctypes.windll.kernel32

    _user32.OpenClipboard.argtypes = [wintypes.HWND]
    _user32.OpenClipboard.restype = wintypes.BOOL
    _user32.EmptyClipboard.restype = wintypes.BOOL
    _user32.CloseClipboard.restype = wintypes.BOOL
    _user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    _user32.SetClipboardData.restype = wintypes.HANDLE
    _user32.GetClipboardData.argtypes = [wintypes.UINT]
    _user32.GetClipboardData.restype = wintypes.HANDLE
    _user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
    _user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
    _user32.RegisterClipboardFormatW.argtypes = [wintypes.LPCWSTR]
    _user32.RegisterClipboardFormatW.restype = wintypes.UINT

    _kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    _kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    _kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    _kernel32.GlobalLock.restype = ctypes.c_void_p
    _kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    _kernel32.GlobalUnlock.restype = wintypes.BOOL
    _kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
    _kernel32.GlobalFree.restype = wintypes.HGLOBAL
    _kernel32.GlobalSize.argtypes = [wintypes.HGLOBAL]
    _kernel32.GlobalSize.restype = ctypes.c_size_t

    _clipboard_format = _user32.RegisterClipboardFormatW(CLIPBOARD_FORMAT_NAME)
else:
    _clipboard_format = 0


def _open_clipboard(owner=None) -> bool:
    for attempt in range(OPEN_ATTEMPTS):
        if _user32.OpenClipboard(owner):
            return True
        if attempt + 1 < OPEN_ATTEMPTS:
            time.sleep(OPEN_DELAY_SECONDS)
    return False


def _set_windows_payload(payload: str, owner: int) -> None:
    if not _clipboard_format:
        raise OSError("cannot register the clipboard format")
    data = payload.encode("utf-16-le") + b"\x00\x00"
    if not owner:
        raise OSError("a window is required to own the clipboard")
    if len(data) > MAX_PAYLOAD_BYTES:
        raise ValueError("clipboard payload is too large")
    handle = _kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
    if not handle:
        raise OSError("cannot allocate clipboard memory")
    opened = False
    try:
        pointer = _kernel32.GlobalLock(handle)
        if not pointer:
            raise OSError("cannot lock clipboard memory")
        try:
            ctypes.memmove(pointer, data, len(data))
        finally:
            _kernel32.GlobalUnlock(handle)
        opened = _open_clipboard(owner)
        if not opened:
            raise OSError("another application is holding the clipboard")
        if not _user32.EmptyClipboard():
            raise OSError("cannot clear the clipboard")
        if not _user32.SetClipboardData(_clipboard_format, handle):
            raise OSError("cannot set clipboard data")
        handle = None  # Windows now owns the allocation.
    finally:
        if handle:
            _kernel32.GlobalFree(handle)
        if opened:
            _user32.CloseClipboard()


def _get_windows_payload() -> str | None:
    if not _clipboard_format or not _user32.IsClipboardFormatAvailable(_clipboard_format):
        return None
    if not _open_clipboard():
        raise OSError("another application is holding the clipboard")
    try:
        handle = _user32.GetClipboardData(_clipboard_format)
        if not handle:
            return None
        size = _kernel32.GlobalSize(handle)
        if size < 2 or size > MAX_PAYLOAD_BYTES or size % 2:
            raise ValueError("invalid clipboard payload size")
        pointer = _kernel32.GlobalLock(handle)
        if not pointer:
            return None
        try:
            data = ctypes.string_at(pointer, size).decode("utf-16-le")
            if "\x00" not in data:
                raise ValueError("unterminated clipboard payload")
            return data.split("\x00", 1)[0]
        finally:
            _kernel32.GlobalUnlock(handle)
    finally:
        _user32.CloseClipboard()


def set_payload(payload: str, widget=None) -> bool:
    """Put payload on the system clipboard; True when a clipboard is available."""
    if sys.platform == "win32":
        try:
            _set_windows_payload(payload, widget.winfo_id() if widget is not None else 0)
            return True
        except Exception:
            return False
    if widget is not None:
        try:
            widget.clipboard_clear()
            widget.clipboard_append(payload)
            widget.update_idletasks()
            return True
        except Exception:
            return False
    return False


def set_text(text: str, widget=None) -> bool:
    """Put ordinary text on the system clipboard so other applications can paste it.

    This replaces any HDF payload previously placed by ``set_payload`` because
    the OS clipboard holds only one owner's data at a time.
    """
    if widget is None:
        return False
    try:
        widget.clipboard_clear()
        widget.clipboard_append(text)
        widget.update_idletasks()
        return True
    except Exception:
        return False


def get_payload(widget=None) -> str | None:
    """Return our clipboard payload, or None when it is not on the clipboard."""
    if sys.platform == "win32":
        try:
            return _get_windows_payload()
        except Exception:
            return None
    if widget is not None:
        try:
            return widget.clipboard_get()
        except Exception:
            return None
    return None
