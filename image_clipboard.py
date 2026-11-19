"""Publish a rendered figure as a standard Windows clipboard bitmap."""

import ctypes
import io
import sys

from PIL import Image

import system_clipboard as clipboard
from i18n import msg


def png_to_dib(png):
    with Image.open(io.BytesIO(png)) as image:
        output = io.BytesIO()
        image.convert("RGB").save(output, "BMP")
    # CF_DIB starts at BITMAPINFOHEADER, without the 14-byte BMP file header.
    return output.getvalue()[14:]


def copy_png(png, owner):
    if sys.platform != "win32":
        raise OSError(msg("Image clipboard is currently supported on Windows. Use Export instead."))
    data = png_to_dib(png)
    handle = clipboard._kernel32.GlobalAlloc(clipboard.GMEM_MOVEABLE, len(data))
    if not handle:
        raise OSError(msg("Cannot allocate clipboard image memory"))
    opened = False
    try:
        pointer = clipboard._kernel32.GlobalLock(handle)
        if not pointer:
            raise OSError(msg("Cannot lock clipboard image memory"))
        try:
            ctypes.memmove(pointer, data, len(data))
        finally:
            clipboard._kernel32.GlobalUnlock(handle)
        if not owner:
            raise OSError(msg("A window is required to own the clipboard"))
        opened = clipboard._open_clipboard(owner)
        if not opened:
            raise OSError(msg("Another application is holding the clipboard; try again."))
        if not clipboard._user32.EmptyClipboard():
            raise OSError(msg("Cannot clear clipboard"))
        if not clipboard._user32.SetClipboardData(8, handle):
            raise OSError(msg("Cannot publish clipboard image"))
        handle = None
    finally:
        if handle:
            clipboard._kernel32.GlobalFree(handle)
        if opened:
            clipboard._user32.CloseClipboard()
