"""Application appearance: light and dark palettes, following the system.

The stored preference is ``system``, ``light`` or ``dark``.  ``system`` reads
the Windows "app mode" registry value (and the macOS / GNOME preference on
other platforms) and is re-checked while the application runs.  Everything
visual reads the active :class:`Palette`, so a theme switch never touches HDF
data, table contents or background jobs.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import weakref
from dataclasses import dataclass
from tkinter import TclError, ttk

from i18n import load_settings, save_settings

MODES = ("system", "light", "dark")
DEFAULT_MODE = "system"


@dataclass(frozen=True)
class Palette:
    dark: bool
    window: str
    surface: str
    surface_alt: str
    foreground: str
    muted: str
    border: str
    accent: str
    accent_foreground: str
    selection_bg: str
    selection_fg: str
    error: str
    highlight_bg: str
    highlight_fg: str
    graph_line: str
    sheet_theme: str


LIGHT = Palette(
    dark=False,
    window="#f0f2f5",
    surface="#ffffff",
    surface_alt="#e7eaef",
    foreground="#1f2937",
    muted="#6b7280",
    border="#c4cad3",
    accent="#2563eb",
    accent_foreground="#ffffff",
    selection_bg="#cfe1fb",
    selection_fg="#111827",
    error="#c0392b",
    highlight_bg="#fff0a6",
    highlight_fg="#1f2937",
    graph_line="#374151",
    sheet_theme="light blue",
)

DARK = Palette(
    dark=True,
    window="#1e2023",
    surface="#26282c",
    surface_alt="#2f3237",
    foreground="#e5e7ea",
    muted="#9aa1ab",
    border="#3e4248",
    accent="#5b9dff",
    accent_foreground="#0d1520",
    selection_bg="#33475e",
    selection_fg="#f3f5f8",
    error="#ff7b72",
    highlight_bg="#6b5717",
    highlight_fg="#ffe8a3",
    graph_line="#c3c8ce",
    sheet_theme="dark",
)

_mode = DEFAULT_MODE
_resolved = "light"
_loaded = False
_root = None
_watch_root = None
_watch_id = None
_listeners = []


def get_mode() -> str:
    return _mode


def get_theme() -> str:
    """Return the active appearance: ``light`` or ``dark``."""
    return _resolved


def palette() -> Palette:
    return DARK if _resolved == "dark" else LIGHT


def detect_system_theme() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
            ) as key:
                light, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
            return "light" if int(light) else "dark"
        except (OSError, ValueError):
            return "light"
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["defaults", "read", "-g", "AppleInterfaceStyle"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if result.returncode == 0 and "dark" in result.stdout.casefold():
                return "dark"
        except (OSError, subprocess.SubprocessError):
            pass
        return "light"
    try:
        result = subprocess.run(
            ["gsettings", "get", "org.gnome.desktop.interface", "color-scheme"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if result.returncode == 0:
            value = result.stdout.strip().casefold()
            if "dark" in value:
                return "dark"
            if "light" in value:
                return "light"
    except (OSError, subprocess.SubprocessError):
        pass
    return "light"


def resolve_mode(mode: str | None = None) -> str:
    mode = _mode if mode is None else mode
    return detect_system_theme() if mode == "system" else mode


def load_theme():
    """Read the stored preference; missing or invalid values follow the system."""
    global _mode, _resolved, _loaded
    mode = load_settings().get("theme", DEFAULT_MODE)
    _mode = mode if mode in MODES else DEFAULT_MODE
    _resolved = resolve_mode(_mode)
    _loaded = True


def set_mode(mode: str, *, persist: bool = False):
    global _mode, _resolved
    if mode not in MODES:
        raise ValueError(f"Unsupported appearance: {mode}")
    if persist:
        settings = load_settings()
        settings["theme"] = mode
        save_settings(settings)
    resolved = resolve_mode(mode)
    if mode == _mode and resolved == _resolved:
        return
    _mode, _resolved = mode, resolved
    _refresh_root()
    _notify()


def init(root):
    """Configure the Tk interpreter, its styles and the system watch."""
    global _root, _loaded
    _root = root
    if not _loaded:
        load_theme()
    _apply(root)
    _start_watch(root)
    root.bind("<Destroy>", _on_destroy, add="+")


def subscribe_theme(callback):
    """Observe appearance changes without keeping a window alive."""
    _listeners.append(weakref.WeakMethod(callback))


def apply_window_theme(window):
    """Colour one window frame and its title bar."""
    p = palette()
    try:
        window.configure(background=p.window)
    except TclError:
        return
    _apply_titlebar(window, p.dark)


def apply_to_sheet(sheet):
    """Use tksheet's built-in theme plus palette-matching surfaces."""
    p = palette()
    sheet.change_theme(p.sheet_theme, redraw=False)
    if p.dark:
        sheet.set_options(
            redraw=False,
            table_bg=p.surface,
            table_editor_bg=p.surface,
            table_editor_fg=p.foreground,
            table_fg=p.foreground,
            table_grid_fg=p.border,
            header_bg=p.surface_alt,
            header_editor_bg=p.surface_alt,
            header_fg=p.muted,
            header_grid_fg=p.border,
            header_border_fg=p.border,
            index_bg=p.surface_alt,
            index_editor_bg=p.surface_alt,
            index_fg=p.muted,
            index_grid_fg=p.border,
            index_border_fg=p.border,
            top_left_bg=p.surface_alt,
            top_left_fg=p.border,
        )


def _apply(root):
    _apply_options(root)
    _apply_styles(root)
    apply_window_theme(root)


def _refresh_root():
    root = _root
    if root is None:
        return
    try:
        if not root.winfo_exists():
            return
        _apply(root)
    except TclError:
        pass


def _apply_options(root):
    p = palette()
    options = {
        "*Background": p.window,
        "*Foreground": p.foreground,
        "*highlightBackground": p.border,
        "*highlightColor": p.accent,
        "*insertBackground": p.foreground,
        "*selectBackground": p.selection_bg,
        "*selectForeground": p.selection_fg,
        "*Menu.background": p.surface,
        "*Menu.foreground": p.foreground,
        "*Menu.activeBackground": p.selection_bg,
        "*Menu.activeForeground": p.selection_fg,
        "*Menu.selectColor": p.surface_alt,
        "*TCombobox*Listbox.background": p.surface,
        "*TCombobox*Listbox.foreground": p.foreground,
        "*TCombobox*Listbox.selectBackground": p.accent,
        "*TCombobox*Listbox.selectForeground": p.accent_foreground,
    }
    for pattern, value in options.items():
        root.option_add(pattern, value)


def _apply_styles(root):
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    p = palette()
    style.configure(
        ".",
        background=p.window,
        foreground=p.foreground,
        fieldbackground=p.surface,
        bordercolor=p.border,
        lightcolor=p.surface_alt,
        darkcolor=p.surface_alt,
        troughcolor=p.surface_alt,
        selectbackground=p.selection_bg,
        selectforeground=p.selection_fg,
        focuscolor=p.accent,
    )
    style.configure("TFrame", background=p.window)
    style.configure("TLabel", background=p.window, foreground=p.foreground)
    style.configure("Placeholder.TLabel", background=p.surface, foreground=p.muted)
    style.configure(
        "TLabelframe",
        background=p.window,
        bordercolor=p.border,
        lightcolor=p.window,
        darkcolor=p.window,
    )
    style.configure("TLabelframe.Label", background=p.window, foreground=p.foreground)
    style.configure(
        "TButton",
        background=p.surface_alt,
        foreground=p.foreground,
        bordercolor=p.border,
        lightcolor=p.surface_alt,
        darkcolor=p.surface_alt,
        focuscolor=p.accent,
        padding=(9, 3),
    )
    style.map(
        "TButton",
        background=[
            ("disabled", p.surface_alt),
            ("pressed", p.border),
            ("active", p.selection_bg),
        ],
        foreground=[("disabled", p.muted)],
        bordercolor=[("focus", p.accent)],
    )
    for button_style in ("TCheckbutton", "TRadiobutton"):
        style.configure(
            button_style,
            background=p.window,
            foreground=p.foreground,
            indicatorbackground=p.surface,
            indicatorforeground=p.accent,
            upperbordercolor=p.border,
            lowerbordercolor=p.border,
        )
        style.map(
            button_style,
            background=[("active", p.window)],
            foreground=[("disabled", p.muted)],
            indicatorbackground=[
                ("disabled", p.surface_alt),
                ("selected", p.accent),
                ("active", p.surface_alt),
            ],
            indicatorforeground=[("selected", p.accent_foreground)],
        )
    style.configure(
        "TEntry",
        fieldbackground=p.surface,
        foreground=p.foreground,
        bordercolor=p.border,
        lightcolor=p.surface,
        darkcolor=p.surface,
    )
    style.map(
        "TEntry",
        fieldbackground=[("disabled", p.surface_alt)],
        foreground=[("disabled", p.muted)],
        bordercolor=[("focus", p.accent)],
    )
    style.configure(
        "TCombobox",
        fieldbackground=p.surface,
        background=p.surface_alt,
        foreground=p.foreground,
        arrowcolor=p.foreground,
        bordercolor=p.border,
        lightcolor=p.surface,
        darkcolor=p.surface,
        selectbackground=p.surface,
        selectforeground=p.foreground,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("disabled", p.surface_alt), ("readonly", p.surface)],
        foreground=[("disabled", p.muted), ("readonly", p.foreground)],
        arrowcolor=[("active", p.accent), ("disabled", p.muted)],
    )
    style.configure(
        "TScrollbar",
        background=p.surface_alt,
        troughcolor=p.window,
        bordercolor=p.border,
        arrowcolor=p.foreground,
        lightcolor=p.surface_alt,
        darkcolor=p.surface_alt,
    )
    style.map(
        "TScrollbar",
        background=[("disabled", p.window), ("pressed", p.accent), ("active", p.border)],
    )
    style.configure(
        "TProgressbar",
        background=p.accent,
        troughcolor=p.surface_alt,
        bordercolor=p.border,
        lightcolor=p.accent,
        darkcolor=p.accent,
    )
    style.configure("TPanedwindow", background=p.window)
    style.configure("Sash", background=p.border, lightcolor=p.border, darkcolor=p.border)
    style.configure("TSeparator", background=p.border)
    style.configure(
        "Treeview",
        background=p.surface,
        fieldbackground=p.surface,
        foreground=p.foreground,
        bordercolor=p.border,
        lightcolor=p.surface,
        darkcolor=p.surface,
    )
    style.map(
        "Treeview",
        background=[("selected", p.selection_bg)],
        foreground=[("selected", p.selection_fg)],
    )
    style.configure(
        "Treeview.Heading",
        background=p.surface_alt,
        foreground=p.foreground,
        bordercolor=p.border,
        lightcolor=p.surface_alt,
        darkcolor=p.surface_alt,
        relief="flat",
    )
    style.map("Treeview.Heading", background=[("active", p.selection_bg)])


def _apply_titlebar(window, dark):
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        frame = window.wm_frame()
        hwnd = int(frame, 16) if frame else int(window.winfo_id())
    except (TclError, ValueError):
        return
    if not hwnd:
        return
    try:
        value = ctypes.c_int(1 if dark else 0)
        dwmapi = ctypes.windll.dwmapi
        for attribute in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE
            if (
                dwmapi.DwmSetWindowAttribute(
                    hwnd, attribute, ctypes.byref(value), ctypes.sizeof(value)
                )
                == 0
            ):
                break
        # Ask Windows to repaint the non-client area with the new setting.
        ctypes.windll.user32.SetWindowPos(
            hwnd, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020
        )
    except (AttributeError, OSError):
        pass


def _on_destroy(event):
    global _root
    if event.widget is _root:
        _stop_watch()
        _root = None


def _stop_watch():
    global _watch_root, _watch_id
    if _watch_root is not None and _watch_id is not None:
        try:
            _watch_root.after_cancel(_watch_id)
        except TclError:
            pass
    _watch_root = None
    _watch_id = None


def _start_watch(root):
    global _watch_root
    _stop_watch()
    _watch_root = root
    _schedule_watch()


def _schedule_watch():
    global _watch_id
    root = _watch_root
    if root is None:
        return
    interval = 2000 if sys.platform == "win32" else 15000
    try:
        _watch_id = root.after(interval, _poll_system)
    except TclError:
        _watch_id = None


def _poll_system():
    global _watch_id, _resolved
    _watch_id = None
    if _mode == "system":
        resolved = detect_system_theme()
        if resolved != _resolved:
            _resolved = resolved
            _refresh_root()
            _notify()
    _schedule_watch()


def _notify():
    for reference in list(_listeners):
        callback = reference()
        if callback is None:
            _listeners.remove(reference)
            continue
        try:
            callback()
        except TclError:
            _listeners.remove(reference)
