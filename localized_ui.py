"""Local Tk adapters for reactive presentation text (no global Tk patches).

Only presentation options are translated. Entry variables, Treeview item text,
paths and table contents are never passed through the translation catalogue.
"""

from __future__ import annotations

import tkinter as _tk
from tkinter import colorchooser as _colorchooser
from tkinter import filedialog as _filedialog
from tkinter import messagebox as _messagebox
from tkinter import simpledialog as _simpledialog
from tkinter import ttk as _ttk

from i18n import Message, msg, render, subscribe
from theme import apply_window_theme, palette, subscribe_theme
from translations import ZH


class ThemeMixin:
    """Repaint a window frame when light/dark appearance changes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_window_theme(self)
        subscribe_theme(self._theme_changed)

    def _theme_changed(self):
        try:
            if self.winfo_exists():
                apply_window_theme(self)
        except _tk.TclError:
            pass


class TextMixin:
    def __init__(self, *args, **kwargs):
        self._text_source = kwargs.get("text", "")
        if "text" in kwargs:
            kwargs["text"] = render(kwargs["text"])
        super().__init__(*args, **kwargs)
        subscribe(self._language_changed)

    def configure(self, cnf=None, **kwargs):
        if isinstance(cnf, dict):
            kwargs = {**cnf, **kwargs}
            cnf = None
        if "text" in kwargs:
            self._text_source = kwargs["text"]
            kwargs["text"] = render(kwargs["text"])
        return super().configure(cnf, **kwargs)

    config = configure

    def _language_changed(self):
        if self.winfo_exists():
            super().configure(text=render(self._text_source))


class TitleMixin:
    def title(self, text=None):
        if text is None:
            return super().title()
        if not hasattr(self, "_title_source"):
            subscribe(self._translate_title)
        self._title_source = text
        return super().title(render(text))

    wm_title = title

    def _translate_title(self):
        if self.winfo_exists():
            super().title(render(self._title_source))


class Toplevel(ThemeMixin, TitleMixin, _tk.Toplevel):
    pass


class Menu(_tk.Menu):
    def __init__(self, *args, **kwargs):
        self._labels = {}
        super().__init__(*args, **kwargs)
        self._apply_theme()
        subscribe(self._language_changed)
        subscribe_theme(self._theme_changed)

    def _apply_theme(self):
        if self.winfo_exists():
            colors = palette()
            super().configure(
                background=colors.surface,
                foreground=colors.foreground,
                activebackground=colors.selection_bg,
                activeforeground=colors.selection_fg,
                selectcolor=colors.surface_alt,
                activeborderwidth=0,
                borderwidth=0,
                relief="flat",
            )

    def _theme_changed(self):
        try:
            self._apply_theme()
        except _tk.TclError:
            pass

    def add(self, itemType, cnf=None, **kwargs):
        options = {**(cnf or {}), **kwargs}
        source = options.get("label")
        if source is not None:
            options["label"] = render(source)
        super().add(itemType, **options)
        if source is not None:
            self._labels[self.index("end")] = source

    def entryconfigure(self, index, cnf=None, **kwargs):
        if isinstance(cnf, dict):
            kwargs = {**cnf, **kwargs}
            cnf = None
        if "label" in kwargs:
            self._labels[self.index(index)] = kwargs["label"]
            kwargs["label"] = render(kwargs["label"])
        return super().entryconfigure(index, cnf, **kwargs)

    entryconfig = entryconfigure

    def _language_changed(self):
        if self.winfo_exists():
            for index, source in self._labels.items():
                super().entryconfigure(index, label=render(source))


class Treeview(_ttk.Treeview):
    def __init__(self, *args, **kwargs):
        self._heading_sources = {}
        super().__init__(*args, **kwargs)
        subscribe(self._language_changed)

    def heading(self, column, option=None, **kwargs):
        if "text" in kwargs:
            self._heading_sources[column] = kwargs["text"]
            kwargs["text"] = render(kwargs["text"])
        return super().heading(column, option, **kwargs)

    def _language_changed(self):
        if self.winfo_exists():
            for column, source in self._heading_sources.items():
                super().heading(column, text=render(source))


class DisplayVar(_tk.StringVar):
    """For output only; input and enum variables remain canonical StringVars."""

    def __init__(self, *args, value="", **kwargs):
        self.source = value
        super().__init__(*args, value=render(value), **kwargs)
        subscribe(self._language_changed)

    def set(self, value):
        self.source = value
        super().set(render(value))

    def _language_changed(self):
        try:
            super().set(render(self.source))
        except _tk.TclError:
            pass  # The owning interpreter may already have been destroyed.


class Combobox(_ttk.Combobox):
    """Display translated enum names while retaining canonical model values."""

    def __init__(self, master=None, **kwargs):
        self._choices = tuple(kwargs.get("values", ()))
        self._canonical = kwargs.get("textvariable")
        self._localized = self._canonical is not None and any(str(v) in ZH for v in self._choices)
        self._syncing = False
        if self._localized:
            self._display = _tk.StringVar(master, value=render(self._canonical.get()))
            kwargs["textvariable"] = self._display
            kwargs["values"] = tuple(render(v) for v in self._choices)
        super().__init__(master, **kwargs)
        if self._localized:
            self._model_trace = self._canonical.trace_add("write", self._model_changed)
            self._display.trace_add("write", self._display_changed)
            self.bind("<Destroy>", self._cleanup, add="+")
            subscribe(self._language_changed)

    def _cleanup(self, event):
        if event.widget is self:
            self._canonical.trace_remove("write", self._model_trace)

    def _model_changed(self, *_):
        if not self._syncing:
            self._syncing = True
            try:
                self._display.set(render(self._canonical.get()))
            finally:
                self._syncing = False

    def _display_changed(self, *_):
        if not self._syncing:
            self._syncing = True
            try:
                value = self._display.get()
                original = next((str(v) for v in self._choices if render(v) == value), value)
                self._canonical.set(original)
            finally:
                self._syncing = False

    def _language_changed(self):
        if self.winfo_exists():
            super().configure(values=tuple(render(v) for v in self._choices))
            self._model_changed()


class Text(_tk.Text):
    def __init__(self, *args, **kwargs):
        self._content_source = None
        super().__init__(*args, **kwargs)
        self._apply_theme()
        subscribe(self._language_changed)
        subscribe_theme(self._theme_changed)

    def _apply_theme(self):
        if self.winfo_exists():
            colors = palette()
            super().configure(
                background=colors.surface,
                foreground=colors.foreground,
                insertbackground=colors.foreground,
                selectbackground=colors.selection_bg,
                selectforeground=colors.selection_fg,
                highlightbackground=colors.border,
                highlightcolor=colors.accent,
            )

    def _theme_changed(self):
        try:
            self._apply_theme()
        except _tk.TclError:
            pass

    def insert(self, index, chars, *args):
        if isinstance(chars, Message):
            self._content_source = chars
            chars = render(chars)
        return super().insert(index, chars, *args)

    def delete(self, *args):
        self._content_source = None
        return super().delete(*args)

    def _language_changed(self):
        if self.winfo_exists() and self._content_source is not None:
            state, position = self.cget("state"), self.yview()
            self.configure(state="normal")
            super().delete("1.0", "end")
            super().insert("1.0", render(self._content_source))
            self.configure(state=state)
            self.yview_moveto(position[0])


class Menubutton(TextMixin, _tk.Menubutton):
    """A flat, themed menu-bar button without the popup arrow."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("indicatoron", False)
        kwargs.setdefault("relief", "flat")
        kwargs.setdefault("borderwidth", 0)
        kwargs.setdefault("highlightthickness", 0)
        kwargs.setdefault("padx", 8)
        kwargs.setdefault("pady", 3)
        super().__init__(*args, **kwargs)
        self._apply_theme()
        subscribe_theme(self._theme_changed)

    def _apply_theme(self):
        if self.winfo_exists():
            colors = palette()
            super().configure(
                background=colors.window,
                foreground=colors.foreground,
                activebackground=colors.selection_bg,
                activeforeground=colors.selection_fg,
            )

    def _theme_changed(self):
        try:
            self._apply_theme()
        except _tk.TclError:
            pass


class Listbox(_tk.Listbox):
    def __init__(self, *args, **kwargs):
        self._sources = []
        super().__init__(*args, **kwargs)
        self._apply_theme()
        subscribe(self._language_changed)
        subscribe_theme(self._theme_changed)

    def _apply_theme(self):
        if self.winfo_exists():
            colors = palette()
            super().configure(
                background=colors.surface,
                foreground=colors.foreground,
                selectbackground=colors.selection_bg,
                selectforeground=colors.selection_fg,
                highlightbackground=colors.border,
                highlightcolor=colors.accent,
            )

    def _theme_changed(self):
        try:
            self._apply_theme()
        except _tk.TclError:
            pass

    def insert(self, index, *elements):
        offset = len(self._sources) if index == "end" else int(index)
        self._sources[offset:offset] = elements
        return super().insert(index, *(render(item) for item in elements))

    def delete(self, first, last=None):
        start = int(first)
        end = (
            len(self._sources)
            if last == "end"
            else int(last) + 1
            if last is not None
            else start + 1
        )
        del self._sources[start:end]
        return super().delete(first, last)

    def _language_changed(self):
        if self.winfo_exists():
            selected, position = self.curselection(), self.yview()
            super().delete(0, "end")
            super().insert("end", *(render(item) for item in self._sources))
            for index in selected:
                self.selection_set(index)
            self.yview_moveto(position[0])


class _Namespace:
    def __init__(self, module, **overrides):
        self._module = module
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(self._module, name)


tk = _Namespace(
    _tk, Toplevel=Toplevel, Menu=Menu, Text=Text, Listbox=Listbox, Menubutton=Menubutton
)
ttk = _Namespace(_ttk, Treeview=Treeview, Combobox=Combobox)
for _name in ("Label", "Button", "Checkbutton", "Radiobutton", "LabelFrame", "Menubutton"):
    setattr(ttk, _name, type(_name, (TextMixin, getattr(_ttk, _name)), {}))


class _DialogProxy:
    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        function = getattr(self._module, name)
        if not callable(function):
            return function

        def show(*args, **kwargs):
            args = tuple(render(arg) for arg in args)
            for key in ("title", "message", "prompt", "detail"):
                if key in kwargs:
                    kwargs[key] = render(kwargs[key])
            if "filetypes" in kwargs:
                kwargs["filetypes"] = [
                    (render(label), pattern) for label, pattern in kwargs["filetypes"]
                ]
            return function(*args, **kwargs)

        return show


class _StringDialog(ThemeMixin, TitleMixin, _simpledialog.Dialog):
    def __init__(self, title, prompt, *, parent=None, initialvalue=None, show=None):
        self.prompt = prompt
        self.initialvalue = initialvalue
        self.show = show
        super().__init__(parent, title)

    def body(self, master):
        ttk.Label(master, text=self.prompt, justify="left", wraplength=620).pack(
            fill="x", padx=8, pady=6
        )
        self.entry = ttk.Entry(master, width=55, show=self.show or "")
        self.entry.pack(fill="x", padx=8, pady=6)
        if self.initialvalue is not None:
            self.entry.insert(0, self.initialvalue)
            self.entry.selection_range(0, "end")
        return self.entry

    def buttonbox(self):
        row = ttk.Frame(self)
        ttk.Button(row, text=msg("OK"), command=self.ok, default="active").pack(
            side="left", padx=5, pady=8
        )
        ttk.Button(row, text=msg("Cancel"), command=self.cancel).pack(side="left", padx=5, pady=8)
        row.pack()
        self.bind("<Return>", self.ok)
        self.bind("<Escape>", self.cancel)

    def apply(self):
        self.result = self.entry.get()


class _StringDialogProxy(_DialogProxy):
    def askstring(self, title, prompt, **kwargs):
        return _StringDialog(title, prompt, **kwargs).result


class _MessageDialog(ThemeMixin, TitleMixin, _simpledialog.Dialog):
    def __init__(self, title, message, *, parent, choices, default, detail="", icon=None):
        self.message_source = message
        self.detail = detail
        self.choices = choices
        self.default = default
        self.icon = icon
        super().__init__(parent, title)

    def body(self, master):
        if self.icon:
            ttk.Label(
                master,
                text={"error": "✕", "warning": "⚠", "info": "ⓘ"}.get(self.icon, ""),
                font=("Segoe UI", 20),
            ).pack(side="left", padx=10)
        column = ttk.Frame(master, padding=10)
        column.pack(side="left", fill="both", expand=True)
        ttk.Label(column, text=self.message_source, justify="left", wraplength=640).pack(fill="x")
        if self.detail:
            ttk.Label(column, text=self.detail, justify="left", wraplength=640).pack(
                fill="x", pady=(8, 0)
            )

    def buttonbox(self):
        row = ttk.Frame(self, padding=8)
        row.pack()
        for code, label, result in self.choices:
            button = ttk.Button(
                row,
                text=msg(label),
                command=lambda value=result: self._choose(value),
                default="active" if code == self.default else "normal",
            )
            button.pack(side="left", padx=5)
            if code == self.default:
                self.bind("<Return>", lambda _, value=result: self._choose(value))
        self.bind("<Escape>", self.cancel)

    def _choose(self, result):
        self.result = result
        self.cancel()


class _MessageBoxProxy(_DialogProxy):
    def _show_dialog(self, title, message, choices, *, default, default_icon, **kwargs):
        return _MessageDialog(
            title,
            message,
            parent=kwargs.get("parent"),
            choices=choices,
            default=kwargs.get("default", default),
            detail=kwargs.get("detail", ""),
            icon=kwargs.get("icon", default_icon),
        ).result

    def showinfo(self, title=None, message=None, **kwargs):
        return self._show_dialog(
            title, message, (("ok", "OK", "ok"),), default="ok", default_icon="info", **kwargs
        )

    def showwarning(self, title=None, message=None, **kwargs):
        return self._show_dialog(
            title, message, (("ok", "OK", "ok"),), default="ok", default_icon="warning", **kwargs
        )

    def showerror(self, title=None, message=None, **kwargs):
        return self._show_dialog(
            title, message, (("ok", "OK", "ok"),), default="ok", default_icon="error", **kwargs
        )

    def askyesno(self, title=None, message=None, **kwargs):
        default = kwargs.pop("default", "yes")
        result = self._show_dialog(
            title,
            message,
            (("yes", "Yes", True), ("no", "No", False)),
            default=default,
            default_icon="question",
            **kwargs,
        )
        return bool(result)

    def askyesnocancel(self, title=None, message=None, **kwargs):
        default = kwargs.pop("default", "yes")
        return self._show_dialog(
            title,
            message,
            (("yes", "Yes", True), ("no", "No", False), ("cancel", "Cancel", None)),
            default=default,
            default_icon="question",
            **kwargs,
        )


messagebox = _MessageBoxProxy(_messagebox)
filedialog = _DialogProxy(_filedialog)
simpledialog = _StringDialogProxy(_simpledialog)
colorchooser = _DialogProxy(_colorchooser)
