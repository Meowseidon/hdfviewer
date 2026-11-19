"""Application language, persistent preference and deferred presentation text.

Messages keep their English source and their original arguments. Switching the
language never reads or modifies HDF data, input variables or worker jobs.
"""

from __future__ import annotations

import json
import os
import tempfile
import weakref
from pathlib import Path

from translations import ZH

DEFAULT_LANGUAGE = "zh_CN"
LANGUAGES = ("zh_CN", "en")
_language = DEFAULT_LANGUAGE
_listeners = []


def settings_path():
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".config"))
    return base / "hdfviewer" / "settings.json"


def get_language():
    return _language


def load_language():
    try:
        value = json.loads(settings_path().read_text(encoding="utf-8"))
        language = (
            value.get("language", DEFAULT_LANGUAGE) if isinstance(value, dict) else DEFAULT_LANGUAGE
        )
    except (OSError, ValueError):
        language = DEFAULT_LANGUAGE
    set_language(language if language in LANGUAGES else DEFAULT_LANGUAGE, persist=False)


def set_language(language, *, persist=False):
    global _language
    if language not in LANGUAGES:
        raise ValueError(f"Unsupported language: {language}")
    if persist:
        path = settings_path()
        try:
            settings = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            settings = {}
        if not isinstance(settings, dict):
            settings = {}
        settings["language"] = language
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix="settings-",
                suffix=".tmp",
                delete=False,
            ) as output:
                temporary = Path(output.name)
                json.dump(settings, output, ensure_ascii=False, indent=2)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    if language == _language:
        return
    _language = language
    if _listeners:
        from tkinter import TclError

    for reference in list(_listeners):
        callback = reference()
        if callback is None:
            _listeners.remove(reference)
        else:
            try:
                callback()
            except TclError:
                owner = callback.__self__
                widget = getattr(owner, "window", getattr(owner, "root", owner))
                try:
                    alive = widget.winfo_exists()
                except TclError:
                    alive = False
                if alive:
                    raise
                _listeners.remove(reference)


def subscribe(callback):
    """Observe language changes without keeping a window alive."""
    _listeners.append(weakref.WeakMethod(callback))


class Message(str):
    """English-compatible text whose presentation can be rendered repeatedly."""

    def __new__(cls, source, *arguments):
        arguments = tuple(
            error_text(arg) if isinstance(arg, BaseException) else arg for arg in arguments
        )
        value = str(source).format(*arguments) if arguments else str(source)
        result = super().__new__(cls, value)
        result.source = source
        result.arguments = arguments
        result.parts = None
        return result

    def render(self):
        if self.parts is not None:
            return "".join(
                render(part) if isinstance(part, Message) else str(part) for part in self.parts
            )
        source = ZH.get(self.source, self.source) if _language == "zh_CN" else self.source
        return (
            source.format(
                *(render(arg) if isinstance(arg, Message) else arg for arg in self.arguments)
            )
            if self.arguments
            else source
        )

    def __add__(self, other):
        return join_text("", (self, other))

    def __radd__(self, other):
        return join_text("", (other, self))


def msg(source, *arguments):
    if isinstance(source, Message) and not arguments:
        return source
    return Message(source, *arguments)


def join_text(separator, parts):
    parts = list(parts)
    result = Message(separator.join(map(str, parts)))
    result.parts = []
    for index, part in enumerate(parts):
        if index:
            result.parts.append(separator)
        result.parts.append(part)
    return result


def render(value):
    if isinstance(value, Message):
        return value.render()
    return ZH.get(value, value) if _language == "zh_CN" and isinstance(value, str) else value


def error_text(error):
    """Translate known application errors; preserve unknown library diagnostics."""
    # Error producers return Message as their first argument; keep the original
    # arguments rather than attempting text substitution in paths or HDF values.
    if isinstance(error, Message):
        return error
    if isinstance(error, BaseException) and error.args and isinstance(error.args[0], Message):
        return error.args[0]
    return msg(str(error))
