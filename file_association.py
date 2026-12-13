"""Per-user Windows registration and a record of the previous .hdf handler.

Default changes always go through Windows Settings. UserChoice (including its
protected hash) is never written, deleted, or replayed from a backup.
"""

import ctypes
import json
import os
import sys
import tempfile
from ctypes import wintypes
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from i18n import msg
from windows_launcher import build_launcher

EXTENSION = ".hdf"
PROG_ID = "HdfViewer.HDF"
APP_NAME = "hdfviewer"
CAPABILITIES = r"Software\HdfViewer\Capabilities"
SETTINGS_URI = "ms-settings:defaultapps"


@dataclass(frozen=True)
class Association:
    prog_id: str
    name: str
    executable: str
    command: str

    @property
    def description(self):
        if not self.prog_id:
            return msg("No default application")
        return msg("{0}\n{1}", self.name or self.prog_id, self.executable or self.prog_id)

    def matches(self, other):
        identities = {self.prog_id.casefold(), other.prog_id.casefold()}
        same_application = len(identities) == 1 or identities <= {
            PROG_ID.casefold(),
            r"applications\hdfviewer.exe",
        }
        return (
            same_application
            and self.executable.casefold() == other.executable.casefold()
            and self.command == other.command
        )


def _require_windows():
    if sys.platform != "win32":
        raise OSError(msg("File associations are available on Windows only."))


def _query_string(kind, association=EXTENSION):
    _require_windows()
    query = ctypes.WinDLL("shlwapi").AssocQueryStringW
    query.argtypes = [
        wintypes.DWORD,
        ctypes.c_int,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    query.restype = ctypes.c_long
    length = wintypes.DWORD()
    flags = 0x400  # ASSOCF_INIT_IGNOREUNKNOWN: do not back up the Open With fallback.
    result = query(flags, kind, association, None, None, ctypes.byref(length)) & 0xFFFFFFFF
    if result == 0x80070483:  # HRESULT_FROM_WIN32(ERROR_NO_ASSOCIATION)
        return ""
    if result != 1 or not 0 < length.value <= 32768:
        raise OSError(msg("Cannot query the Windows file association (0x{0:08X}).", result))
    buffer = ctypes.create_unicode_buffer(length.value)
    result = query(flags, kind, association, None, buffer, ctypes.byref(length)) & 0xFFFFFFFF
    if result != 0:
        raise OSError(msg("Cannot read the Windows file association (0x{0:08X}).", result))
    return buffer.value


def current_association():
    prog_id = _query_string(20)  # ASSOCSTR_PROGID
    if not prog_id:
        return Association("", "", "", "")
    current = Association(prog_id, _query_string(4), _query_string(2), _query_string(1))
    if prog_id != _query_string(20):
        raise OSError(msg("The default application changed while reading it. Please refresh."))
    return current


def registered_association():
    return Association(PROG_ID, APP_NAME, _query_string(2, PROG_ID), _query_string(1, PROG_ID))


def launch_command():
    """Quote absolute paths for Explorer, including the incoming file argument."""
    if getattr(sys, "frozen", False):
        args = [str(Path(sys.executable).resolve())]
    else:
        python = Path(sys.executable).resolve().with_name("pythonw.exe")
        script = Path(__file__).resolve().with_name("main.py")
        launcher = build_launcher(
            python, script, script.parent / "build" / "association" / "hdfviewer.exe"
        )
        args = [str(launcher)]
    # Windows paths cannot contain quotes; quote every argument, including %1.
    command = " ".join('"' + arg + '"' for arg in args)
    if any('"' in arg for arg in args):
        raise OSError(msg("The application path contains an invalid quote."))
    return command + ' "%1"'


def register_application():
    """Advertise only .hdf; do not change its default or other applications' keys."""
    _require_windows()
    import winreg

    command = launch_command()
    executable = command.split('"')[1]
    icon = f'"{executable}",0'
    entries = [
        (f"Software\\Classes\\{PROG_ID}", "", "HDF file"),
        (rf"Software\Classes\{PROG_ID}\DefaultIcon", "", icon),
        (f"Software\\Classes\\{PROG_ID}\\Application", "ApplicationName", APP_NAME),
        (rf"Software\Classes\{PROG_ID}\Application", "ApplicationIcon", icon),
        (f"Software\\Classes\\{PROG_ID}\\shell\\open\\command", "", command),
        (r"Software\Classes\Applications\hdfviewer.exe", "FriendlyAppName", APP_NAME),
        (r"Software\Classes\Applications\hdfviewer.exe\DefaultIcon", "", icon),
        (r"Software\Classes\Applications\hdfviewer.exe\shell\open\command", "", command),
        (r"Software\Classes\Applications\hdfviewer.exe\SupportedTypes", EXTENSION, ""),
        (r"Software\Microsoft\Windows\CurrentVersion\App Paths\hdfviewer.exe", "", executable),
        (r"Software\Classes\.hdf\OpenWithProgids", PROG_ID, ""),
        (CAPABILITIES, "ApplicationName", APP_NAME),
        (CAPABILITIES, "ApplicationIcon", icon),
        (CAPABILITIES, "ApplicationDescription", "Browse and edit HDF5 files"),
        (CAPABILITIES + r"\FileAssociations", EXTENSION, PROG_ID),
        (r"Software\RegisteredApplications", APP_NAME, CAPABILITIES),
    ]
    for path, name, value in entries:
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, path, 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)
    notify = ctypes.WinDLL("shell32").SHChangeNotify
    notify.argtypes = [ctypes.c_long, wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p]
    notify.restype = None
    notify(0x08000000, 0, None, None)  # SHCNE_ASSOCCHANGED, SHCNF_IDLIST


class AssociationManager:
    def __init__(self, backup_path=None):
        if backup_path is None:
            local = os.environ.get("LOCALAPPDATA")
            if not local:
                raise OSError(
                    msg("LOCALAPPDATA is not available; cannot locate the backup folder.")
                )
            backup_path = Path(local) / "hdfviewer" / "hdf-association.json"
        self.backup_path = Path(backup_path)

    def load_backup(self):
        try:
            with self.backup_path.open(encoding="utf-8") as stream:
                record = json.load(stream)
        except FileNotFoundError:
            return None
        except (ValueError, UnicodeError) as error:
            raise ValueError(msg("Cannot read the association backup: {0}", error)) from error
        if (
            not isinstance(record, dict)
            or record.get("version") != 1
            or record.get("extension") != EXTENSION
            or not isinstance(record.get("saved_at"), str)
            or not isinstance(record.get("association"), dict)
            or set(record["association"]) != {"prog_id", "name", "executable", "command"}
            or not all(isinstance(value, str) for value in record["association"].values())
        ):
            raise ValueError(msg("The association backup has an unsupported or invalid format."))
        return record

    def backup(self, *, replace=False):
        existing = self.load_backup()
        if existing is not None and not replace:
            return existing
        association = current_association()
        if association.prog_id.casefold() == PROG_ID.casefold():
            raise ValueError(
                msg("hdfviewer is already the default; there is no previous app to back up.")
            )
        record = {
            "version": 1,
            "extension": EXTENSION,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "association": asdict(association),
        }
        self.backup_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        if not replace:
            # Exclusive creation prevents another instance from overwriting the first backup.
            with self.backup_path.open("x", encoding="utf-8") as stream:
                stream.write(payload)
        else:
            descriptor, temporary = tempfile.mkstemp(dir=self.backup_path.parent, suffix=".tmp")
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    stream.write(payload)
                os.replace(temporary, self.backup_path)
            finally:
                Path(temporary).unlink(missing_ok=True)
        return record

    def set_hdfviewer(self):
        _require_windows()
        self.backup()  # Persist the original before registration or opening Settings.
        register_application()
        os.startfile(SETTINGS_URI + "?registeredAppUser=" + APP_NAME)

    def restore(self):
        _require_windows()
        record = self.load_backup()
        if record is None:
            raise ValueError(msg("No association backup is available."))
        previous = Association(**record["association"])
        if not previous.prog_id:
            raise ValueError(
                msg(
                    "The backup records no default application. Windows Settings cannot reliably restore an unassigned state. Choose an application for .hdf manually."
                )
            )
        # Never execute a command taken from the backup, or write its ProgID to UserChoice.
        os.startfile(SETTINGS_URI)
        return previous
