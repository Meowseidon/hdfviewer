import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from file_association import (
    APP_NAME,
    CAPABILITIES,
    PROG_ID,
    SETTINGS_URI,
    Association,
    AssociationManager,
    _query_string,
    current_association,
    launch_command,
    register_application,
)

ORIGINAL = Association(
    r"Applications\HDFView.exe",
    "HDFView",
    r"C:\Program Files\HDFView\HDFView.exe",
    r'"C:\Program Files\HDFView\HDFView.exe" "%1"',
)
VIEWER = Association(PROG_ID, APP_NAME, r"C:\Apps\hdfviewer.exe", '"hdfviewer.exe" "%1"')


class AssociationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "settings" / "backup.json"
        self.manager = AssociationManager(self.path)

    def save_original(self):
        with patch("file_association.current_association", return_value=ORIGINAL):
            return self.manager.backup()

    def test_backup_round_trip_and_repeated_set_preserve_original_bytes(self):
        self.save_original()
        before = self.path.read_bytes()
        with (
            patch("file_association.current_association", return_value=VIEWER),
            patch("file_association.register_application") as register,
            patch("file_association.os.startfile") as start,
        ):
            self.manager.set_hdfviewer()
            self.manager.set_hdfviewer()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(Association(**self.manager.load_backup()["association"]), ORIGINAL)
        self.assertEqual(register.call_count, 2)
        start.assert_called_with(SETTINGS_URI + "?registeredAppUser=hdfviewer")

    def test_first_set_writes_backup_before_registration(self):
        def register():
            self.assertEqual(Association(**self.manager.load_backup()["association"]), ORIGINAL)

        with (
            patch("file_association.current_association", return_value=ORIGINAL),
            patch("file_association.register_application", side_effect=register),
            patch("file_association.os.startfile"),
        ):
            self.manager.set_hdfviewer()

    def test_failed_backup_blocks_registration_and_settings(self):
        with (
            patch.object(self.manager, "backup", side_effect=PermissionError("read-only")),
            patch("file_association.register_application") as register,
            patch("file_association.os.startfile") as start,
        ):
            with self.assertRaises(PermissionError):
                self.manager.set_hdfviewer()
        register.assert_not_called()
        start.assert_not_called()

    def test_broken_backup_blocks_set_without_overwrite(self):
        self.path.parent.mkdir()
        self.path.write_text('{"version": 999}', encoding="utf-8")
        before = self.path.read_bytes()
        with (
            patch("file_association.register_application") as register,
            patch("file_association.os.startfile") as start,
        ):
            with self.assertRaises(ValueError):
                self.manager.set_hdfviewer()
        self.assertEqual(before, self.path.read_bytes())
        register.assert_not_called()
        start.assert_not_called()

    def test_explicit_replacement_and_no_backup_of_viewer(self):
        self.save_original()
        second = Association("Other.App", "Other", "other.exe", '"other.exe" "%1"')
        with patch("file_association.current_association", return_value=second):
            self.manager.backup(replace=True)
        self.assertEqual(Association(**self.manager.load_backup()["association"]), second)
        before = self.path.read_bytes()
        with patch("file_association.current_association", return_value=VIEWER):
            with self.assertRaises(ValueError):
                self.manager.backup(replace=True)
        self.assertEqual(before, self.path.read_bytes())

    def test_restore_only_opens_settings_and_never_executes_saved_command(self):
        self.save_original()
        before = self.path.read_bytes()
        with (
            patch("file_association.os.startfile") as start,
            patch("file_association.register_application") as register,
        ):
            self.assertEqual(self.manager.restore(), ORIGINAL)
        start.assert_called_once_with(SETTINGS_URI)
        register.assert_not_called()
        self.assertEqual(before, self.path.read_bytes())

    def test_no_default_is_recorded_but_restore_is_explicitly_unsupported(self):
        with patch(
            "file_association.current_association", return_value=Association("", "", "", "")
        ):
            self.manager.backup()
        with patch("file_association.os.startfile") as start:
            with self.assertRaisesRegex(ValueError, "unassigned"):
                self.manager.restore()
        start.assert_not_called()

    def test_missing_backup_does_not_open_settings(self):
        with patch("file_association.os.startfile") as start:
            with self.assertRaisesRegex(ValueError, "No association backup"):
                self.manager.restore()
        start.assert_not_called()

    def test_query_change_is_rejected(self):
        with patch("file_association._query_string", side_effect=["A", "name", "exe", "cmd", "B"]):
            with self.assertRaisesRegex(OSError, "changed"):
                current_association()

    @unittest.skipUnless(sys.platform == "win32", "Windows association query")
    def test_unregistered_extension_does_not_resolve_to_openwith_placeholder(self):
        self.assertEqual(_query_string(20, ".hdfviewer-association-test-6d8f3c29"), "")

    def test_frozen_and_source_commands_quote_paths_and_placeholder(self):
        with (
            patch.object(sys, "frozen", True, create=True),
            patch.object(sys, "executable", r"C:\App Folder\中文\hdfviewer.exe"),
        ):
            self.assertEqual(launch_command(), '"C:\\App Folder\\中文\\hdfviewer.exe" "%1"')
        with (
            patch.object(sys, "frozen", False, create=True),
            patch.object(sys, "executable", r"C:\App Folder\.venv\Scripts\python.exe"),
            patch("file_association.__file__", r"C:\App Folder\中文\file_association.py"),
            patch(
                "file_association.build_launcher",
                return_value=Path(r"C:\App Folder\中文\build\association\hdfviewer.exe"),
            ) as build,
        ):
            self.assertEqual(
                launch_command(),
                '"C:\\App Folder\\中文\\build\\association\\hdfviewer.exe" "%1"',
            )
            self.assertEqual(
                build.call_args.args[0], Path(r"C:\App Folder\.venv\Scripts\pythonw.exe")
            )
            self.assertEqual(build.call_args.args[1], Path(r"C:\App Folder\中文\main.py"))

    def test_executable_selection_matches_own_progid_but_python_never_does(self):
        selected = Association(
            r"Applications\hdfviewer.exe", "hdfviewer", VIEWER.executable, VIEWER.command
        )
        self.assertTrue(selected.matches(VIEWER))
        python = Association(
            r"Applications\pythonw.exe", "Python", VIEWER.executable, VIEWER.command
        )
        self.assertFalse(python.matches(VIEWER))

    def test_registration_is_user_only_and_never_writes_default_or_userchoice(self):
        registry = MagicMock(HKEY_CURRENT_USER=1, KEY_SET_VALUE=2, REG_SZ=1)
        registry.CreateKeyEx.side_effect = lambda root, path, *args: MagicMock(
            __enter__=lambda obj: path, __exit__=lambda *args: None
        )
        with (
            patch.dict(sys.modules, winreg=registry),
            patch("file_association.launch_command", return_value='"viewer.exe" "%1"'),
            patch(
                "file_association.ctypes.WinDLL",
                return_value=SimpleNamespace(SHChangeNotify=MagicMock()),
            ),
        ):
            register_application()
        written = {
            (call.args[0], call.args[1]): call.args[4]
            for call in registry.SetValueEx.call_args_list
        }
        self.assertEqual(written[(CAPABILITIES + r"\FileAssociations", ".hdf")], PROG_ID)
        for key in (
            (rf"Software\Classes\{PROG_ID}\DefaultIcon", ""),
            (rf"Software\Classes\{PROG_ID}\Application", "ApplicationIcon"),
            (r"Software\Classes\Applications\hdfviewer.exe\DefaultIcon", ""),
            (CAPABILITIES, "ApplicationIcon"),
        ):
            self.assertEqual(written[key], '"viewer.exe",0')
        self.assertEqual(written[(r"Software\RegisteredApplications", APP_NAME)], CAPABILITIES)
        self.assertEqual(
            written[(rf"Software\Classes\{PROG_ID}\shell\open\command", "")], '"viewer.exe" "%1"'
        )
        self.assertEqual(
            written[(r"Software\Classes\Applications\hdfviewer.exe\shell\open\command", "")],
            '"viewer.exe" "%1"',
        )
        self.assertFalse(any("pythonw.exe" in path.lower() for path, name in written))
        for call in registry.CreateKeyEx.call_args_list:
            self.assertEqual(call.args[0], registry.HKEY_CURRENT_USER)
            self.assertNotIn("UserChoice", call.args[1])
            self.assertNotIn(".h5", call.args[1])
            self.assertNotEqual(call.args[1], r"Software\Classes\.hdf")
        registry.DeleteKey.assert_not_called()

    def test_malformed_association_fields_rejected(self):
        self.save_original()
        record = self.manager.load_backup()
        record["association"]["command"] = ["untrusted"]
        self.path.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.manager.load_backup()


if __name__ == "__main__":
    unittest.main()
