import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from test_file_association import ORIGINAL, VIEWER

from association_window import AssociationWindow
from file_association import AssociationManager


class AssociationWindowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.manager = AssociationManager(Path(self.directory.name) / "backup.json")
        self.query = patch("association_window.current_association", return_value=ORIGINAL)
        self.query_mock = self.query.start()
        self.addCleanup(self.query.stop)
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.dialog = AssociationWindow(self.root, self.manager)
        self.dialog.window.withdraw()

    def save_original(self):
        with patch("file_association.current_association", return_value=ORIGINAL):
            self.manager.backup()
        self.dialog.refresh()

    def test_initial_state_and_real_tk_backup_action(self):
        self.assertEqual(str(self.dialog.restore_button["state"]), "disabled")
        self.assertIn(ORIGINAL.name, self.dialog.current_text.get())
        with patch("file_association.current_association", return_value=ORIGINAL):
            self.dialog.backup_button.invoke()
        self.assertIn(ORIGINAL.executable, self.dialog.backup_text.get())
        self.assertEqual(str(self.dialog.restore_button["state"]), "normal")

    def test_cancel_backup_replacement_preserves_file(self):
        self.save_original()
        before = self.manager.backup_path.read_bytes()
        with patch("association_window.messagebox.askyesno", return_value=False):
            self.dialog.backup_button.invoke()
        self.assertEqual(before, self.manager.backup_path.read_bytes())

    def test_set_cancelled_in_settings_never_reports_success(self):
        with (
            patch.object(self.manager, "set_hdfviewer"),
            patch("association_window.registered_association", return_value=VIEWER),
        ):
            self.dialog.set_button.invoke()
        self.assertIn("Change not confirmed", self.dialog.status.get())
        self.dialog.refresh_button.invoke()
        self.assertIn("Change not confirmed", self.dialog.status.get())
        self.query_mock.return_value = VIEWER
        self.dialog.refresh_button.invoke()
        self.assertIn("Verified", self.dialog.status.get())

    def test_restore_checks_exact_saved_handler_and_keeps_backup(self):
        self.save_original()
        self.query_mock.return_value = VIEWER
        before = self.manager.backup_path.read_bytes()
        with (
            patch("association_window.messagebox.showinfo") as info,
            patch("file_association.os.startfile") as start,
        ):
            self.dialog.restore_button.invoke()
        start.assert_called_once()
        self.assertIn(ORIGINAL.executable, info.call_args.args[1])
        self.assertIn("Change not confirmed", self.dialog.status.get())
        self.query_mock.return_value = ORIGINAL
        self.dialog.refresh_button.invoke()
        self.assertIn("Verified", self.dialog.status.get())
        self.assertEqual(before, self.manager.backup_path.read_bytes())

    def test_failed_registration_reports_error_and_preserves_backup(self):
        self.save_original()
        before = self.manager.backup_path.read_bytes()
        with (
            patch.object(self.manager, "set_hdfviewer", side_effect=OSError("access denied")),
            patch("association_window.messagebox.showerror") as error,
        ):
            self.dialog.set_button.invoke()
        error.assert_called_once()
        self.assertIn("access denied", self.dialog.status.get())
        self.assertEqual(before, self.manager.backup_path.read_bytes())

    def test_corrupt_backup_disables_writes_until_repaired(self):
        self.manager.backup_path.write_text("broken", encoding="utf-8")
        self.dialog.refresh_button.invoke()
        self.assertEqual(str(self.dialog.set_button["state"]), "disabled")
        self.assertEqual(str(self.dialog.restore_button["state"]), "disabled")
        self.assertIn("Cannot read", self.dialog.status.get())

    def test_close_destroys_dialog_only(self):
        self.dialog.close()
        self.assertFalse(self.dialog.window.winfo_exists())
        self.assertTrue(self.root.winfo_exists())


if __name__ == "__main__":
    unittest.main()
