import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py

from repair_window import RepairWindow


class RepairWindowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.source = Path(self.directory.name) / "generated.h5"
        self.target = Path(self.directory.name) / "rebuilt.h5"
        with h5py.File(self.source, "w") as hdf:
            hdf.create_dataset("keep/data", data=[1, 2, 3])
            hdf.create_dataset("Iteration/data", data=[4, 5])
        self.root = tk.Tk()
        self.root.withdraw()
        self.repair = RepairWindow(self.root, initial_source=str(self.source))
        self.repair.window.withdraw()

    def tearDown(self):
        if self.repair.window.winfo_exists():
            if self.repair._busy:
                self.repair._cancel_task()
                self._wait()
            self.repair.close()
        self.root.update_idletasks()
        self.root.destroy()
        self.directory.cleanup()

    def _wait(self):
        deadline = time.monotonic() + 10
        while self.repair._busy and time.monotonic() < deadline:
            self.root.update()
            time.sleep(0.01)
        self.assertFalse(self.repair._busy, "Repair worker did not finish")

    def _scan(self):
        self.repair.scan_button.invoke()
        self._wait()
        self.assertIsNotNone(self.repair._scan)
        self.assertEqual(str(self.repair.rebuild_button["state"]), "normal")

    def test_scan_confirm_rebuild_and_open_result(self):
        self._scan()
        self.repair.exclusions.insert("1.0", "/Iteration")
        with (
            patch("repair_window.messagebox.askyesno", return_value=True) as confirm,
            patch("repair_window.filedialog.asksaveasfilename", return_value=str(self.target)),
            patch("repair_window.messagebox.showinfo"),
            patch("repair_window.messagebox.showerror") as error,
        ):
            self.repair.rebuild_button.invoke()
            self._wait()
        error.assert_not_called()
        confirm.assert_called_once()
        self.assertEqual(confirm.call_args.kwargs["default"], "no")
        self.assertIn("/Iteration", confirm.call_args.args[1])
        self.assertTrue(self.target.exists())
        self.assertTrue(Path(str(self.target) + ".repair.json").exists())
        with h5py.File(self.target, "r") as hdf:
            self.assertEqual(list(hdf), ["keep"])
        opened = []
        self.repair._on_open = opened.append
        self.repair.open_button.invoke()
        self.assertEqual(opened, [str(self.target.resolve())])

    def test_cancel_confirmation_never_starts_rebuild(self):
        self._scan()
        with (
            patch("repair_window.messagebox.askyesno", return_value=False),
            patch("repair_window.filedialog.asksaveasfilename") as picker,
        ):
            self.repair.rebuild_button.invoke()
        picker.assert_not_called()
        self.assertFalse(self.repair._busy)
        self.assertFalse(self.target.exists())

    def test_changed_source_entry_requires_new_scan(self):
        self._scan()
        self.repair.source.set(str(self.target))
        with patch("repair_window.messagebox.showerror") as error:
            self.repair.rebuild_button.invoke()
        error.assert_called_once()
        self.assertFalse(self.repair._busy)

    def test_broken_source_reports_scan_error_and_disables_rebuild(self):
        self.source.write_bytes(b"not an HDF5 file")
        with patch("repair_window.messagebox.showerror") as error:
            self.repair.scan_button.invoke()
            self._wait()
        error.assert_called_once()
        self.assertEqual(str(self.repair.rebuild_button["state"]), "disabled")


if __name__ == "__main__":
    unittest.main()
