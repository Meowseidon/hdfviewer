"""Copy Relative Path puts plain object paths on the system clipboard."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from tk_support import HiddenTkTestCase

from app import App


class _FakeSystemClipboard:
    def __init__(self):
        self.text = None

    def set_payload(self, payload, widget=None):
        self.text = payload
        return True

    def get_payload(self, widget=None):
        return self.text

    def set_text(self, text, widget=None):
        self.text = text
        return True


class CopyRelativePathTests(HiddenTkTestCase):
    def setUp(self):
        super().setUp()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.path = root / "source.h5"
        with h5py.File(self.path, "w") as hdf:
            hdf.create_group("folder/nested")
            hdf.create_dataset("folder/nested/matrix", data=np.arange(6).reshape(2, 3))
            hdf.create_dataset("top", data=[1, 2, 3])

        errors = patch("app.messagebox.showerror")
        self.errors = errors.start()
        self.addCleanup(errors.stop)

        self.spool = root / "spool"
        self.spool.mkdir()
        self.addCleanup(shutil.rmtree, self.spool, True)
        spool_patch = patch("clipboard_transport.spool_directory", return_value=self.spool)
        spool_patch.start()
        self.addCleanup(spool_patch.stop)

        self.clipboard = _FakeSystemClipboard()
        for method in ("get_payload", "set_payload", "set_text"):
            patched = patch(
                f"app.system_clipboard.{method}", side_effect=getattr(self.clipboard, method)
            )
            patched.start()
            self.addCleanup(patched.stop)

        self.app = App()
        self.addCleanup(self.close_app)
        self.app._open_file(str(self.path))
        self.assertFalse(self.errors.called, self.errors.call_args_list)

    def close_app(self):
        if self.app.root.winfo_exists():
            self.app._cancel_background_tasks()
            for callback in self.app.root.tk.call("after", "info"):
                self.app.root.tk.call("after", "cancel", callback)
            self.app.hdf.close()
            self.app.root.destroy()

    @property
    def tree(self):
        return self.app.tree_panel

    def copy_path(self, path):
        self.assertTrue(self.tree.select_path(path, notify=False))
        self.tree._copy_path_selected()

    def test_copies_dataset_relative_path(self):
        self.copy_path("folder/nested/matrix")
        self.assertEqual(self.clipboard.text, "folder/nested/matrix")
        self.assertIn("folder/nested/matrix", self.app.status_label.cget("text"))

    def test_copies_group_relative_path(self):
        self.copy_path("folder")
        self.assertEqual(self.clipboard.text, "folder")

    def test_path_menu_replaces_copied_hdf_object_with_plain_text(self):
        self.assertTrue(self.tree.select_path("top", notify=False))
        self.tree._copy_selected()
        self.assertTrue(self.app._has_clipboard())
        self.tree._context_menu.invoke(self.tree._copy_path_index)
        self.assertEqual(self.clipboard.text, "top")
        self.assertFalse(self.app._has_clipboard())

    def test_reports_failure(self):
        self.assertTrue(self.tree.select_path("top", notify=False))
        with patch("app.system_clipboard.set_text", return_value=False):
            self.tree._copy_path_selected()
        self.assertIn("Could not copy", self.app.status_label.cget("text"))


if __name__ == "__main__":
    unittest.main()
