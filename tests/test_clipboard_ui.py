import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
from tk_support import HiddenTkTestCase

import clipboard_transport
from app import App
from search import DATA_SEARCH


class _FakeSystemClipboard:
    def __init__(self):
        self.text = None

    def set_payload(self, payload, widget=None):
        self.text = payload
        return True

    def get_payload(self, widget=None):
        return self.text


class ClipboardUiTests(HiddenTkTestCase):
    """Exercise the Copy/Paste menu and shortcuts against two real files."""

    def setUp(self):
        super().setUp()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.source_path = root / "source.h5"
        self.target_path = root / "target.h5"
        with h5py.File(self.source_path, "w") as hdf:
            group = hdf.create_group("folder")
            group.attrs["label"] = "from-source"
            group.create_dataset("matrix", data=np.arange(6).reshape(2, 3))
        with h5py.File(self.target_path, "w") as hdf:
            hdf.create_group("dest")
            hdf.create_dataset("dest/keep", data=[1, 2, 3])
            hdf.create_dataset("dest/other", data=[7, 8, 9])

        self.errors = patch("app.messagebox.showerror").start()
        self.addCleanup(self.errors.stop)
        self.infos = patch("app.messagebox.showinfo").start()
        self.addCleanup(self.infos.stop)

        self.spool = root / "spool"
        self.spool.mkdir()
        self.addCleanup(shutil.rmtree, self.spool, True)
        spool_patch = patch("clipboard_transport.spool_directory", return_value=self.spool)
        spool_patch.start()
        self.addCleanup(spool_patch.stop)

        self.system_clipboard = _FakeSystemClipboard()
        clipboard_get = patch(
            "app.system_clipboard.get_payload", side_effect=self.system_clipboard.get_payload
        )
        clipboard_get.start()
        self.addCleanup(clipboard_get.stop)
        clipboard_set = patch(
            "app.system_clipboard.set_payload", side_effect=self.system_clipboard.set_payload
        )
        clipboard_set.start()
        self.addCleanup(clipboard_set.stop)

        self.app = App()
        self.addCleanup(self.close_app)
        self.app._open_file(str(self.source_path))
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

    def copy(self, path):
        self.assertTrue(self.tree.select_path(path, notify=False))
        self.tree._copy_selected()
        self.assertIsNotNone(self.app._clipboard)

    def paste(self):
        self.tree._paste_selected()

    def test_copy_group_open_other_file_and_paste_then_save(self):
        self.copy("folder")
        source_clipboard = self.app._clipboard

        self.app._open_file(str(self.target_path))

        self.assertIs(self.app._clipboard, source_clipboard)
        self.assertTrue(self.tree.select_path("dest", notify=False))
        self.paste()

        self.assertTrue(self.app.state.any_dirty())
        self.assertNotIn("dest/folder", self.app.hdf._file)
        self.assertTrue(self.tree.select_path("dest/folder", notify=False))
        self.assertIn("Pasted /dest/folder", self.app.status_label.cget("text"))

        self.app._save()

        self.assertFalse(self.app.state.any_dirty())
        with h5py.File(self.target_path, "r") as hdf:
            np.testing.assert_array_equal(hdf["dest/folder/matrix"][:], np.arange(6).reshape(2, 3))
            self.assertEqual(hdf["dest/folder"].attrs["label"], "from-source")
        with h5py.File(self.source_path, "r") as hdf:
            self.assertIn("folder", hdf)

    def test_copy_group_includes_unsaved_table_edits_in_shared_file(self):
        self.app._on_dataset_selected("folder/matrix")
        self.app.table_panel._sheet.set_data((0, 1), data=99, undo=True, emit_event=True)
        self.copy("folder")

        # Exercise the shared-file representation, not the publisher's memory.
        self.app._clipboard = None
        self.app._clipboard_token = None
        with patch("app.messagebox.askyesnocancel", return_value=False):
            self.app._open_file(str(self.target_path))
        self.assertTrue(self.tree.select_path("dest", notify=False))
        self.paste()
        self.app._save()

        with h5py.File(self.target_path, "r") as hdf:
            self.assertEqual(hdf["dest/folder/matrix"][0, 1], 99)
        with h5py.File(self.source_path, "r") as hdf:
            self.assertEqual(hdf["folder/matrix"][0, 1], 1)

    def test_pasting_a_dataset_selects_and_shows_it(self):
        self.copy("folder/matrix")
        self.app._open_file(str(self.target_path))
        self.assertTrue(self.tree.select_path("dest", notify=False))

        self.paste()

        self.assertEqual(self.app.table_panel.current_dataset, "dest/matrix")
        self.assertEqual(
            self.app.table_panel._sheet.get_sheet_data(), np.arange(6).reshape(2, 3).tolist()
        )
        self.app._save()
        with h5py.File(self.target_path, "r") as hdf:
            np.testing.assert_array_equal(hdf["dest/matrix"][:], np.arange(6).reshape(2, 3))

    def test_paste_without_selection_targets_the_root_group(self):
        self.copy("folder/matrix")
        self.app._open_file(str(self.target_path))
        self.app.tree_panel.tree.selection_set(())

        self.paste()

        self.assertTrue(self.tree.select_path("matrix", notify=False))
        self.app._save()
        with h5py.File(self.target_path, "r") as hdf:
            self.assertIn("matrix", hdf)

    def test_paste_after_another_window_copied(self):
        self.copy("folder")
        self.assertTrue(clipboard_transport.is_token(self.system_clipboard.text))

        # Simulate a different viewer process: only the system clipboard remains.
        self.app._clipboard = None
        self.app._clipboard_token = None
        self.app._open_file(str(self.target_path))
        self.assertTrue(self.tree.select_path("dest", notify=False))

        self.paste()

        self.assertTrue(self.app.state.any_dirty())
        self.assertTrue(self.tree.select_path("dest/folder", notify=False))
        self.app._save()
        with h5py.File(self.target_path, "r") as hdf:
            np.testing.assert_array_equal(hdf["dest/folder/matrix"][:], np.arange(6).reshape(2, 3))
            self.assertEqual(hdf["dest/folder"].attrs["label"], "from-source")

    def test_copy_still_pastes_in_this_window_when_sharing_fails(self):
        with patch("clipboard_transport.publish", side_effect=OSError("disk full")):
            self.copy("folder")

        self.assertIn("this window only", self.app.status_label.cget("text"))
        self.assertTrue(self.app._has_clipboard())

        self.app._open_file(str(self.target_path))
        self.assertTrue(self.tree.select_path("dest", notify=False))
        self.paste()

        self.assertTrue(self.app.state.any_dirty())
        self.assertTrue(self.tree.select_path("dest/folder", notify=False))

    def test_failed_second_copy_uses_new_local_data_despite_old_system_token(self):
        self.copy("folder")
        old_token = self.system_clipboard.text
        with patch("app.system_clipboard.set_payload", return_value=False):
            self.copy("folder/matrix")

        self.assertEqual(self.system_clipboard.text, old_token)
        self.assertIn("this window only", self.app.status_label.cget("text"))
        self.app._open_file(str(self.target_path))
        self.assertTrue(self.tree.select_path("dest", notify=False))
        self.paste()
        self.app._save()

        with h5py.File(self.target_path, "r") as hdf:
            self.assertIn("dest/matrix", hdf)
            self.assertNotIn("dest/folder", hdf)

    def test_other_clipboard_content_clears_the_hdf_copy(self):
        self.copy("folder")
        self.system_clipboard.text = "plain text"

        self.assertFalse(self.app._has_clipboard())
        self.paste()

        self.assertIn("Clipboard is empty", self.app.status_label.cget("text"))
        self.assertIsNone(self.app._clipboard)

    def test_expired_cross_window_clipboard_reports_an_error(self):
        self.copy("folder")
        spool_path = clipboard_transport.token_path(self.system_clipboard.text)
        self.assertIsNotNone(spool_path)
        Path(spool_path).unlink()
        self.app._clipboard = None
        self.app._clipboard_token = None

        self.paste()

        self.errors.assert_called_once()
        self.assertIn("no longer available", self.errors.call_args.args[1])

    def test_paste_without_a_copy_reports_an_empty_clipboard(self):
        self.app._open_file(str(self.target_path))
        self.assertTrue(self.tree.select_path("dest", notify=False))

        self.paste()

        self.assertIn("Clipboard is empty", self.app.status_label.cget("text"))
        self.assertFalse(self.app.state.any_dirty())

    def test_paste_conflict_keeps_the_existing_object(self):
        self.copy("folder")
        self.app._open_file(str(self.target_path))
        self.assertTrue(self.tree.select_path("dest", notify=False))
        self.paste()
        self.errors.reset_mock()
        self.assertTrue(self.tree.select_path("dest", notify=False))

        self.paste()

        self.errors.assert_called_once()
        self.assertIn("already exists", self.errors.call_args.args[1])
        self.assertEqual(
            [child["path"] for child in self.app.hdf.get_children("dest")],
            ["dest/folder", "dest/keep", "dest/other"],
        )

    def test_paste_waits_for_background_work(self):
        self.copy("folder")
        self.app._open_file(str(self.target_path))
        self.assertTrue(self.tree.select_path("dest", notify=False))
        self.app._search_active = SimpleNamespace(cancel_event=threading.Event())

        self.paste()

        self.infos.assert_called_once()
        self.assertFalse(self.app.state.any_dirty())
        self.assertEqual(
            [child["path"] for child in self.app.hdf.get_children("dest")],
            ["dest/keep", "dest/other"],
        )

    def test_context_menu_copy_and_paste_items_are_wired(self):
        menu = self.tree._context_menu
        self.assertTrue(self.tree.select_path("folder", notify=False))
        menu.invoke(menu.index("Copy"))
        self.assertIsNotNone(self.app._clipboard)

        self.app._open_file(str(self.target_path))
        self.assertTrue(self.tree.select_path("dest", notify=False))
        menu.invoke(menu.index("Paste"))

        self.assertTrue(self.app.state.any_dirty())
        self.assertTrue(self.tree.select_path("dest/folder", notify=False))

    def test_data_search_reads_a_pasted_dataset_before_save(self):
        self.copy("folder/matrix")
        self.app._open_file(str(self.target_path))
        self.assertTrue(self.tree.select_path("dest", notify=False))
        self.paste()

        self.app._show_find()
        self.app._start_find_search("5", DATA_SEARCH)
        deadline = time.monotonic() + 10
        while self.app._has_background_task() and time.monotonic() < deadline:
            self.app.root.update()
            time.sleep(0.005)

        self.assertFalse(self.app._has_background_task())
        results = list(self.app._find_window._results.values())
        self.assertEqual([result.location for result in results], ["/dest/matrix [1, 2]"])

    def test_blank_area_menu_targets_the_root(self):
        self.app._open_file(str(self.target_path))
        menu = self.tree._context_menu
        with (
            patch.object(self.tree.tree, "identify_row", return_value=""),
            patch.object(menu, "tk_popup"),
        ):
            self.tree._show_context_menu(SimpleNamespace(y=0, x_root=0, y_root=0))

        self.assertEqual(str(menu.entrycget(menu.index("Copy"), "state")), "disabled")
        self.assertEqual(str(menu.entrycget(menu.index("Rename..."), "state")), "disabled")
        self.assertEqual(str(menu.entrycget(menu.index("Delete..."), "state")), "disabled")
        self.assertEqual(str(menu.entrycget(menu.index("New Group..."), "state")), "normal")
        self.assertEqual(self.tree.tree.selection(), ())

        with patch("app.simpledialog.askstring", return_value="root_group"):
            self.tree._new_group_selected()
        self.assertTrue(self.tree.select_path("root_group", notify=False))

    def test_can_paste_tracks_the_clipboard(self):
        self.assertFalse(self.tree._can_paste())
        self.copy("folder")
        self.assertTrue(self.tree._can_paste())

    def wait_for_search(self):
        deadline = time.monotonic() + 10
        while self.app._has_background_task() and time.monotonic() < deadline:
            self.app.root.update()
            time.sleep(0.005)
        self.assertFalse(self.app._has_background_task(), "Search did not complete")

    def test_new_group_through_the_context_menu(self):
        self.app._open_file(str(self.target_path))
        self.assertTrue(self.tree.select_path("dest", notify=False))
        menu = self.tree._context_menu

        with patch("app.simpledialog.askstring", return_value="created") as ask:
            menu.invoke(menu.index("New Group..."))

        ask.assert_called_once()
        self.assertTrue(self.app.state.any_dirty())
        self.assertNotIn("dest/created", self.app.hdf._file)
        self.assertTrue(self.tree.select_path("dest/created", notify=False))

        self.app._save()

        with h5py.File(self.target_path, "r") as hdf:
            self.assertIn("dest/created", hdf)

    def test_new_group_without_a_selection_targets_the_root(self):
        self.app._open_file(str(self.target_path))
        self.tree.tree.selection_set(())

        with patch("app.simpledialog.askstring", return_value="root_group"):
            self.tree._new_group_selected()

        self.assertTrue(self.tree.select_path("root_group", notify=False))

    def test_rename_current_dataset_keeps_edits_and_table(self):
        self.app._open_file(str(self.target_path))
        self.app._on_dataset_selected("dest/keep")
        self.app.table_panel._sheet.set_data((0, 0), data=9, undo=True, emit_event=True)
        self.assertTrue(self.tree.select_path("dest/keep", notify=False))
        menu = self.tree._context_menu

        with patch("app.simpledialog.askstring", return_value="renamed"):
            menu.invoke(menu.index("Rename..."))

        self.assertEqual(self.app.table_panel.current_dataset, "dest/renamed")
        np.testing.assert_array_equal(self.app.table_panel._sheet.get_sheet_data(), [[9], [2], [3]])
        self.assertIn("Renamed /dest/keep", self.app.status_label.cget("text"))

        self.app._save()

        with h5py.File(self.target_path, "r") as hdf:
            self.assertNotIn("dest/keep", hdf)
            self.assertEqual(hdf["dest/renamed"][0], 9)

    def test_rename_group_moves_the_current_dataset(self):
        self.app._open_file(str(self.target_path))
        self.app._on_dataset_selected("dest/keep")
        self.assertTrue(self.tree.select_path("dest", notify=False))

        with patch("app.simpledialog.askstring", return_value="folder"):
            self.tree._context_menu.invoke(self.tree._context_menu.index("Rename..."))

        self.assertEqual(self.app.table_panel.current_dataset, "folder/keep")
        np.testing.assert_array_equal(self.app.table_panel._sheet.get_sheet_data(), [[1], [2], [3]])

        self.app._save()

        with h5py.File(self.target_path, "r") as hdf:
            self.assertNotIn("dest", hdf)
            self.assertIn("folder/keep", hdf)

    def test_new_group_and_rename_wait_for_background_work(self):
        self.app._open_file(str(self.target_path))
        self.assertTrue(self.tree.select_path("dest", notify=False))
        self.app._search_active = SimpleNamespace(cancel_event=threading.Event())
        self.infos.reset_mock()

        with patch("app.simpledialog.askstring") as ask:
            self.tree._new_group_selected()
            self.tree._rename_selected()

        ask.assert_not_called()
        self.assertEqual(self.infos.call_count, 2)
        self.assertFalse(self.app.state.any_dirty())

    def test_new_group_rejects_an_invalid_name(self):
        self.app._open_file(str(self.target_path))
        self.assertTrue(self.tree.select_path("dest", notify=False))

        with patch("app.simpledialog.askstring", return_value="bad/name"):
            self.tree._context_menu.invoke(self.tree._context_menu.index("New Group..."))

        self.errors.assert_called_once()
        self.assertIn("cannot contain", self.errors.call_args.args[1])
        self.assertFalse(self.app.state.any_dirty())

    def test_data_search_follows_an_unsaved_rename(self):
        self.app._open_file(str(self.target_path))
        self.app._on_dataset_selected("dest/other")
        self.assertTrue(self.tree.select_path("dest/keep", notify=False))

        with patch("app.simpledialog.askstring", return_value="renamed"):
            self.tree._context_menu.invoke(self.tree._context_menu.index("Rename..."))

        self.app._show_find()
        self.app._start_find_search("3", DATA_SEARCH)
        self.wait_for_search()

        results = list(self.app._find_window._results.values())
        self.assertEqual([result.location for result in results], ["/dest/renamed [2]"])


if __name__ == "__main__":
    unittest.main()
