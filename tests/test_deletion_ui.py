import tempfile
import threading
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from tk_support import HiddenTkTestCase

from app import App, _SearchJob
from edit_state import EditState
from hdf_io import HdfManager
from search import DATA_SEARCH, DatasetMeta
from table_panel import TablePanel
from tree_panel import TreePanel


class DeletionUiTests(HiddenTkTestCase):
    """Exercise real Tk/tksheet bindings against generated HDF5 fixtures."""

    def setUp(self):
        super().setUp()
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "generated.h5"
        with h5py.File(self.path, "w") as hdf:
            hdf.create_dataset("group/matrix", data=np.arange(12).reshape(3, 4))
            hdf.create_dataset("group/volume", data=np.arange(24).reshape(2, 3, 4))
            hdf.create_dataset("group-other", data=[1, 2, 3])

        self.app = App.__new__(App)
        self.app.root = tk.Tk()
        self.app.hdf = HdfManager()
        self.app.hdf.open(str(self.path))
        self.app.state = EditState()
        self.app.state.open(str(self.path))
        self.app._search_active = None
        self.app._search_pending = None
        self.app._statistics_active = None
        self.app._find_window = None
        self.app._statistics_window = None
        self.app._current_ds_path = None
        # This minimal fixture exercises deletion and saving. Summary worker
        # lifecycle and refresh behavior are covered by AsyncHandoffTests.
        self.app._show_initial_summary = lambda: None
        self.app.status_label = tk.Label(self.app.root)
        self.app.tree_panel = TreePanel(
            self.app.root,
            on_dataset_select=self.app._on_dataset_selected,
            on_delete=self.app._delete_object,
        )
        self.app.table_panel = TablePanel(
            self.app.root,
            on_data_modified=self.app._on_data_modified,
            on_structure_modified=self.app._on_structure_modified,
        )
        self.app.tree_panel.load_hdf(self.app.hdf)
        self.app.table_panel.load_hdf(self.app.hdf)

    def tearDown(self):
        self.app.root.update_idletasks()
        for callback in self.app.root.tk.call("after", "info"):
            self.app.root.tk.call("after", "cancel", callback)
        self.app.hdf.close()
        self.app.root.destroy()
        self.directory.cleanup()

    def test_native_column_delete_survives_switch_save_and_reopen(self):
        panel = self.app.table_panel
        self.app._on_dataset_selected("group/matrix")
        panel._sheet.set_cell_data(0, 3, 99)
        panel._on_sheet_modified()
        # This is the same tksheet operation used by its column-header menu.
        panel._sheet.delete_columns([0, 2], emit_event=True)

        self.assertEqual(panel.current_info["shape"], (3, 2))
        self.assertEqual(panel._sheet.get_sheet_data(), [[1, 99], [5, 7], [9, 11]])
        self.assertTrue(self.app.state.any_dirty())
        self.app._on_dataset_selected("group-other")
        self.app._on_dataset_selected("group/matrix")
        self.app._save()
        self.app.hdf.close()
        with h5py.File(self.path, "r") as hdf:
            np.testing.assert_array_equal(hdf["group/matrix"][:], [[1, 99], [5, 7], [9, 11]])

    def test_multidimensional_column_delete_keeps_page_and_edits(self):
        panel = self.app.table_panel
        self.app._on_dataset_selected("group/volume")
        panel._dim_step(2, 2)
        panel._sheet.set_cell_data(0, 2, 99)
        panel._on_sheet_modified()
        panel._sheet.delete_columns([1], emit_event=True)

        self.assertEqual(panel.page_indices, (2,))
        self.assertEqual(panel.current_info["shape"], (2, 2, 4))
        expected = np.arange(24).reshape(2, 3, 4)
        expected[0, 2, 2] = 99
        np.testing.assert_array_equal(
            self.app.hdf.read_data("group/volume"), expected[:, [0, 2], :]
        )
        self.app._save()
        self.assertEqual(self.app.hdf._file["group/volume"].shape, (2, 2, 4))

    def test_delete_all_columns_saves_empty_second_dimension(self):
        self.app._on_dataset_selected("group/matrix")
        self.app.table_panel._sheet.delete_columns([0, 1, 2, 3], emit_event=True)
        self.app._save()
        self.assertEqual(self.app.hdf._file["group/matrix"].shape, (3, 0))

    def test_cancel_confirmation_keeps_current_dataset_and_edits(self):
        self.app._on_dataset_selected("group/matrix")
        self.app.table_panel._sheet.set_cell_data(0, 0, 99)
        self.app.table_panel._on_sheet_modified()
        with patch("app.messagebox.askyesno", return_value=False) as confirm:
            self.app._delete_object("group", "group")

        self.assertEqual(self.app.table_panel.current_dataset, "group/matrix")
        self.assertIn("group/matrix", self.app.hdf._file)
        self.assertEqual(self.app.hdf.deleted_paths, set())
        self.assertEqual(confirm.call_args.kwargs["default"], "no")
        self.assertIn("'/group'", confirm.call_args.args[1])
        self.assertIn("inside it", confirm.call_args.args[1])

    def test_tree_menu_confirmed_group_delete_clears_current_table_and_saves(self):
        self.app._on_dataset_selected("group/matrix")
        self.app.tree_panel.select_path("group", notify=False)
        with patch("app.messagebox.askyesno", return_value=True) as confirm:
            menu = self.app.tree_panel._context_menu
            menu.invoke(menu.index("Delete..."))

        confirm.assert_called_once()
        self.assertIsNone(self.app.table_panel.current_dataset)
        self.assertFalse(self.app.tree_panel.select_path("group"))
        self.assertTrue(self.app.state.any_dirty())
        self.assertIn("group", self.app.hdf._file)
        self.app._save()
        self.assertFalse(self.app.state.any_dirty())
        self.assertNotIn("group", self.app.hdf._file)
        self.assertIn("group-other", self.app.hdf._file)

    def test_deleting_other_dataset_preserves_current_unsaved_values(self):
        self.app._on_dataset_selected("group/matrix")
        self.app.table_panel._sheet.set_cell_data(0, 0, 99)
        self.app.table_panel._on_sheet_modified()
        with patch("app.messagebox.askyesno", return_value=True):
            self.app._delete_object("group/volume", "dataset")
        self.assertEqual(self.app.table_panel.current_dataset, "group/matrix")
        self.app._save()
        self.assertEqual(self.app.hdf._file["group/matrix"][0, 0], 99)
        self.assertNotIn("group/volume", self.app.hdf._file)

    def test_background_task_blocks_object_and_column_deletion(self):
        self.app._search_active = object()
        with patch("app.messagebox.showinfo"), patch("app.messagebox.askyesno") as confirm:
            self.app._delete_object("group", "group")
        confirm.assert_not_called()
        self.assertFalse(self.app.state.any_dirty())
        self.app._on_dataset_selected("group/matrix")
        self.app.table_panel.set_editing_blocked(True)
        self.app.table_panel._sheet.delete_columns([0], emit_event=True)
        self.assertEqual(
            self.app.table_panel._sheet.get_sheet_data(), np.arange(12).reshape(3, 4).tolist()
        )

    def test_data_search_ignores_staged_deletions(self):
        metadata = tuple(
            DatasetMeta.from_mapping(item) for item in self.app.hdf.iter_dataset_metadata()
        )
        job = _SearchJob(
            generation=1,
            file_generation=1,
            file_path=str(self.path),
            mode=DATA_SEARCH,
            query="0",
            objects=(),
            datasets=metadata,
            dirty_data={},
            cancel_event=threading.Event(),
            deleted_paths=frozenset({"group"}),
        )
        with patch("app.scan_datasets") as scan:
            self.app._search_queue = unittest.mock.Mock()
            self.app._run_search_worker(job)
        self.assertEqual([item.path for item in scan.call_args.args[1]], ["group-other"])

    def test_open_repair_closes_editor_before_reading_source(self):
        self.app._on_dataset_selected("group/matrix")
        self.app._file_generation = 1
        with (
            patch.object(self.app, "_cancel_background_tasks"),
            patch("app.RepairWindow") as dialog,
        ):
            self.app._show_repair()
        self.assertFalse(self.app.hdf.is_open)
        self.assertIsNone(self.app.table_panel.current_dataset)
        self.assertFalse(self.app.state.any_dirty())
        self.assertEqual(dialog.call_args.kwargs["initial_source"], str(self.path))

    def test_cancel_unsaved_changes_keeps_editor_open_instead_of_repairing(self):
        with (
            patch.object(self.app, "_check_dirty_before_action", return_value="cancel"),
            patch("app.RepairWindow") as dialog,
        ):
            self.app._show_repair()
        self.assertTrue(self.app.hdf.is_open)
        dialog.assert_not_called()


if __name__ == "__main__":
    unittest.main()
