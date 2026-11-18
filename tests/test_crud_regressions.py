from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from crud_support import CrudFixture

from search import DATA_SEARCH, NAME_SEARCH


class CrudRegressionTests(CrudFixture):
    """Persisted behavior for defects reported in the CRUD audit."""

    def test_switch_to_single_element_dataset_resizes_grid_immediately(self):
        with self.app.hdf._writable_file():
            self.app.hdf._file["group/CollisionOrder"] = np.array([1], dtype=np.int32)
        self.select("group/matrix")
        self.assertEqual(self.sheet.sheet_display_dimensions(), (3, 4))

        self.select("group/CollisionOrder")
        self.assertEqual(self.panel.current_info["shape"], (1,))
        self.assertEqual(self.sheet.sheet_display_dimensions(), (1, 1))
        self.assertEqual(self.sheet.row_index(), [0])
        self.assertEqual(self.sheet.headers(), [0])
        self.assertEqual(self.sheet.get_sheet_data(), [[1]])

        self.panel.clear()
        self.assertEqual(self.sheet.sheet_display_dimensions(), (0, 0))

    def test_update_page_then_next_preserves_other_pages(self):
        self.select("group/volume")
        self.edit(0, 0, "999")
        self.panel._dim_step(2, 1)
        self.save()
        expected = self.volume.copy()
        expected[0, 0, 0] = 999
        np.testing.assert_array_equal(self.persisted("group/volume"), expected)

    def test_update_page_then_search_jump_preserves_other_pages(self):
        self.select("group/volume")
        self.edit(0, 0, "999")
        self.assertTrue(self.panel.navigate_to_index("group/volume", (1, 2, 3)))
        self.save()
        expected = self.volume.copy()
        expected[0, 0, 0] = 999
        np.testing.assert_array_equal(self.persisted("group/volume"), expected)

    def test_insert_row_changes_persisted_shape(self):
        self.select("group/matrix")
        self.sheet.insert_rows([[90, 91, 92, 93]], idx=1, emit_event=True)
        self.save()
        expected = np.insert(self.matrix, 1, [90, 91, 92, 93], axis=0)
        np.testing.assert_array_equal(self.persisted("group/matrix"), expected)

    def test_insert_column_changes_persisted_shape(self):
        self.select("group/matrix")
        self.sheet.insert_columns([[90, 91, 92]], idx=1, emit_event=True)
        self.save()
        expected = np.insert(self.matrix, 1, [90, 91, 92], axis=1)
        np.testing.assert_array_equal(self.persisted("group/matrix"), expected)

    def test_insert_volume_column_preserves_pages_and_pending_edit(self):
        self.select("group/volume")
        self.panel._dim_step(2, 2)
        self.edit(0, 0, "99")
        self.sheet.insert_columns([[70, 80]], idx=1, emit_event=True)
        self.save(copy=True)
        expected = np.insert(self.volume, 1, 0, axis=1)
        expected[0, 0, 2] = 99
        expected[:, 1, 2] = [70, 80]
        np.testing.assert_array_equal(self.persisted("group/volume", copy=True), expected)
        np.testing.assert_array_equal(self.persisted("group/volume"), self.volume)
        self.assertEqual(self.panel.page_indices, (2,))

    def test_insert_vector_row_and_append_matrix_row(self):
        self.select("vector")
        self.sheet.insert_rows([[9]], idx=1, emit_event=True)
        self.select("group/matrix")
        self.sheet.insert_rows([[90, 91, 92, 93]], idx=3, emit_event=True)
        self.save()
        np.testing.assert_array_equal(self.persisted("vector"), [1, 9, 2, 3])
        np.testing.assert_array_equal(
            self.persisted("group/matrix"), np.vstack((self.matrix, [90, 91, 92, 93]))
        )

    def test_delete_row_changes_persisted_shape(self):
        self.select("group/matrix")
        self.sheet.delete_rows([1], emit_event=True)
        self.save()
        np.testing.assert_array_equal(self.persisted("group/matrix"), self.matrix[[0, 2]])

    def test_delete_all_rows_saves_empty_dataset(self):
        self.select("group/matrix")
        self.sheet.delete_rows([0, 1, 2], emit_event=True)
        self.save()
        self.assertEqual(self.persisted("group/matrix").shape, (0, 4))

    def test_delete_volume_row_preserves_all_pages_and_pending_edit(self):
        self.select("group/volume")
        self.panel._dim_step(2, 2)
        self.edit(1, 0, "99")
        self.sheet.delete_rows([0], emit_event=True)
        self.save()
        expected = self.volume.copy()
        expected[1, 0, 2] = 99
        np.testing.assert_array_equal(self.persisted("group/volume"), expected[[1], :, :])

    def test_delete_all_vector_rows_is_persisted(self):
        self.select("vector")
        self.sheet.delete_rows([0, 1, 2], emit_event=True)
        self.save()
        self.assertEqual(self.persisted("vector").shape, (0,))

    def test_edit_preserves_unmodified_large_integer(self):
        self.select("large_int")
        self.edit(0, 1, "99")
        self.save()
        np.testing.assert_array_equal(self.persisted("large_int"), [[2**53 + 1, 99]])

    def test_edit_preserves_unmodified_nonfinite_floats(self):
        self.select("floats")
        self.edit(0, 3, "99.5")
        self.save()
        np.testing.assert_array_equal(self.persisted("floats"), [[np.nan, np.inf, -np.inf, 99.5]])

    def test_native_integer_limits_survive_edit_and_save_as(self):
        values = np.array([[0, np.iinfo(np.uint64).max, 3]], dtype=np.uint64)
        with self.app.hdf._writable_file():
            self.app.hdf._file.create_dataset("unsigned", data=values)
        self.select("unsigned")
        self.edit(0, 2, "99")
        self.save(copy=True)
        values[0, 2] = 99
        np.testing.assert_array_equal(self.persisted("unsigned", copy=True), values)
        with h5py.File(self.target, "r") as f:
            self.assertEqual(f["unsigned"].dtype, np.dtype(np.uint64))

    def test_update_scalar_save_reopen(self):
        self.select("scalar")
        self.edit(0, 0, "99")
        self.save()
        self.assertEqual(self.persisted("scalar"), 99)

    def test_utf8_string_edit_preserves_other_cells(self):
        self.select("utf8")
        self.edit(0, 1, "新值")
        self.save()
        np.testing.assert_array_equal(self.persisted("utf8"), [[b"alpha", "新值".encode()]])

    def test_fixed_string_edit_preserves_other_cells(self):
        self.select("fixed_bytes")
        self.edit(0, 1, "gamma")
        self.save()
        np.testing.assert_array_equal(self.persisted("fixed_bytes"), [[b"alpha", b"gamma"]])

    def test_string_scalars_keep_declared_capacity_and_utf8_dtype(self):
        with self.app.hdf._writable_file():
            f = self.app.hdf._file
            f.create_dataset("text_scalar", data="原值", dtype=h5py.string_dtype("utf-8"))
            f.create_dataset("fixed_scalar", data=b"a", dtype="S8")
        self.select("text_scalar")
        self.assertEqual(self.sheet.get_sheet_data(), [["原值"]])
        self.edit(0, 0, "新值")
        self.select("fixed_scalar")
        self.edit(0, 0, "longer")
        self.save()
        self.assertEqual(self.persisted("text_scalar"), "新值".encode())
        self.assertEqual(self.persisted("fixed_scalar"), b"longer")

    def test_unedited_invalid_utf8_bytes_survive_neighbor_edit(self):
        with self.app.hdf._writable_file():
            self.app.hdf._file.create_dataset("raw_bytes", data=[[b"\xff", b"a"]], dtype="S8")
        self.select("raw_bytes")
        self.edit(0, 1, "changed")
        self.save()
        np.testing.assert_array_equal(self.persisted("raw_bytes"), [[b"\xff", b"changed"]])

    def test_boolean_true_text_is_saved_as_true(self):
        self.select("bools")
        self.edit(0, 0, "True")
        self.save()
        np.testing.assert_array_equal(self.persisted("bools"), [[True, False]])

    def test_boolean_text_variants_survive_save_as(self):
        with self.app.hdf._writable_file():
            self.app.hdf._file.create_dataset("boolean_text", data=np.zeros((1, 4), dtype=bool))
        self.select("boolean_text")
        for column, value in enumerate(["TRUE", "false", "1", "0"]):
            self.edit(0, column, value)
        self.save(copy=True)
        np.testing.assert_array_equal(
            self.persisted("boolean_text", copy=True), [[True, False, True, False]]
        )

    def test_invalid_numeric_input_is_rejected(self):
        self.select("group/matrix")
        self.edit(0, 1, "not-a-number")
        self.app._save()
        self.assertEqual(
            self.persisted("group/matrix")[0, 1],
            1,
            "Invalid input must not silently replace source data with zero",
        )
        self.assertTrue(self.app.state.any_dirty() or self.errors.called)

    def test_integer_overflow_reports_error_instead_of_escaping_save(self):
        self.select("small_int")
        self.edit(0, 1, "999")
        self.app._save()
        self.assertTrue(self.errors.called)
        np.testing.assert_array_equal(self.persisted("small_int"), [[1, 2]])

    def test_invalid_last_cell_does_not_partially_update_cache(self):
        self.select("group/matrix")
        self.edit(0, 0, "99")
        self.edit(2, 3, "invalid")
        self.app._save()
        self.assertTrue(self.errors.called)
        self.assertTrue(self.app.state.any_dirty())
        np.testing.assert_array_equal(self.app.hdf.read_data("group/matrix"), self.matrix)
        np.testing.assert_array_equal(self.persisted("group/matrix"), self.matrix)
        self.errors.reset_mock()
        self.edit(2, 3, "77")
        self.save()
        expected = self.matrix.copy()
        expected[0, 0] = 99
        expected[2, 3] = 77
        np.testing.assert_array_equal(self.persisted("group/matrix"), expected)

    def test_invalid_input_blocks_save_as_and_can_be_discarded(self):
        self.select("small_int")
        self.edit(0, 0, "999")
        with patch("app.filedialog.asksaveasfilename", return_value=str(self.target)):
            self.app._save_as()
        self.assertTrue(self.errors.called)
        self.assertFalse(self.target.exists())
        with patch("app.messagebox.askyesnocancel", return_value=True):
            self.assertEqual(self.app._check_dirty_before_action(), "cancel")
        with patch("app.messagebox.askyesnocancel", return_value=False):
            self.assertEqual(self.app._check_dirty_before_action(), "proceed")
        np.testing.assert_array_equal(self.persisted("small_int"), [[1, 2]])

    def test_invalid_highlighted_input_reports_save_error_without_callback_error(self):
        self.select("group/matrix")
        self.panel.set_highlight_kind("Positive")
        self.edit(0, 0, "invalid")
        self.app._save()
        self.assertTrue(self.errors.called)
        self.assertFalse(self.callbacks)
        np.testing.assert_array_equal(self.persisted("group/matrix"), self.matrix)

    def test_string_overflow_and_invalid_bool_are_rejected(self):
        self.select("fixed_bytes")
        self.edit(0, 1, "exceeds-capacity")
        self.app._save()
        self.assertTrue(self.errors.called)
        np.testing.assert_array_equal(self.persisted("fixed_bytes"), [[b"alpha", b"beta"]])
        self.edit(0, 1, "beta")
        self.panel.sync_to_cache()
        self.errors.reset_mock()
        self.select("bools")
        self.edit(0, 0, "truthy")
        self.app._save()
        self.assertTrue(self.errors.called)
        np.testing.assert_array_equal(self.persisted("bools"), [[False, False]])

    def test_invalid_value_keeps_current_page_and_dataset(self):
        self.select("group/volume")
        self.edit(0, 0, "invalid")
        self.panel._dim_step(2, 1)
        self.assertEqual(self.panel.page_indices, (0,))
        self.assertFalse(self.panel.navigate_to_index("group/volume", (0, 0, 2)))
        self.select("other")
        self.assertEqual(self.panel.current_dataset, "group/volume")
        self.assertTrue(self.errors.called)
        self.assertFalse(self.callbacks)
        np.testing.assert_array_equal(self.app.hdf.read_data("group/volume"), self.volume)

    def test_referenced_dataset_structure_is_rejected_before_changes(self):
        with self.app.hdf._writable_file():
            f = self.app.hdf._file
            f.create_dataset(
                "reference", data=np.array([f["group/matrix"].ref], dtype=h5py.ref_dtype)
            )
        self.select("group/matrix")
        self.sheet.delete_columns([1], emit_event=True)
        self.assertTrue(self.errors.called)
        self.assertFalse(self.app.state.any_dirty())
        np.testing.assert_array_equal(self.sheet.get_sheet_data(), self.matrix)
        for axis in (0, 1):
            with self.assertRaisesRegex(ValueError, "references"):
                self.app.hdf.insert_entries("group/matrix", axis, [1])
            with self.assertRaisesRegex(ValueError, "references"):
                self.app.hdf.delete_entries("group/matrix", axis, [1])
        self.app.hdf.close()
        with h5py.File(self.path, "r") as persisted:
            referred = persisted[persisted["reference"][0]]
            self.assertEqual(referred.name, "/group/matrix")
            np.testing.assert_array_equal(referred[()], self.matrix)

    def test_root_region_reference_attribute_blocks_structure_only(self):
        with self.app.hdf._writable_file():
            f = self.app.hdf._file
            f.attrs["selection"] = f["group/matrix"].regionref[:2, :2]
        with self.assertRaisesRegex(ValueError, "references"):
            self.app.hdf.delete_columns("group/matrix", [0])
        self.select("group/matrix")
        self.edit(0, 0, "99")
        self.save()
        self.assertEqual(self.persisted("group/matrix")[0, 0], 99)

    def test_reference_added_after_staging_prevents_all_save_writes(self):
        self.select("group/matrix")
        self.sheet.delete_columns([1], emit_event=True)
        self.select("other")
        self.edit(0, 0, "99")
        with self.app.hdf._writable_file():
            f = self.app.hdf._file
            f.create_dataset(
                "reference", data=np.array([f["group/matrix"].ref], dtype=h5py.ref_dtype)
            )
        self.app._save()
        self.assertTrue(self.errors.called)
        self.assertTrue(self.app.state.any_dirty())
        np.testing.assert_array_equal(self.persisted("group/matrix"), self.matrix)
        self.assertEqual(self.persisted("other")[0, 0], 50)
        self.errors.reset_mock()
        with patch("app.filedialog.asksaveasfilename", return_value=str(self.target)):
            self.app._save_as()
        self.assertTrue(self.errors.called)
        self.assertFalse(self.target.exists())

    def test_null_dataset_does_not_prevent_browsing_regular_datasets(self):
        with self.app.hdf._writable_file():
            self.app.hdf._file.create_dataset("null", dtype=np.float64)
        self.app.tree_panel.load_hdf(self.app.hdf)
        self.assertTrue(self.app.tree_panel.select_path("group/matrix", notify=False))

    def test_null_dataset_is_read_only_but_named_and_searchable(self):
        with self.app.hdf._writable_file():
            self.app.hdf._file.create_dataset("null", dtype=np.float64)
        self.app.tree_panel.load_hdf(self.app.hdf)
        self.select("null")
        self.assertEqual(self.panel.current_info["shape"], None)
        self.assertEqual(self.sheet.get_sheet_data(), [])
        self.assertFalse(self.panel._modifications_enabled)
        self.panel.set_editing_blocked(True)
        self.panel.set_editing_blocked(False)
        self.assertFalse(self.panel._modifications_enabled)
        self.assertEqual(
            self.app._statistics_menu.entrycget(self.app._entire_dataset_menu_index, "state"),
            "disabled",
        )
        self.assertEqual([r.object_path for r in self.find("null", NAME_SEARCH)], ["null"])
        results = self.find("11", DATA_SEARCH)
        self.assertTrue(any(r.object_path == "group/matrix" for r in results))
        self.assertFalse(any(r.object_path == "null" for r in results))
        self.assertFalse(self.callbacks)

    def test_empty_page_dimension_can_be_shown(self):
        with self.app.hdf._writable_file():
            self.app.hdf._file.create_dataset("empty", shape=(2, 3, 0), dtype=np.int64)
        self.select("empty")
        self.assertEqual(self.sheet.get_sheet_data(), [])

    def test_empty_two_dimensional_dataset_can_be_shown(self):
        with self.app.hdf._writable_file():
            self.app.hdf._file.create_dataset("empty", shape=(0, 4), dtype=np.int64)
        self.select("empty")
        self.assertEqual(self.panel.current_info["shape"], (0, 4))

    def test_empty_page_axes_disable_editing_and_page_statistics(self):
        with self.app.hdf._writable_file():
            self.app.hdf._file.create_dataset("empty_4d", shape=(2, 3, 4, 0), dtype=np.int64)
        self.select("empty_4d")
        self.assertEqual(self.sheet.get_sheet_data(), [])
        self.assertFalse(self.panel._modifications_enabled)
        self.panel._dim_step(2, 1)
        self.assertEqual(self.panel.page_indices, (0, 0))
        self.assertFalse(self.panel.navigate_to_index("empty_4d", (0, 0, 0, 0)))
        self.assertEqual(
            self.app._statistics_menu.entrycget(self.app._current_page_menu_index, "state"),
            "disabled",
        )
        self.assertEqual(
            self.app._statistics_menu.entrycget(self.app._entire_dataset_menu_index, "state"),
            "normal",
        )
        self.app._start_statistics("Current Page")
        self.assertIsNone(self.app._statistics_active)
        self.assertIn("no pages", self.app._statistics_window.status_label.cget("text"))
        self.select("group/matrix")
        self.assertTrue(self.panel._modifications_enabled)
        self.assertFalse(self.app.state.any_dirty())
        self.assertEqual(self.persisted("empty_4d").shape, (2, 3, 4, 0))

    def test_failed_open_leaves_a_coherent_document_state(self):
        self.select("group/matrix")
        self.app._open_file(str(Path(self.directory) / "missing.h5"))
        self.assertTrue(self.errors.called)
        self.assertTrue(
            self.app.hdf.is_open or self.panel.current_dataset is None,
            "A closed HDF manager must not leave an active dataset in the UI",
        )

    def test_failed_open_keeps_old_file_usable_and_edits_recoverable(self):
        self.select("group/matrix")
        self.edit(0, 0, "99")
        with patch("app.messagebox.askyesnocancel", return_value=False):
            self.app._open_file(str(Path(self.directory) / "missing.h5"))
        self.assertTrue(self.errors.called)
        self.assertEqual(self.app.hdf.filepath, str(self.path))
        self.assertEqual(self.panel.current_dataset, "group/matrix")
        self.errors.reset_mock()
        self.save()
        self.assertEqual(self.persisted("group/matrix")[0, 0], 99)

    def test_failed_open_does_not_turn_invalid_input_into_a_saved_value(self):
        self.select("small_int")
        self.edit(0, 0, "999")
        with patch("app.messagebox.askyesnocancel", return_value=False):
            self.app._open_file(str(Path(self.directory) / "missing.h5"))
        self.assertTrue(self.panel.is_dirty)
        self.errors.reset_mock()
        self.app._save()
        self.assertTrue(self.errors.called)
        np.testing.assert_array_equal(self.persisted("small_int"), [[1, 2]])

    def test_discard_invalid_input_when_successfully_switching_file(self):
        with h5py.File(self.target, "w") as f:
            f["small_int"] = np.array([[8, 9]], dtype=np.int8)
        self.select("small_int")
        self.edit(0, 0, "999")
        with patch("app.messagebox.askyesnocancel", return_value=False):
            self.app._open_file(str(self.target))
        self.assertFalse(self.errors.called)
        self.assertFalse(self.app.state.any_dirty())
        self.select("small_int")
        self.assertEqual(self.sheet.get_sheet_data(), [[8, 9]])
        np.testing.assert_array_equal(self.persisted("small_int"), [[1, 2]])

    def test_save_as_updates_document_identity(self):
        self.select("group/matrix")
        self.edit(0, 1, "99")
        self.save(copy=True)
        self.assertEqual(self.app.state.file, str(self.target.resolve()))
        self.assertIn("copy.h5", self.app.root.title())

    def test_subsequent_save_and_unsaved_prompt_target_the_copy(self):
        self.select("group/matrix")
        self.edit(0, 0, "99")
        self.save(copy=True)
        self.edit(0, 1, "88")
        with patch("app.messagebox.askyesnocancel", return_value=None) as confirm:
            self.assertEqual(self.app._check_dirty_before_action(), "cancel")
        self.assertIn("copy.h5", confirm.call_args.args[1])
        self.save()
        expected = self.matrix.copy()
        expected[0, :2] = [99, 88]
        np.testing.assert_array_equal(self.persisted("group/matrix", copy=True), expected)
        np.testing.assert_array_equal(self.persisted("group/matrix"), self.matrix)

    def test_failed_save_as_keeps_source_identity_and_pending_edits(self):
        self.select("group/matrix")
        self.edit(0, 0, "99")
        invalid_target = str(Path(self.directory) / "missing_directory" / "copy.h5")
        with patch("app.filedialog.asksaveasfilename", return_value=invalid_target):
            self.app._save_as()
        self.assertTrue(self.errors.called)
        self.assertEqual(self.app.state.file, str(self.path.resolve()))
        self.assertEqual(self.app.hdf.filepath, str(self.path))
        self.assertTrue(self.app.state.any_dirty())
        self.errors.reset_mock()
        self.save()
        self.assertEqual(self.persisted("group/matrix")[0, 0], 99)

    def test_insert_utf8_row_preserves_vlen_dtype_and_text(self):
        self.select("utf8")
        self.sheet.insert_rows([["新行", "value"]], idx=1, emit_event=True)
        self.assertFalse(self.callbacks)
        self.save()
        np.testing.assert_array_equal(
            self.persisted("utf8"), [[b"alpha", "中文".encode()], ["新行".encode(), b"value"]]
        )
        self.assertEqual(
            h5py.check_string_dtype(self.app.hdf.read_data("utf8").dtype).encoding, "utf-8"
        )

    def test_insert_into_bounded_compressed_dataset_preserves_storage_and_attributes(self):
        with self.app.hdf._writable_file():
            ds = self.app.hdf._file.create_dataset(
                "compressed", data=self.matrix, compression="gzip", shuffle=True, fillvalue=-1
            )
            ds.attrs["units"] = "cm"
        self.select("compressed")
        self.sheet.insert_rows([[90, 91, 92, 93]], idx=1, emit_event=True)
        self.save()
        np.testing.assert_array_equal(
            self.persisted("compressed"), np.insert(self.matrix, 1, [90, 91, 92, 93], axis=0)
        )
        with h5py.File(self.path, "r") as f:
            result = f["compressed"]
            self.assertEqual(result.compression, "gzip")
            self.assertTrue(result.shuffle)
            self.assertEqual(result.fillvalue, -1)
            self.assertEqual(result.attrs["units"], "cm")
            self.assertEqual(result.dtype, self.matrix.dtype)
            self.assertEqual(result.maxshape, (4, 4))
