import time
from unittest.mock import patch

import numpy as np
from crud_support import CrudFixture

from dataset_statistics import compute_statistics


class PagedTableTests(CrudFixture):
    def setUp(self):
        super().setUp()
        self.stack.enter_context(patch("table_panel.TABLE_WINDOW_ROWS", 2))
        self.stack.enter_context(patch("table_panel.TABLE_WINDOW_COLUMNS", 2))
        self.values = np.arange(75).reshape(5, 5, 3)
        with self.app.hdf._writable_file():
            self.app.hdf._file["paged"] = self.values
            self.app.hdf._file["long_vector"] = np.arange(7)

    def test_browsing_limits_table_and_retains_no_full_dataset_cache(self):
        self.select("paged")
        np.testing.assert_array_equal(self.sheet.get_sheet_data(), self.values[:2, :2, 0])
        self.panel._set_window_start(0, 4)
        self.panel._set_window_start(1, 4)
        self.assertEqual(self.sheet.get_sheet_data(), [[int(self.values[4, 4, 0])]])
        self.assertEqual(self.sheet.sheet_display_dimensions(), (1, 1))
        self.assertEqual(self.sheet.row_index(), [4])
        self.assertEqual(self.sheet.headers(), [4])
        self.assertIsNone(self.app.hdf.get_cached_data("paged"))
        self.assertFalse(self.app.state.any_dirty())

    def test_jump_uses_absolute_indices_and_selects_local_cell(self):
        self.assertTrue(self.panel.navigate_to_index("paged", (3, 4, 2)))
        self.assertEqual(self.panel._window_offsets, [2, 4])
        self.assertEqual(self.panel.page_indices, (2,))
        self.assertEqual(self.sheet.get_cell_data(1, 0), self.values[3, 4, 2])
        selected = self.sheet.get_currently_selected()
        self.assertEqual((selected.row, selected.column), (1, 0))

    def test_table_window_scroll_does_not_refresh_the_unchanged_full_page_graph(self):
        self.select("paged")
        with patch.object(self.panel, "event_generate") as events:
            self.panel._set_window_start(0, 2)
        events.assert_not_called()

    def test_edits_in_multiple_windows_and_pages_save_at_original_indices(self):
        self.select("paged")
        self.edit(1, 1, "999")
        self.panel.navigate_to_index("paged", (4, 4, 2))
        self.edit(0, 0, "888")
        self.save()
        expected = self.values.copy()
        expected[1, 1, 0] = 999
        expected[4, 4, 2] = 888
        np.testing.assert_array_equal(self.persisted("paged"), expected)
        self.assertIsNone(self.app.hdf.get_cached_data("paged"))
        self.assertEqual(self.app.hdf._file.mode, "r")

    def test_vector_windows_save_absolute_row(self):
        self.select("long_vector")
        self.panel._set_window_start(0, 6)
        self.edit(0, 0, "99")
        self.save(copy=True)
        np.testing.assert_array_equal(
            self.persisted("long_vector", copy=True), [0, 1, 2, 3, 4, 5, 99]
        )

    def test_invalid_input_keeps_current_window(self):
        self.select("paged")
        self.edit(0, 0, "invalid")
        self.panel._set_window_start(0, 4)
        self.assertEqual(self.panel._window_offsets, [0, 0])
        self.assertTrue(self.errors.called)
        self.assertFalse(self.callbacks)

    def test_delete_rows_from_last_window_rebases_and_preserves_all_pages(self):
        self.panel.navigate_to_index("paged", (4, 4, 1))
        self.sheet.delete_rows([0], emit_event=True)
        self.assertEqual(self.panel._window_offsets, [2, 4])
        self.save()
        np.testing.assert_array_equal(self.persisted("paged"), self.values[:4])

    def test_delete_columns_uses_absolute_column(self):
        self.panel.navigate_to_index("paged", (2, 2, 1))
        self.edit(0, 1, "999")
        self.sheet.delete_columns([0], emit_event=True)
        self.save()
        expected = self.values.copy()
        expected[2, 3, 1] = 999
        np.testing.assert_array_equal(self.persisted("paged"), np.delete(expected, 2, axis=1))

    def test_insert_rows_uses_absolute_row_and_keeps_outside_columns(self):
        self.panel.navigate_to_index("paged", (2, 2, 1))
        self.sheet.insert_rows([[99, 98]], idx=1, emit_event=True)
        self.save()
        expected = np.insert(self.values, 3, 0, axis=0)
        expected[3, 2:4, 1] = [99, 98]
        np.testing.assert_array_equal(self.persisted("paged"), expected)

    def test_insert_columns_uses_absolute_column_and_keeps_outside_rows(self):
        self.panel.navigate_to_index("paged", (2, 2, 1))
        self.sheet.insert_columns([[99, 98]], idx=1, emit_event=True)
        self.save()
        expected = np.insert(self.values, 3, 0, axis=1)
        expected[2:4, 3, 1] = [99, 98]
        np.testing.assert_array_equal(self.persisted("paged"), expected)

    def test_graph_snapshot_keeps_full_page(self):
        self.panel.navigate_to_index("paged", (4, 4, 2))
        self.edit(0, 0, "99")
        snapshot = self.app._graph_snapshot()
        expected = self.values[:, :, 2].copy()
        expected[4, 4] = 99
        np.testing.assert_array_equal(snapshot[3], expected)

    def test_graph_rejects_oversize_page_before_reading_it(self):
        with self.app.hdf._writable_file():
            self.app.hdf._file.create_dataset(
                "oversize", shape=(4000000, 5), chunks=(1000, 5), dtype="f8"
            )
        self.select("oversize")
        with patch.object(self.app.hdf, "extract_2d_slice") as read:
            with self.assertRaisesRegex(ValueError, "16,000,000"):
                self.app._graph_snapshot()
        read.assert_not_called()

    def test_page_statistics_scan_full_page_in_background_without_full_read(self):
        self.panel.navigate_to_index("paged", (4, 4, 2))
        expected = compute_statistics(self.values[:, :, 2])
        with (
            patch.object(self.app.hdf, "read_data", side_effect=AssertionError("full read")),
            patch("app.StatisticsWindow.show_result") as result,
        ):
            self.app._start_statistics("Current Page")
            deadline = time.monotonic() + 10
            while self.app._has_background_task() and time.monotonic() < deadline:
                self.app.root.update()
                time.sleep(0.005)
            self.assertFalse(self.app._has_background_task())
            self.assertEqual(result.call_args.args[-1], expected)
        self.assertIsNone(self.app.hdf.get_cached_data("paged"))
