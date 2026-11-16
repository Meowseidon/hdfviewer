from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from crud_support import CrudFixture


class VirtualScrollTests(CrudFixture):
    def setUp(self):
        super().setUp()
        with self.app.hdf._writable_file():
            self.app.hdf._file.create_dataset(
                "huge", shape=(4_000_000, 200), chunks=(100, 20), dtype="i8", fillvalue=7
            )
        self.select("huge")
        self.scroll = self.panel._virtual_scroll
        self.app.root.update_idletasks()

    def assert_position(self, axis, expected):
        self.assertAlmostEqual(self.scroll.position(axis), expected, delta=0.1)

    def test_scrollbar_spans_whole_dataset_and_reads_only_bounded_buffers(self):
        with (
            patch.object(self.app.hdf, "read_data", side_effect=AssertionError("full read")),
            patch.object(
                self.app.hdf, "extract_2d_slice", wraps=self.app.hdf.extract_2d_slice
            ) as read,
        ):
            self.scroll.scroll(0, "moveto", 0.5)
            self.assert_position(0, 2_000_000)
            self.scroll.scroll(1, "moveto", 0.75)
            self.assert_position(1, 150)
            self.scroll.scroll(0, "moveto", 1)
            self.assert_position(0, 4_000_000 - self.scroll.visible(0))
            self.assertEqual(len(read.call_args_list), 3)
            for call in read.call_args_list:
                self.assertLessEqual(call.kwargs["rows"].stop - call.kwargs["rows"].start, 1000)
                self.assertLessEqual(
                    call.kwargs["columns"].stop - call.kwargs["columns"].start, 100
                )
        self.assertIsNone(self.app.hdf.get_cached_data("huge"))
        self.assertFalse(self.app.state.any_dirty())

    def test_crossing_buffer_boundary_retains_continuous_position(self):
        boundary = 1000 - self.scroll.visible(0)
        self.scroll.move_to(boundary - 1, 0)
        with patch.object(
            self.app.hdf, "extract_2d_slice", wraps=self.app.hdf.extract_2d_slice
        ) as read:
            self.scroll._wheel(SimpleNamespace(state=0, delta=-120, num=0))
            self.assert_position(0, boundary + 2)
            self.assertEqual(read.call_count, 1)
            self.scroll._wheel(SimpleNamespace(state=0, delta=-120, num=0))
            self.assert_position(0, boundary + 5)
            self.assertEqual(read.call_count, 1)
            self.scroll._wheel(SimpleNamespace(state=0, delta=120, num=0))
            self.assert_position(0, boundary + 2)
        self.assertGreater(self.panel._window_offsets[0], 0)
        self.assertFalse(self.callbacks, self.callbacks)

    def test_shift_wheel_crosses_horizontal_boundary(self):
        self.scroll.move_to(0, 98)
        self.scroll._wheel(SimpleNamespace(state=1, delta=-120, num=0))
        self.assert_position(1, 101)
        self.assertGreater(self.panel._window_offsets[1], 0)

    def test_arrow_keys_continue_past_buffer_edge(self):
        self.sheet.select_cell(999, 99)
        self.scroll._key(SimpleNamespace(keysym="Down", state=0))
        selected = self.sheet.get_currently_selected()
        self.assertEqual(selected.row + self.panel._window_offsets[0], 1000)
        self.assertEqual(selected.column + self.panel._window_offsets[1], 99)
        if self.scroll._key(SimpleNamespace(keysym="Right", state=0)) is None:
            self.sheet.MT.arrowkey_RIGHT()
        selected = self.sheet.get_currently_selected()
        self.assertEqual(selected.column + self.panel._window_offsets[1], 100)

    def test_rebase_preserves_selection_at_absolute_cell(self):
        self.sheet.select_cell(990, 0)
        self.scroll.move_to(1001, 0)
        selected = self.sheet.get_currently_selected()
        self.assertEqual(selected.row + self.panel._window_offsets[0], 990)

    def test_scrolling_within_buffer_reuses_data_and_does_not_refresh_graph(self):
        with (
            patch.object(self.app.hdf, "extract_2d_slice") as read,
            patch.object(self.panel, "event_generate") as events,
        ):
            self.scroll.scroll(0, "scroll", 30, "units")
            self.assert_position(0, 30)
            self.scroll.scroll(0, "scroll", -10, "units")
            self.assert_position(0, 20)
        read.assert_not_called()
        events.assert_not_called()

    def test_invalid_edit_blocks_rebase_without_changing_data_or_position(self):
        self.select("group/matrix")
        self.stack.enter_context(patch("table_panel.TABLE_WINDOW_ROWS", 2))
        self.stack.enter_context(patch.object(self.scroll, "_extent_pixels", return_value=1))
        self.select("group/matrix")
        self.edit(0, 0, "invalid")
        before = self.scroll.position(0)
        self.assertFalse(self.scroll.move_to(2, 0))
        self.assertEqual(self.panel._window_offsets, [0, 0])
        self.assert_position(0, before)
        self.assertTrue(self.errors.called)

    def test_edits_survive_actual_virtual_buffer_changes_and_save(self):
        self.stack.enter_context(patch("table_panel.TABLE_WINDOW_ROWS", 2))
        self.stack.enter_context(patch.object(self.scroll, "_extent_pixels", return_value=1))
        self.select("group/matrix")
        self.edit(0, 0, "999")
        self.scroll.move_to(2, 0)
        local_row = 2 - self.panel._window_offsets[0]
        self.edit(local_row, 1, "888")
        self.scroll.move_to(0, 0)
        self.assertEqual(self.sheet.get_cell_data(0, 0), 999)
        self.save()
        expected = self.matrix.copy()
        expected[0, 0], expected[2, 1] = 999, 888
        np.testing.assert_array_equal(self.persisted("group/matrix"), expected)

    def test_read_error_retains_previous_buffer(self):
        before = self.sheet.get_sheet_data()
        with patch.object(self.app.hdf, "extract_2d_slice", side_effect=OSError("read failed")):
            self.assertFalse(self.scroll.move_to(2000, 0))
        self.assertEqual(self.panel._window_offsets, [0, 0])
        self.assertEqual(self.sheet.get_sheet_data(), before)
        self.assertTrue(self.errors.called)
