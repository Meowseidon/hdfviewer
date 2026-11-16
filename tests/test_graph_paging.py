import time
from unittest.mock import patch

import numpy as np
from crud_support import CrudFixture


class GraphPagingTests(CrudFixture):
    def setUp(self):
        super().setUp()
        self.values = np.arange(120.0).reshape(3, 4, 5, 2) - 60
        with self.app.hdf._writable_file():
            self.app.hdf._file["four_dimensional"] = self.values
        self.select("four_dimensional")
        self.app._show_graph()
        self.graph = self.app._graph_window
        self.addCleanup(self.graph.close)
        self.wait_ready()

    def wait_ready(self):
        deadline = time.monotonic() + 15
        while not self.graph._ready and time.monotonic() < deadline:
            self.app.root.update()
            time.sleep(0.005)
        self.assertTrue(self.graph._ready, self.graph.status.cget("text"))
        self.assertFalse(self.callbacks, self.callbacks)

    def assert_page(self, page):
        self.wait_ready()
        self.assertEqual(self.panel.page_indices, page)
        self.assertEqual(self.graph.rendered_snapshot[2], page)
        for controls in (self.panel._dims_frame, self.graph.page_controls):
            self.assertEqual(tuple(int(v.get()) for v in controls.variables), page)
        np.testing.assert_array_equal(
            self.graph.rendered_snapshot[3], self.values[(slice(None), slice(None), *page)]
        )

    def test_graph_buttons_update_table_and_table_buttons_update_graph(self):
        self.graph.page_controls.step(0, 1)
        self.assert_page((1, 0))
        self.panel._dim_step(3, 1)
        self.assert_page((1, 1))
        self.graph.page_controls.step(0, -1)
        self.assert_page((0, 1))

    def test_both_views_accept_typed_indices_and_preserve_manual_colour_settings(self):
        self.graph.range_mode.set("Manual")
        self.graph.minimum.set("1")
        self.graph.maximum.set("100")
        self.graph.transpose.set(True)
        self.graph.page_controls.variables[0].set("4")
        self.graph.page_controls.variables[1].set("1")
        self.graph.page_controls.submit()
        self.assert_page((4, 1))
        self.panel._dims_frame.variables[0].set("2")
        self.panel._dims_frame.variables[1].set("0")
        self.panel._dims_frame.submit()
        self.assert_page((2, 0))
        self.assertEqual(self.graph.maximum.get(), "100")
        self.assertTrue(self.graph.rendered_transpose)

    def test_invalid_inputs_do_not_change_either_view(self):
        for controls in (self.panel._dims_frame, self.graph.page_controls):
            for invalid in ("-1", "5", "1.5", "", "text"):
                controls.variables[0].set(invalid)
                with patch("page_controls.messagebox.showerror") as error:
                    controls.submit()
                error.assert_called_once()
                self.assert_page((0, 0))

    def test_graph_navigation_preserves_and_displays_unsaved_table_edits(self):
        self.edit(0, 0, "999")
        self.graph.page_controls.step(0, 1)
        self.wait_ready()
        self.graph.page_controls.step(0, -1)
        self.wait_ready()
        self.assertEqual(self.graph.rendered_snapshot[3][0, 0], 999)
        self.assertEqual(self.sheet.get_cell_data(0, 0), 999)
        self.save()
        expected = self.values.copy()
        expected[0, 0, 0, 0] = 999
        np.testing.assert_array_equal(self.persisted("four_dimensional"), expected)

    def test_invalid_cell_blocks_graph_paging_and_restores_entry(self):
        self.edit(0, 0, "invalid")
        self.graph.page_controls.variables[0].set("3")
        self.graph.page_controls.submit()
        self.assertEqual(self.panel.page_indices, (0, 0))
        self.assertEqual(self.graph.snapshot[2], (0, 0))
        self.assertEqual(self.graph.page_controls.variables[0].get(), "0")
        self.assertTrue(self.errors.called)

    def test_follow_off_allows_independent_paging_then_resyncs_when_enabled(self):
        self.graph.follow.set(False)
        self.graph._follow_changed()
        self.graph.page_controls.step(0, 1)
        self.wait_ready()
        self.assertEqual(self.graph.rendered_snapshot[2], (1, 0))
        self.assertEqual(self.panel.page_indices, (0, 0))
        self.select("group/matrix")
        self.graph.page_controls.step(1, 1)
        self.wait_ready()
        self.assertEqual(self.panel.current_dataset, "group/matrix")
        np.testing.assert_array_equal(self.graph.rendered_snapshot[3], self.values[:, :, 1, 1])
        self.select("four_dimensional")
        self.panel._dim_step(2, 3)
        self.assertEqual(self.graph.snapshot[2], (1, 1))
        self.graph.follow.set(True)
        self.graph._follow_changed()
        self.assert_page((3, 0))

    def test_single_page_dataset_hides_pager_and_stale_source_disables_frozen_pager(self):
        self.select("group/matrix")
        self.wait_ready()
        self.assertEqual(self.graph.page_controls.shape, ())
        self.select("four_dimensional")
        self.wait_ready()
        self.graph.follow.set(False)
        self.graph._follow_changed()
        self.app._file_generation += 1
        self.graph.source_changed()
        self.assertTrue(self.graph.page_controls.entries[0].instate(["disabled"]))
        before = self.graph.snapshot
        self.assertFalse(self.graph._change_page((1, 0)))
        self.assertIs(self.graph.snapshot, before)

    def test_page_buttons_respect_boundaries(self):
        previous, following = self.graph.page_controls._buttons[0]
        self.assertTrue(previous.instate(["disabled"]))
        self.assertFalse(following.instate(["disabled"]))
        self.assertTrue(self.graph._change_page((4, 1)))
        self.wait_ready()
        self.assertFalse(previous.instate(["disabled"]))
        self.assertTrue(following.instate(["disabled"]))
