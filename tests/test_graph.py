import io
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_rgba
from PIL import Image
from tk_support import HiddenTkTestCase

from app import App
from graph_rendering import (
    INVALID_COLOR,
    LOG_DOMAIN_COLOR,
    PRESETS,
    Rule,
    matrix_data,
    original_index,
    parse_reference_lines,
    preset_rules,
    render_matrix,
)
from graph_window import GraphWindow
from image_clipboard import copy_png, png_to_dib


class ColourTests(unittest.TestCase):
    def test_reference_coordinates_accept_numbers_and_reject_nonfinite_values(self):
        self.assertEqual(
            parse_reference_lines(" 1, 2,3, 2, -0.5,1e2，4 ", "x"), (1, 2, 3, -0.5, 100, 4)
        )
        self.assertEqual(parse_reference_lines(" , ", "y"), ())
        for value in ("nan", "inf", "-inf", "1e999", "1;2", "one"):
            with self.assertRaisesRegex(ValueError, "Reference y"):
                parse_reference_lines(value, "y")

    def test_sign_template_preserves_exact_zero_and_nonfinite(self):
        data = np.array([[-1e-12, -0.0, 1e-12, np.nan, np.inf, -np.inf]])
        rules, scale = preset_rules(PRESETS[1])
        result = render_matrix(data, rules, scale)
        self.assertEqual(
            [result.counts[k] for k in ("Positive", "Zero", "Negative", "NaN / Inf")],
            [1, 1, 1, 3],
        )
        np.testing.assert_allclose(result.rgba[0, 1], to_rgba("#FFF0A6"))
        np.testing.assert_allclose(result.rgba[0, 3:], [to_rgba(INVALID_COLOR)] * 3)
        self.assertEqual(result.counts["Unmatched"], 0)

    def test_shared_absolute_range_and_signed_integer_minimum(self):
        rules, scale = preset_rules(PRESETS[1])
        result = render_matrix(np.array([[-100, -1, 1, 100]]), rules, scale)
        self.assertEqual(len(result.scales), 2)
        self.assertEqual([(s[1].vmin, s[1].vmax) for s in result.scales], [(1, 100), (1, 100)])
        np.testing.assert_allclose(result.rgba[0, 0], colormaps["Reds"](1.0))
        np.testing.assert_allclose(result.rgba[0, 3], colormaps["Blues"](1.0))
        result = render_matrix(np.array([[-(2**63), -1]], dtype=np.int64), rules, scale)
        self.assertEqual(result.counts["Log10 domain"], 0)
        self.assertTrue(np.isfinite(result.rgba).all())

    def test_first_match_and_disabled_rules(self):
        rules = [
            Rule("All", mode="Solid", color="blue", enabled=False),
            Rule(">", mode="Solid", color="red"),
            Rule("All", mode="Solid", color="yellow"),
        ]
        result = render_matrix(np.array([[-1, 1]]), rules)
        np.testing.assert_allclose(result.rgba[0], [to_rgba("yellow"), to_rgba("red")])

    def test_all_comparisons_and_unmatched(self):
        for op, expected in ((">", 1), (">=", 2), ("=", 1), ("!=", 2), ("<=", 2), ("<", 1)):
            result = render_matrix(np.array([[-1, 0, 1]]), [Rule(op, mode="Solid", color="blue")])
            self.assertEqual(result.counts["Unmatched"], 3 - expected)

    def test_log_domain_never_takes_abs_implicitly(self):
        result = render_matrix(np.array([[-3.0, 0.0, 1.0, 10.0]]), [Rule("All")], "Log10")
        self.assertEqual(result.counts["Log10 domain"], 2)
        np.testing.assert_allclose(result.rgba[0, :2], [to_rgba(LOG_DOMAIN_COLOR)] * 2)
        self.assertEqual(result.counts["Unmatched"], 0)

    def test_manual_range_clips_and_validates(self):
        result = render_matrix(np.array([[-2.0, 0.0, 2.0]]), [Rule("All")], limits=(-1, 1))
        np.testing.assert_allclose(result.rgba[0, 0], colormaps["Blues"](0.0))
        np.testing.assert_allclose(result.rgba[0, 2], colormaps["Blues"](1.0))
        for limits in ((0, 1), (-1, 1), (1, 1), (10, 1), (1, np.inf)):
            with self.assertRaises(ValueError):
                render_matrix(np.ones((2, 3)), [Rule()], "Log10", limits)

    def test_scalar_vector_empty_unsupported_and_all_zero(self):
        self.assertEqual(matrix_data(np.array(7)).shape, (1, 1))
        self.assertEqual(matrix_data(np.arange(4)).shape, (4, 1))
        for data in (np.array([]), np.zeros((2, 2, 2)), np.array(["text"]), np.array([1j])):
            with self.assertRaises(ValueError):
                matrix_data(data)
        for preset in PRESETS:
            rules, scale = preset_rules(preset)
            result = render_matrix(np.zeros((2, 3)), rules, scale)
            self.assertTrue(np.isfinite(result.rgba).all())
        self.assertEqual(original_index(2, 1, (2, 3, 5), (4,), True), (1, 2, 4))
        self.assertEqual(original_index(0, 3, (4,), (), True), (3,))
        self.assertEqual(original_index(0, 0, ()), ())

    def test_invalid_rule_rejected_even_without_matches(self):
        for rule in (
            Rule(color="unknown_palette"),
            Rule(threshold=np.nan),
            Rule(operator="eval"),
            Rule(mode="oops"),
            Rule(mode="Solid", color="unknown_colour"),
        ):
            with self.assertRaises((ValueError, KeyError)):
                render_matrix(np.zeros((1, 1)), [rule])


class ClipboardTests(unittest.TestCase):
    def test_dib_is_24bit_bitmap_with_row_padding(self):
        output = io.BytesIO()
        Image.new("RGBA", (3, 2), (20, 40, 60, 255)).save(output, "PNG")
        dib = png_to_dib(output.getvalue())
        self.assertEqual(int.from_bytes(dib[:4], "little"), 40)
        self.assertEqual(int.from_bytes(dib[4:8], "little"), 3)
        self.assertEqual(int.from_bytes(dib[8:12], "little"), 2)
        self.assertEqual(int.from_bytes(dib[14:16], "little"), 24)
        self.assertEqual(len(dib), 40 + 12 * 2)
        self.assertEqual(dib[40:43], bytes([60, 40, 20]))

    @unittest.skipUnless(__import__("sys").platform == "win32", "Windows clipboard")
    def test_busy_clipboard_frees_memory_without_emptying(self):
        import system_clipboard as cb

        output = io.BytesIO()
        Image.new("RGB", (1, 1)).save(output, "PNG")
        with (
            patch.object(cb, "_open_clipboard", return_value=False),
            patch.object(cb._user32, "EmptyClipboard") as empty,
            patch.object(cb._kernel32, "GlobalFree", wraps=cb._kernel32.GlobalFree) as free,
        ):
            with self.assertRaisesRegex(OSError, "holding"):
                copy_png(output.getvalue(), 123)
            empty.assert_not_called()
            free.assert_called_once()


class GraphUiTests(HiddenTkTestCase):
    def setUp(self):
        super().setUp()
        import tkinter as tk

        self.root = tk.Tk()
        self.addCleanup(self.root.destroy)
        self.current = (
            0,
            "data",
            (2,),
            np.array([[-100.0, 0.0, 1.0], [-1.0, 0.0, 100.0]]),
            "sample.hdf",
        )
        self.graph = GraphWindow(self.root, lambda: self.current)
        self.addCleanup(self.graph.close)
        self.wait_ready()

    def wait_ready(self):
        end = time.monotonic() + 15
        while not self.graph._ready and time.monotonic() < end:
            self.root.update()
            time.sleep(0.01)
        self.assertTrue(self.graph._ready, self.graph.status.cget("text"))

    def test_reference_lines_span_axes_without_expanding_bounds_and_export(self):
        original_xlim = self.graph.axes.get_xlim()
        original_ylim = self.graph.axes.get_ylim()
        self.graph.reference_x.set("0.5,1.5,999")
        self.graph.reference_y.set("0.25")
        self.graph.apply()
        self.wait_ready()
        self.assertEqual(self.graph.axes.get_xlim(), original_xlim)
        self.assertEqual(self.graph.axes.get_ylim(), original_ylim)
        self.assertEqual(len(self.graph.axes.lines), 4)
        self.assertEqual(list(self.graph.axes.lines[0].get_ydata()), [0, 1])
        self.assertEqual(list(self.graph.axes.lines[3].get_xdata()), [0, 1])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reference_lines.svg"
            with patch("graph_window.filedialog.asksaveasfilename", return_value=str(path)):
                self.graph.export()
            self.assertIn("stroke-dasharray", path.read_text(encoding="utf-8"))
        self.graph.transpose.set(True)
        self.graph.apply()
        self.wait_ready()
        self.assertEqual(list(self.graph.axes.lines[0].get_xdata()), [0.5, 0.5])
        self.assertEqual(list(self.graph.axes.lines[3].get_ydata()), [0.25, 0.25])
        self.graph.refresh()
        self.wait_ready()
        self.assertEqual(len(self.graph.axes.lines), 4)
        self.graph.reference_x.set("")
        self.graph.reference_y.set("")
        self.graph.apply()
        self.wait_ready()
        self.assertEqual(len(self.graph.axes.lines), 0)

    def test_transpose_hover_and_export_include_source(self):
        self.graph.transpose.set(True)
        self.graph.apply()
        self.wait_ready()
        self.assertEqual(self.graph.axes.images[0].get_array().shape, (3, 2, 4))
        self.graph._hover(SimpleNamespace(inaxes=self.graph.axes, xdata=1.0, ydata=2.0))
        self.assertIn("(1, 2, 2)", self.graph.hover.cget("text"))
        self.assertIn("100.0", self.graph.hover.cget("text"))
        with Image.open(io.BytesIO(self.graph.image_bytes())) as image:
            self.assertGreater(image.width, 500)
        with tempfile.TemporaryDirectory() as folder:
            for ext in ("png", "svg", "pdf"):
                path = Path(folder) / f"plot.{ext}"
                with patch("graph_window.filedialog.asksaveasfilename", return_value=str(path)):
                    self.graph.export()
                self.assertGreater(path.stat().st_size, 100)
        with patch("graph_window.copy_png") as copy:
            self.graph.copy_image()
            self.assertTrue(copy.call_args.args[0].startswith(b"\x89PNG"))

    def test_frozen_snapshot_and_manual_range_survive_page_change(self):
        self.graph.follow.set(False)
        self.graph._follow_changed()
        self.current = (1, "other", (), np.full((3, 4), 8.0), "other.hdf")
        self.graph.source_changed()
        self.assertEqual(self.graph.snapshot[1], "data")
        self.graph.range_mode.set("Manual")
        self.graph.minimum.set("1")
        self.graph.maximum.set("1000")
        self.graph.follow.set(True)
        self.graph._follow_changed()
        self.wait_ready()
        self.assertEqual(self.graph.rendered_snapshot[1], "other")
        self.assertEqual(self.graph.maximum.get(), "1000")

    def test_old_worker_cannot_replace_new_source(self):
        self.graph.apply()
        self.current = (1, "newest", (), np.ones((5, 3)), "new.hdf")
        self.graph.source_changed()
        self.assertFalse(self.graph._ready)
        self.wait_ready()
        self.assertEqual(self.graph.rendered_snapshot[1], "newest")
        self.assertEqual(self.graph.axes.images[0].get_array().shape, (5, 3, 4))

    def test_invalid_view_disables_copy_and_clears_plot(self):
        self.current = (1, "text", (), np.array(["bad"]), "sample.hdf")
        self.graph.refresh()
        self.assertFalse(self.graph._ready)
        self.assertEqual(self.graph.figure.axes, [])
        with self.assertRaises(ValueError):
            self.graph.image_bytes()


class AppGraphTests(HiddenTkTestCase):
    def test_current_slice_contains_unsaved_edits_and_independent_snapshot(self):
        app = App()
        self.addCleanup(app.root.destroy)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.hdf"
            with h5py.File(path, "w") as hdf:
                hdf["data"] = np.arange(24.0).reshape(2, 3, 4)
            app._open_file(str(path))
            self.addCleanup(app.hdf.close)
            app._on_dataset_selected("data")
            app.table_panel._dim_step(2, 1)
            app.table_panel._sheet.set_cell_data(0, 2, 999.0)
            app.table_panel._on_sheet_modified()
            snapshot = app._graph_snapshot()
            self.assertEqual(snapshot[2], (1,))
            self.assertEqual(snapshot[3][0, 2], 999.0)
            app.hdf.read_data("data")[0, 2, 1] = 111.0
            self.assertEqual(snapshot[3][0, 2], 999.0)
            self.assertEqual(
                app._statistics_menu.entrycget(app._graph_menu_index, "state"), "normal"
            )
            with h5py.File(path, "r") as hdf:
                self.assertEqual(hdf["data"][0, 2, 1], 9.0)
            app.root.update()
            app.hdf.close()


if __name__ == "__main__":
    unittest.main()
