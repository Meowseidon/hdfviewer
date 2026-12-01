import tkinter as tk
from unittest.mock import patch

from tk_support import HiddenTkTestCase

from app import App
from info_view import InfoView


def rows(count):
    return [(f"Label {index}", str(index), None, None) for index in range(count)]


class InfoViewActivationTests(HiddenTkTestCase):
    def test_double_click_activates_rows_that_point_at_a_dataset(self):
        root = tk.Tk()
        self.addCleanup(root.destroy)
        activated = []
        view = InfoView(root, on_activate=activated.append)
        view.pack(fill="both", expand=True)
        view.set_content(
            [
                ("Total groups:", "4", None, None),
                (
                    "Thread count:",
                    "16",
                    "(2, 2, 4)",
                    None,
                    False,
                    "Input/Acceleration/ProcessorNum",
                ),
            ]
        )
        root.update()
        labels = [w for w in view._inner.winfo_children() if isinstance(w, tk.Label)]
        by_text = {str(widget.cget("text")): widget for widget in labels}
        self.assertEqual(str(by_text["Total groups:"].cget("cursor")), "")
        self.assertEqual(str(by_text["Thread count:"].cget("cursor")), "hand2")
        self.assertEqual(str(by_text["16"].cget("cursor")), "hand2")
        # Tk refuses to synthesize Double events, so check the binding exists
        # and exercise the handler it calls.
        self.assertTrue(by_text["Thread count:"].bind("<Double-Button-1>"))
        view._activate("Input/Acceleration/ProcessorNum")
        self.assertEqual(activated, ["Input/Acceleration/ProcessorNum"])


class InfoViewScrollbarTests(HiddenTkTestCase):
    def setUp(self):
        super().setUp()
        self.app = App()
        self.addCleanup(self._cleanup, self.app)
        self.panel = self.app.table_panel
        self.view = self.panel._info_view

    @staticmethod
    def _cleanup(app):
        app.hdf.close()
        app.root.destroy()

    def test_table_scrollbars_are_hidden_while_the_summary_is_shown(self):
        self.assertTrue(self.panel._info_visible)
        for bar in self.panel._virtual_scroll.bars:
            self.assertEqual(bar.grid_info(), {})

        self.panel._hide_placeholder()
        self.assertFalse(self.panel._info_visible)
        for bar in self.panel._virtual_scroll.bars:
            self.assertNotEqual(bar.grid_info(), {})

    def test_scrollbar_appears_only_when_content_overflows(self):
        # Hidden test windows never receive a real layout, so apply the
        # visible canvas height the window manager would give the canvas.
        with patch.object(self.view._canvas, "winfo_height", return_value=200):
            for content, visible in ((rows(2), False), (rows(40), True), (rows(2), False)):
                self.view.set_content(content)
                self.app.root.update()
                self.view._sync_scrollbar()
                self.assertEqual(self.view._scrollbar_visible, visible)
                self.assertEqual(self.view._scrollbar.grid_info() == {}, not visible)


if __name__ == "__main__":
    import unittest

    unittest.main()
