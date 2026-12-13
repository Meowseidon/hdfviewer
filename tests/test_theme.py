import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from matplotlib.colors import to_rgba
from tk_support import HiddenTkTestCase

import theme
from app import App
from graph_window import GraphWindow
from i18n import set_language
from localized_ui import tk, ttk


class ThemePreferenceTests(unittest.TestCase):
    def setUp(self):
        self.previous_mode = theme.get_mode()
        self.addCleanup(theme.set_mode, self.previous_mode)

    def test_theme_round_trip_preserves_other_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text('{"language": "en", "other": 7}', encoding="utf-8")
            with (
                patch("i18n.settings_path", return_value=path),
                patch("theme.detect_system_theme", return_value="dark"),
            ):
                theme.load_theme()
                self.assertEqual(theme.get_mode(), "system")
                self.assertEqual(theme.get_theme(), "dark")
                theme.set_mode("light", persist=True)
                settings = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(settings["theme"], "light")
                self.assertEqual(settings["language"], "en")
                self.assertEqual(settings["other"], 7)
                theme.load_theme()
                self.assertEqual(theme.get_mode(), "light")
                self.assertEqual(theme.get_theme(), "light")

    def test_missing_or_unknown_theme_follows_the_system(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            with patch("i18n.settings_path", return_value=path):
                for content in ("{broken", "[]", '{"theme": "blue"}', "{}"):
                    path.write_text(content, encoding="utf-8")
                    with patch("theme.detect_system_theme", return_value="light"):
                        theme.load_theme()
                    self.assertEqual(theme.get_mode(), "system")
                    self.assertEqual(theme.get_theme(), "light")

    def test_system_mode_rechecks_detection(self):
        with patch("theme.detect_system_theme", return_value="light"):
            theme.set_mode("system")
        self.assertEqual(theme.get_mode(), "system")
        self.assertEqual(theme.get_theme(), "light")
        with patch("theme.detect_system_theme", return_value="dark"):
            theme.set_mode("system")
        self.assertEqual(theme.get_theme(), "dark")
        theme.set_mode("light")
        self.assertEqual(theme.get_theme(), "light")


class ThemeLifetimeTests(HiddenTkTestCase):
    def test_destroying_root_cancels_system_theme_poll(self):
        root = tk.Tk()
        theme.init(root)
        watch = theme._watch_id
        self.assertIn(watch, root.tk.call("after", "info"))
        root.destroy()
        self.assertNotIn(watch, root.tk.call("after", "info"))
        self.assertIsNone(theme._watch_root)
        self.assertIsNone(theme._root)


class ThemeUiTests(HiddenTkTestCase):
    def setUp(self):
        super().setUp()
        self.previous_mode = theme.get_mode()
        self.addCleanup(theme.set_mode, self.previous_mode)
        with patch("theme.detect_system_theme", return_value="light"):
            theme.set_mode("system")
        self.app = App()
        self.addCleanup(self._cleanup_app)

    def _cleanup_app(self):
        self.app.hdf.close()
        for callback in self.app.root.tk.call("after", "info"):
            self.app.root.tk.call("after", "cancel", callback)
        self.app.root.destroy()

    def test_switching_repaints_windows_tree_table_and_placeholder(self):
        root = self.app.root
        panel = self.app.table_panel
        style = ttk.Style(root)
        with patch("theme.detect_system_theme", return_value="light"):
            theme.set_mode("system")
        light = theme.palette()
        self.assertEqual(str(root.cget("background")), light.window)
        self.assertEqual(style.lookup("Treeview", "background"), light.surface)
        self.assertEqual(panel._sheet.ops["table_bg"], "#FFFFFF")
        self.assertEqual(style.lookup("Placeholder.TLabel", "background"), light.surface)

        with patch("theme.detect_system_theme", return_value="dark"):
            theme.set_mode("system")
        dark = theme.palette()
        self.assertEqual(theme.get_theme(), "dark")
        self.assertEqual(str(root.cget("background")), dark.window)
        self.assertEqual(style.lookup("Treeview", "background"), dark.surface)
        self.assertEqual(style.lookup("TLabel", "foreground"), dark.foreground)
        self.assertEqual(panel._sheet.ops["table_bg"], dark.surface)
        self.assertEqual(style.lookup("Placeholder.TLabel", "background"), dark.surface)
        self.assertEqual(self.app._theme_var.get(), "system")

        bar = self.app._menubar
        self.assertEqual(str(root.cget("menu")), "")
        self.assertEqual(len(bar.entries), 5)
        self.assertEqual(str(bar.cget("bg")), dark.window)
        file_menu = bar.entries[0][1]
        self.assertEqual(str(file_menu.cget("background")), dark.surface)
        self.assertEqual(str(file_menu.cget("foreground")), dark.foreground)
        set_language("zh_CN")
        self.assertEqual(bar.entries[0][2].cget("text"), "文件")
        set_language("en")
        self.assertEqual(bar.entries[0][2].cget("text"), "File")

        theme.set_mode("light")
        self.assertEqual(str(root.cget("background")), light.window)
        self.assertEqual(panel._sheet.ops["table_bg"], "#FFFFFF")

    def test_placeholder_replaces_table_and_scrollbars_until_dataset_is_selected(self):
        panel = self.app.table_panel
        table_widgets = (panel._sheet, *panel._virtual_scroll.bars)

        def check_layout(show_table):
            self.assertEqual(panel._placeholder.winfo_manager(), "" if show_table else "grid")
            for widget in table_widgets:
                self.assertEqual(widget.winfo_manager(), "grid" if show_table else "")

        check_layout(False)
        set_language("zh_CN")
        self.assertIn("尚未打开数据集", panel._placeholder.cget("text"))
        set_language("en")
        self.assertIn("Select a Dataset", panel._placeholder.cget("text"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.h5"
            with h5py.File(path, "w") as hdf:
                hdf["matrix"] = np.arange(6).reshape(2, 3)
            self.app._open_file(str(path))
            try:
                check_layout(False)
                self.app._on_dataset_selected("matrix")
                check_layout(True)
                panel._sheet.set_cell_data(0, 0, 42)
                panel._on_sheet_modified()
                for mode in ("dark", "light"):
                    theme.set_mode(mode)
                    check_layout(True)
                    self.assertEqual(panel._sheet.get_cell_data(0, 0), 42)
                    self.assertTrue(panel.is_dirty)
                panel.clear()
                check_layout(False)
                self.app._on_dataset_selected("matrix")
                check_layout(True)
                self.assertEqual(panel._sheet.get_cell_data(0, 0), 42)
            finally:
                self.app.hdf.close()

    def test_cached_combobox_popdown_repaints_without_changing_selection(self):
        root = self.app.root
        if root.tk.call("tk", "windowingsystem") == "aqua":
            self.skipTest("macOS uses a native combobox popup")
        theme.set_mode("light")
        value = tk.StringVar(root, "Linear")
        combo = ttk.Combobox(root, textvariable=value, values=("Linear", "Log10"))
        popdown = str(root.tk.call("ttk::combobox::PopdownWindow", str(combo)))
        root.tk.call("ttk::combobox::ConfigureListbox", str(combo))
        listbox = popdown + ".f.l"
        root.tk.call(listbox, "selection", "set", 1)
        for mode in ("dark", "light", "dark"):
            theme.set_mode(mode)
            colors = theme.palette()
            for option, expected in (
                ("background", colors.surface),
                ("foreground", colors.foreground),
                ("selectbackground", colors.accent),
                ("selectforeground", colors.accent_foreground),
            ):
                self.assertEqual(root.tk.call(listbox, "cget", "-" + option), expected)
            self.assertEqual(value.get(), "Linear")
            self.assertEqual(root.tk.call(listbox, "curselection"), (0, 1))

    def test_switching_does_not_create_unused_combobox_popdowns(self):
        combo = ttk.Combobox(self.app.root, values=("a", "b"))
        theme.set_mode("dark")
        self.assertFalse(combo.tk.call("winfo", "exists", str(combo) + ".popdown"))

    def test_graph_figure_repaints_with_the_theme(self):
        with patch("theme.detect_system_theme", return_value="light"):
            theme.set_mode("system")
        snapshot = (0, "data", (), np.array([[1.0, 2.0]]), "sample.hdf")
        graph = GraphWindow(self.app.root, lambda: snapshot)
        self.addCleanup(graph.close)
        deadline = time.monotonic() + 10
        while not graph._ready and time.monotonic() < deadline:
            self.app.root.update()
            time.sleep(0.01)
        self.assertTrue(graph._ready, graph.status.cget("text"))
        light = theme.palette()
        self.assertEqual(graph.figure.get_facecolor(), to_rgba(light.surface))
        self.assertEqual(graph.axes.get_facecolor(), to_rgba(light.surface))

        with patch("theme.detect_system_theme", return_value="dark"):
            theme.set_mode("system")
        dark = theme.palette()
        self.assertEqual(graph.figure.get_facecolor(), to_rgba(dark.surface))
        self.assertEqual(graph.axes.get_facecolor(), to_rgba(dark.surface))
        self.assertEqual(graph.axes.xaxis.label.get_color(), dark.foreground)
        graph.reference_x.set("0.5")
        graph.apply()
        deadline = time.monotonic() + 10
        while not graph._ready and time.monotonic() < deadline:
            self.app.root.update()
            time.sleep(0.01)
        self.assertEqual(graph.axes.lines[0].get_color(), dark.graph_line)
        theme.set_mode("light")
        self.assertEqual(graph.axes.lines[0].get_color(), light.graph_line)
        self.assertTrue(graph.image_bytes().startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
