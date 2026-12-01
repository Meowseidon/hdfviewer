import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from matplotlib.colors import to_rgba
from tk_support import HiddenTkTestCase

import theme
from app import App
from graph_window import GraphWindow
from i18n import set_language
from localized_ui import ttk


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

    def test_switching_repaints_windows_tree_table_and_summary(self):
        root = self.app.root
        panel = self.app.table_panel
        style = ttk.Style(root)
        with patch("theme.detect_system_theme", return_value="light"):
            theme.set_mode("system")
        light = theme.palette()
        self.assertEqual(str(root.cget("background")), light.window)
        self.assertEqual(style.lookup("Treeview", "background"), light.surface)
        self.assertEqual(panel._sheet.ops["table_bg"], "#FFFFFF")
        self.assertEqual(str(panel._info_view._canvas.cget("bg")), light.surface)

        with patch("theme.detect_system_theme", return_value="dark"):
            theme.set_mode("system")
        dark = theme.palette()
        self.assertEqual(theme.get_theme(), "dark")
        self.assertEqual(str(root.cget("background")), dark.window)
        self.assertEqual(style.lookup("Treeview", "background"), dark.surface)
        self.assertEqual(style.lookup("TLabel", "foreground"), dark.foreground)
        self.assertEqual(panel._sheet.ops["table_bg"], dark.surface)
        self.assertEqual(str(panel._info_view._canvas.cget("bg")), dark.surface)
        self.assertEqual(self.app._theme_var.get(), "system")

        bar = next(child for child in root.winfo_children() if child.winfo_class() == "TFrame")
        buttons = [child for child in bar.winfo_children() if child.winfo_class() == "Menubutton"]
        self.assertEqual(len(buttons), 5)
        self.assertEqual([str(button.cget("background")) for button in buttons], [dark.window] * 5)
        # Tk's Menubutton only posts a menu that is its own descendant.
        for button in buttons:
            menu = root.nametowidget(button.cget("menu"))
            self.assertEqual(menu.winfo_parent(), button._w)
        file_menu = root.nametowidget(buttons[0].cget("menu"))
        self.assertEqual(str(file_menu.cget("background")), dark.surface)
        self.assertEqual(str(file_menu.cget("foreground")), dark.foreground)
        set_language("zh_CN")
        self.assertEqual(buttons[0].cget("text"), "文件")
        set_language("en")
        self.assertEqual(buttons[0].cget("text"), "File")

        theme.set_mode("light")
        self.assertEqual(str(root.cget("background")), light.window)
        self.assertEqual(panel._sheet.ops["table_bg"], "#FFFFFF")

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
