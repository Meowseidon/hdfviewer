import tkinter as tk
import unittest

from tk_support import HiddenTkTestCase

from app import App
from statistics_window import StatisticsWindow


class HiddenTkTests(HiddenTkTestCase):
    def test_windows_stay_withdrawn_when_created_and_reopened(self):
        root = tk.Tk()
        self.addCleanup(root.destroy)
        child = tk.Toplevel(root)
        tk.Button(child, text="Real widget").pack()
        for window in (root, child):
            self.assertEqual(window.state(), "withdrawn")
            window.deiconify()
            window.wm_deiconify()
        callbacks = []
        root.after(0, lambda: callbacks.append("event loop ran"))
        root.update()
        self.assertEqual(callbacks, ["event loop ran"])
        for window in (root, child):
            self.assertFalse(window.winfo_ismapped())
            self.assertEqual(window.state(), "withdrawn")

    def test_real_app_search_and_statistics_stay_hidden(self):
        app = App()
        self.addCleanup(app.root.destroy)
        self.assertEqual(app.root.state(), "withdrawn")
        app._show_find()
        find = app._find_window
        app._show_find()  # Reuse explicitly calls deiconify/lift/focus_set.
        self.assertIs(app._find_window, find)
        stats = app._get_statistics_window()
        self.assertIsInstance(stats, StatisticsWindow)
        stats.show_running("/data", "page", ())
        stats.show_result("/data", "page", (), {"total": 4})
        self.assertIs(app._get_statistics_window(), stats)
        app.root.update()
        for window in (app.root, find.window, stats.window):
            self.assertFalse(window.winfo_ismapped())
            self.assertEqual(window.state(), "withdrawn")


if __name__ == "__main__":
    unittest.main()
