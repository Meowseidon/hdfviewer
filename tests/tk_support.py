"""Keep real Tk widgets and their event loop, without mapping test windows."""

import gc
import tkinter as tk
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from i18n import get_language, set_language


class HiddenTkTestCase(unittest.TestCase):
    def setUp(self):
        super().setUp()
        previous_language = get_language()
        set_language("en")
        self.addCleanup(set_language, previous_language)
        self._mapped_windows = []
        self.addCleanup(self._assert_no_mapped_windows)
        # Collect destroyed Tk/Matplotlib cycles on the owning thread. A later
        # statistics worker must not run Image finalizers from an earlier test.
        self.addCleanup(gc.collect)
        stack = ExitStack()
        self.addCleanup(stack.close)
        root_init = tk.Tk.__init__
        toplevel_init = tk.Toplevel.__init__

        def record_map(event):
            if isinstance(event.widget, (tk.Tk, tk.Toplevel)):
                self._mapped_windows.append(str(event.widget))

        def hidden_root(window, *args, **kwargs):
            root_init(window, *args, **kwargs)
            # Withdraw before DnD loading or App/widget construction can flush
            # idle layout events and show the root window.
            window.withdraw()
            window.bind_all("<Map>", record_map, add="+")

        def hidden_toplevel(window, *args, **kwargs):
            toplevel_init(window, *args, **kwargs)
            window.withdraw()

        stack.enter_context(patch.object(tk.Tk, "__init__", hidden_root))
        stack.enter_context(patch.object(tk.Toplevel, "__init__", hidden_toplevel))
        # Search and statistics deliberately reopen existing windows. Preserve
        # their widget updates while keeping both Tk method aliases withdrawn.
        stack.enter_context(patch.object(tk.Wm, "deiconify", tk.Wm.wm_withdraw))
        stack.enter_context(patch.object(tk.Wm, "wm_deiconify", tk.Wm.wm_withdraw))

    def _assert_no_mapped_windows(self):
        self.assertEqual(self._mapped_windows, [], "A test displayed a Tk window")
