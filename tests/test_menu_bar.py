from types import SimpleNamespace
from unittest.mock import patch

from tk_support import HiddenTkTestCase

import theme
from app import App
from i18n import set_language
from localized_ui import tk


class MenuBarTests(HiddenTkTestCase):
    def setUp(self):
        super().setUp()
        self.app = App()
        self.bar = self.app._menubar
        self.previous_mode = theme.get_mode()
        self.addCleanup(theme.set_mode, self.previous_mode)
        self.addCleanup(self.cleanup_app)

    def cleanup_app(self):
        self.bar.close()
        self.app._cancel_background_tasks()
        self.app.hdf.close()
        for callback in self.app.root.tk.call("after", "info"):
            self.app.root.tk.call("after", "cancel", callback)
        self.app.root.destroy()

    def key(self, key):
        self.assertEqual(self.bar._navigate(SimpleNamespace(keysym=key)), "break")

    def test_f10_arrows_skip_disabled_items_wrap_and_escape_restores_focus(self):
        entry = tk.Entry(self.app.root)
        with (
            patch.object(self.app.root, "focus_get", return_value=entry),
            patch.object(entry, "focus_set") as restore,
        ):
            self.assertEqual(self.bar._toggle(), "break")
            self.assertEqual(self.bar.current, 0)
            self.assertEqual(self.bar.active, 0)
            self.key("Right")
            self.assertEqual(self.bar.current, 1)
            self.key("Right")
            self.assertEqual(self.bar.current, 2)
            self.assertIsNone(self.bar.active)  # No Dataset: all statistics commands disabled.
            self.key("Left")
            self.key("Left")
            self.key("Left")
            self.assertEqual(self.bar.current, 4)
            self.key("Escape")
            self.assertIsNone(self.bar.popup)
            restore.assert_called_once()

    def test_keyboard_invokes_commands_and_disabled_commands_are_ignored(self):
        menu = self.bar.entries[0][1]
        calls = []
        menu.entryconfigure(0, command=lambda: calls.append("open"))
        menu.entryconfigure(1, state="disabled", command=lambda: calls.append("save"))
        self.bar.open(0)
        self.key("Down")
        self.assertEqual(self.bar.active, 2)
        self.bar._invoke(1)
        self.assertEqual(calls, [])
        self.assertIsNotNone(self.bar.popup)
        self.key("Home")
        self.key("Return")
        self.assertEqual(calls, ["open"])
        self.assertIsNone(self.bar.popup)
        self.bar.open(0)
        self.key("End")
        self.assertEqual(self.bar.active, menu.index("end"))

    def test_visible_menu_follows_theme_and_language_and_radio_selection(self):
        self.bar.open(4)
        theme.set_mode("dark")
        self.assertEqual(str(self.bar.cget("bg")), theme.palette().window)
        self.assertEqual(self.bar.items[0][1][1].cget("text"), "Follow System")
        set_language("zh_CN")
        self.assertEqual(self.bar.items[0][1][1].cget("text"), "跟随系统")
        for row, widgets, disabled in self.bar.items.values():
            self.assertIn(
                str(row.cget("bg")), (theme.palette().surface, theme.palette().selection_bg)
            )
            self.assertFalse(disabled)
            self.assertEqual(str(widgets[1].cget("fg")), theme.palette().foreground)
        self.assertEqual(self.bar.items[2][1][0].cget("text"), "●")
        theme.set_mode("light")
        self.assertEqual(self.bar.items[1][1][0].cget("text"), "●")

    def test_mouse_switch_and_alt_shortcut_share_keyboard_menu_state(self):
        self.bar._open_key(0)
        self.bar._hover(1)
        self.assertEqual(self.bar.current, 1)
        self.bar._click_button(1)
        self.assertIsNone(self.bar.popup)
        self.bar._key_pressed(SimpleNamespace(keysym="Alt_L"))
        self.bar._alt_released(None)
        self.assertEqual(self.bar.current, 0)
        self.bar._key_pressed(SimpleNamespace(keysym="f"))
        self.bar._alt_released(None)
        self.assertEqual(self.bar.current, 0)

    def test_empty_previous_focus_falls_back_to_root_and_alt_f4_uses_close_protocol(self):
        calls = []
        self.app.root.protocol("WM_DELETE_WINDOW", lambda: calls.append("close"))
        with (
            patch.object(self.app.root, "focus_get", return_value=None),
            patch.object(self.app.root, "focus_set") as focus,
        ):
            self.bar.open(0)
            self.bar.close()
            focus.assert_called_once()
        self.assertEqual(self.bar._close_window(), "break")
        self.assertEqual(calls, ["close"])
