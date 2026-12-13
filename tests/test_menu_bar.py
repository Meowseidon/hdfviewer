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

    def test_dark_tree_popup_uses_flat_labels_and_skips_disabled_commands(self):
        theme.set_mode("dark")
        set_language("zh_CN")
        panel = self.app.tree_panel
        popup = panel._context_popup
        tree = panel.tree
        node = tree.insert("", "end", text="data", tags=("data", "dataset"))
        calls = []
        panel._on_copy_path = lambda *args: calls.append(args)
        with (
            patch.object(tree, "identify_row", return_value=node),
            patch.object(panel, "_can_paste", return_value=False),
            patch.object(popup, "_native_popup") as native,
        ):
            panel._show_context_menu(SimpleNamespace(y=1, x_root=10, y_root=10))
        native.assert_not_called()
        self.assertIs(self.app.root.grab_current(), popup.popup)
        self.assertEqual(str(popup.popup.cget("bg")), theme.palette().border)
        _, (_, label, shortcut), disabled = popup.items[panel._copy_path_index]
        self.assertFalse(disabled)
        self.assertEqual(label.cget("text"), "复制相对路径")
        self.assertEqual(shortcut.cget("text"), "Ctrl+Shift+C")
        for widget in (label, shortcut):
            self.assertEqual(str(widget.cget("fg")), theme.palette().foreground)
            self.assertEqual(str(widget.cget("bg")), theme.palette().surface)
        _, widgets, disabled = popup.items[panel._paste_index]
        self.assertTrue(disabled)
        for widget in widgets:
            self.assertEqual(str(widget.cget("fg")), theme.palette().muted)
            self.assertEqual(str(widget.cget("state")), "normal")
        popup._invoke(panel._paste_index)
        self.assertIsNotNone(popup.popup)
        popup._activate(panel._copy_path_index)
        popup._navigate(SimpleNamespace(keysym="Down"))
        self.assertEqual(popup.active, panel._new_group_index)
        popup._navigate(SimpleNamespace(keysym="Up"))
        popup._navigate(SimpleNamespace(keysym="Return"))
        self.assertEqual(calls, [("data", "dataset")])
        self.assertIsNone(self.app.root.grab_current())

    def test_context_popup_placement_dismissal_and_native_light_menu(self):
        theme.set_mode("dark")
        panel = self.app.tree_panel
        popup = panel._context_popup
        with patch("menu_bar._work_area", return_value=(-800, 0, 0, 600)):
            panel._context_menu.tk_popup(-5, 590)
        window = popup.popup
        self.assertTrue(
            window.geometry().endswith(
                f"+{-window.winfo_reqwidth()}+{590 - window.winfo_reqheight()}"
            )
        )
        with patch.object(self.app.root, "focus_set") as restore:
            restore.side_effect = lambda: self.assertTrue(window.winfo_exists())
            popup._navigate(SimpleNamespace(keysym="Escape"))
            restore.assert_called_once()
        self.assertIsNone(popup.popup)
        panel._context_menu.tk_popup(20, 20)
        popup._outside_click(SimpleNamespace(widget=popup.popup))
        self.assertIsNone(popup.popup)
        panel._context_menu.tk_popup(20, 20)
        theme.set_mode("light")
        self.assertIsNone(self.app.root.grab_current())
        with patch.object(popup, "_native_popup") as native:
            panel._context_menu.tk_popup(23, 45)
            native.assert_called_once_with(23, 45, "")

    def test_sheet_context_menus_read_current_entries_after_rebuild(self):
        theme.set_mode("dark")
        table = self.app.table_panel._sheet.MT
        for menu in (
            table.rc_popup_menu,
            table.CH.ch_rc_popup_menu,
            table.RI.ri_rc_popup_menu,
            table.empty_rc_popup_menu,
        ):
            calls = []
            for text in ("First", "Second"):
                menu.delete(0, "end")
                menu.add_command(label=text, command=lambda t=text: calls.append(t))
                menu.tk_popup(15, 25)
                popup = menu.tk_popup.__self__
                self.assertEqual(popup.items[0][1][1].cget("text"), text)
                popup._invoke(0)
            self.assertEqual(calls, ["First", "Second"])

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
