"""Palette-aware menu bar and popups with Tk keyboard/focus handling.

Keep commands and their state in the existing localized Menu models. Render
popups with Tk widgets so Windows' native popup loop cannot swallow lateral
navigation between detached menu buttons.
"""

import tkinter as tk

from i18n import render, subscribe
from theme import palette, subscribe_theme


class MenuBar(tk.Frame):
    def __init__(self, root):
        super().__init__(root, borderwidth=0)
        self.root = root
        self.entries = []
        self.popup = None
        self.current = None
        self.active = None
        self.previous_focus = None
        self.items = {}
        self._alt_only = False
        root.bind("<F10>", self._toggle, add="+")
        root.bind("<Alt-F4>", self._close_window, add="+")
        root.bind("<KeyPress>", self._key_pressed, add="+")
        root.bind("<KeyRelease-Alt_L>", self._alt_released, add="+")
        for index, key in enumerate(("f", "s", "t", "l", "a")):
            root.bind(f"<Alt-{key}>", lambda e, i=index: self._open_key(i), add="+")
        subscribe(self._refresh)
        subscribe_theme(self._refresh)
        self._refresh()

    def add_cascade(self, *, label, menu, underline=0):
        index = len(self.entries)
        button = tk.Label(self, padx=9, pady=4, takefocus=False)
        self.entries.append((label, menu, button, underline))
        button.pack(side="left")
        button.bind("<Button-1>", lambda e: self._click_button(index))
        button.bind("<Enter>", lambda e: self._hover(index))
        self._refresh()

    def _refresh(self):
        if not self.winfo_exists():
            return
        colors = palette()
        self.configure(bg=colors.window)
        for index, (label, _menu, button, underline) in enumerate(self.entries):
            button.configure(
                text=render(label),
                underline=underline,
                bg=colors.selection_bg if index == self.current else colors.window,
                fg=colors.foreground,
            )
        if self.popup is not None:
            self._render_popup()

    def _key_pressed(self, event):
        self._alt_only = event.keysym in ("Alt_L", "Alt_R")

    def _close_window(self, _event=None):
        self._alt_only = False
        self.close()
        # A custom bar has no native menu system to handle this shortcut.
        callback = self.root.protocol("WM_DELETE_WINDOW")
        if callback:
            self.root.tk.call(callback)
        return "break"

    def _alt_released(self, _event):
        if self._alt_only:
            self._alt_only = False
            return self._toggle()

    def _toggle(self, _event=None):
        if self.popup is not None:
            self.close()
        elif self.entries:
            self.open(0)
        return "break"

    def _open_key(self, index):
        self._alt_only = False
        if index < len(self.entries):
            self.open(index)
        return "break"

    def _click_button(self, index):
        if self.current == index:
            self.close()
        else:
            self.open(index)
        return "break"

    def _hover(self, index):
        if self.popup is not None and self.current != index:
            self.open(index)

    def open(self, index):
        if self.popup is None:
            self.previous_focus = self.root.focus_get()
            self.popup = tk.Toplevel(self.root)
            self.popup.withdraw()
            self.popup.overrideredirect(True)
            self.popup.transient(self.root)
            self.popup.bind("<KeyPress>", self._navigate)
            self.popup.bind("<Button-1>", self._outside_click)
            self.popup.bind("<Motion>", self._motion)
            self.popup.bind("<FocusOut>", self._focus_out)
        self.current = index
        self.active = None
        self._render_popup()
        self.popup.deiconify()
        self.popup.lift()
        self.popup.grab_set()
        self.popup.focus_set()
        self._move(1)
        self._refresh_buttons()

    def _render_popup(self):
        colors = palette()
        popup = self.popup
        for child in popup.winfo_children():
            child.destroy()
        popup.configure(bg=colors.border, padx=1, pady=1)
        self.items = {}
        menu = self.entries[self.current][1]
        end = menu.index("end")
        for index in range(0 if not menu.cget("tearoff") else 1, end + 1 if end is not None else 0):
            if menu.type(index) == "separator":
                tk.Frame(popup, height=1, bg=colors.border).pack(fill="x", pady=3)
                continue
            disabled = str(menu.entrycget(index, "state")) == "disabled"
            marker = ""
            if menu.type(index) in ("radiobutton", "checkbutton"):
                value = str(menu.getvar(str(menu.entrycget(index, "variable"))))
                selected = menu.entrycget(
                    index, "value" if menu.type(index) == "radiobutton" else "onvalue"
                )
                marker = "●" if value == str(selected) else ""
            row = tk.Frame(popup, bg=colors.surface)
            row.pack(fill="x")
            widgets = [
                tk.Label(row, text=marker, width=2),
                tk.Label(
                    row,
                    text=render(menu._labels.get(index, menu.entrycget(index, "label"))),
                    anchor="w",
                ),
                tk.Label(row, text=menu.entrycget(index, "accelerator"), anchor="e", padx=18),
            ]
            widgets[0].pack(side="left")
            widgets[2].pack(side="right")
            widgets[1].pack(side="left", fill="x", expand=True)
            self.items[index] = (row, widgets, disabled)
            for widget in (row, *widgets):
                widget.bind("<Enter>", lambda e, i=index: self._activate(i))
                widget.bind("<Button-1>", lambda e, i=index: self._invoke(i))
        self._paint_items()
        popup.update_idletasks()
        button = self.entries[self.current][2]
        x = min(button.winfo_rootx(), popup.winfo_screenwidth() - popup.winfo_reqwidth())
        y = button.winfo_rooty() + button.winfo_height()
        popup.geometry(f"+{max(0, x)}+{y}")

    def _refresh_buttons(self):
        colors = palette()
        for index, (_label, _menu, button, _underline) in enumerate(self.entries):
            button.configure(bg=colors.selection_bg if index == self.current else colors.window)

    def _paint_items(self):
        colors = palette()
        for index, (row, widgets, disabled) in self.items.items():
            bg = colors.selection_bg if index == self.active and not disabled else colors.surface
            row.configure(bg=bg)
            for widget in widgets:
                widget.configure(bg=bg, fg=colors.muted if disabled else colors.foreground, pady=3)

    def _activate(self, index):
        if not self.items[index][2]:
            self.active = index
            self._paint_items()

    def _move(self, step):
        enabled = [index for index, item in self.items.items() if not item[2]]
        if enabled:
            offset = (
                enabled.index(self.active) if self.active in enabled else (-1 if step > 0 else 0)
            )
            self._activate(enabled[(offset + step) % len(enabled)])

    def _navigate(self, event):
        key = event.keysym
        self._alt_only = False
        if key in ("Left", "Right"):
            self.open((self.current + (1 if key == "Right" else -1)) % len(self.entries))
        elif key in ("Up", "Down"):
            self._move(1 if key == "Down" else -1)
        elif key in ("Return", "space") and self.active is not None:
            self._invoke(self.active)
        elif key in ("Escape", "F10", "Alt_L", "Alt_R"):
            self.close()
        elif key in ("Home", "End"):
            self.active = None
            self._move(1 if key == "Home" else -1)
        return "break"

    def _invoke(self, index):
        menu = self.entries[self.current][1]
        disabled = str(menu.entrycget(index, "state")) == "disabled"
        if not disabled:
            self.close()
            menu.invoke(index)
        return "break"

    def _button_at(self, event):
        for index, (_label, _menu, button, _underline) in enumerate(self.entries):
            x, y = button.winfo_rootx(), button.winfo_rooty()
            if (
                x <= event.x_root < x + button.winfo_width()
                and y <= event.y_root < y + button.winfo_height()
            ):
                return index
        return None

    def _motion(self, event):
        index = self._button_at(event)
        if index is not None:
            self._hover(index)

    def _outside_click(self, event):
        index = self._button_at(event)
        if index is not None:
            return self._click_button(index)
        if event.widget is self.popup:
            self.close()
        return "break"

    def _focus_out(self, _event):
        if self.popup is not None:
            focus = self.root.focus_get()
            if focus is None or focus.winfo_toplevel() is not self.popup:
                self.close(restore_focus=False)

    def close(self, *, restore_focus=True):
        popup, self.popup = self.popup, None
        self.current = self.active = None
        if popup is not None:
            popup.grab_release()
            popup.destroy()
        if restore_focus:
            target = self.previous_focus
            if target is None or not target.winfo_exists():
                target = self.root
            target.focus_set()
        self.previous_focus = None
        self._refresh_buttons()
