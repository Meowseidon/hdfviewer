"""Read-only placeholder shown in the table area when no Dataset is displayed.

Rows render as ``label | value | right-aligned note``. Each row is filled by
plain ``tk.Label`` widgets so an alternating background covers the whole row
(zebra stripes) and a disagreement row can be coloured red end to end. The
rows live in a vertically scrollable canvas; the value column has a minimum
width so a wide note can never squeeze the values out of view.
"""

from __future__ import annotations

from i18n import render, subscribe
from localized_ui import tk, ttk
from theme import palette, subscribe_theme

VALUE_MIN_WIDTH = 60
INDENT = "    "


class InfoView(ttk.Frame):
    def __init__(self, parent, on_activate=None):
        super().__init__(parent)
        self._rows: list[tuple] = []
        self._hint = None
        self._on_activate = on_activate

        colors = palette()
        self._canvas = tk.Canvas(self, highlightthickness=0, bg=colors.surface)
        self._scrollbar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=self._scrollbar.set)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        self._scrollbar.grid(row=0, column=1, sticky="ns")
        self._scrollbar_visible = True
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self._inner = tk.Frame(self._canvas, bg=colors.surface)
        self._inner.grid_columnconfigure(0, weight=0)
        self._inner.grid_columnconfigure(1, weight=1, minsize=VALUE_MIN_WIDTH)
        self._inner.grid_columnconfigure(2, weight=0)
        self._window = self._canvas.create_window((0, 0), window=self._inner, anchor="nw")
        self._inner.bind("<Configure>", self._update_scrollregion)
        self._canvas.bind("<Configure>", self._resize_inner)
        self._bind_wheel(self._canvas)
        self._bind_wheel(self._inner)
        subscribe(self._language_changed)
        subscribe_theme(self._theme_changed)

    def _resize_inner(self, event):
        self._canvas.itemconfigure(self._window, width=event.width)
        self._update_scrollregion()

    def _update_scrollregion(self, _event=None):
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))
        self._sync_scrollbar()

    def _sync_scrollbar(self):
        bounds = self._canvas.bbox("all")
        if bounds is None:
            return
        needed = (bounds[3] - bounds[1]) > self._canvas.winfo_height()
        if needed == self._scrollbar_visible:
            return
        self._scrollbar_visible = needed
        if needed:
            self._scrollbar.grid()
        else:
            self._scrollbar.grid_remove()
            self._canvas.yview_moveto(0)

    def _bind_wheel(self, widget):
        widget.bind("<MouseWheel>", self._on_mousewheel, add="+")

    def _on_mousewheel(self, event):
        self._canvas.yview_scroll(int(-event.delta / 120), "units")
        return "break"

    def _language_changed(self):
        if self.winfo_exists():
            self._render()

    def _theme_changed(self):
        if self.winfo_exists():
            colors = palette()
            self._canvas.configure(bg=colors.surface)
            self._inner.configure(bg=colors.surface)
            self._render()

    def set_content(self, rows, hint=None):
        self._rows = list(rows)
        self._hint = hint
        self._render()

    def _label(
        self,
        row,
        column,
        text,
        *,
        bg,
        fg,
        anchor="w",
        padx=8,
        columnspan=1,
        grid_pady=0,
        font=None,
        target=None,
    ):
        widget = tk.Label(
            self._inner,
            text=text,
            anchor=anchor,
            justify="left" if anchor != "e" else "right",
            bg=bg,
            fg=fg,
            padx=padx,
            pady=2,
        )
        if font is not None:
            widget.configure(font=font)
        if target is not None:
            widget.configure(cursor="hand2")
            widget.bind("<Double-Button-1>", lambda _event, path=target: self._activate(path))
        if columnspan > 1:
            widget.grid(row=row, column=column, columnspan=columnspan, sticky="ew", pady=grid_pady)
        else:
            widget.grid(row=row, column=column, sticky="nsew", pady=grid_pady)
        self._bind_wheel(widget)
        return widget

    def _activate(self, target):
        if self._on_activate is not None:
            self._on_activate(target)
        return "break"

    def _render(self):
        for widget in self._inner.winfo_children():
            widget.destroy()

        colors = palette()
        row = 0
        stripe = 0
        for entry in self._rows:
            if entry[0] is None:
                self._label(
                    row,
                    0,
                    render(entry[1]),
                    bg=colors.surface,
                    fg=colors.foreground,
                    padx=8,
                    columnspan=3,
                    grid_pady=(10 if row else 6, 6),
                    font=("Segoe UI", 11, "bold"),
                )
                row += 1
                continue

            bg = colors.stripe_alt if stripe % 2 else colors.surface
            style = entry[3] if len(entry) > 3 else None
            fg = colors.error if style == "error" else colors.foreground
            indent = bool(entry[4]) if len(entry) > 4 else False
            target = entry[5] if len(entry) > 5 else None

            self._label(
                row,
                0,
                INDENT + render(entry[0]) if indent else render(entry[0]),
                bg=bg,
                fg=fg,
                target=target,
            )
            self._label(row, 1, render(entry[1]), bg=bg, fg=fg, target=target)
            note = entry[2] if len(entry) > 2 else None
            self._label(
                row,
                2,
                render(note) if note else "",
                bg=bg,
                fg=fg,
                anchor="e",
                padx=12,
                target=target,
            )
            row += 1
            stripe += 1

        if self._hint:
            self._label(
                row,
                0,
                render(self._hint),
                bg=colors.surface,
                fg=colors.muted,
                padx=8,
                columnspan=3,
                grid_pady=(16, 4),
            )
        self._update_scrollregion()
