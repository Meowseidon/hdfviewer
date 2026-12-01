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

VALUE_MIN_WIDTH = 60
STRIPE_EVEN = "#ffffff"
STRIPE_ODD = "#f2f4f7"
TEXT_FOREGROUND = "#1f2937"
ERROR_FOREGROUND = "#c0392b"
HINT_FOREGROUND = "#6b7280"
INDENT = "    "


class InfoView(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self._rows: list[tuple] = []
        self._hint = None

        self._canvas = tk.Canvas(self, highlightthickness=0, bg=STRIPE_EVEN)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=scrollbar.set)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self._inner = tk.Frame(self._canvas, bg=STRIPE_EVEN)
        self._inner.grid_columnconfigure(0, weight=0)
        self._inner.grid_columnconfigure(1, weight=1, minsize=VALUE_MIN_WIDTH)
        self._inner.grid_columnconfigure(2, weight=0)
        self._window = self._canvas.create_window((0, 0), window=self._inner, anchor="nw")
        self._inner.bind("<Configure>", self._update_scrollregion)
        self._canvas.bind("<Configure>", self._resize_inner)
        self._bind_wheel(self._canvas)
        self._bind_wheel(self._inner)
        subscribe(self._language_changed)

    def _resize_inner(self, event):
        self._canvas.itemconfigure(self._window, width=event.width)
        self._update_scrollregion()

    def _update_scrollregion(self, _event=None):
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _bind_wheel(self, widget):
        widget.bind("<MouseWheel>", self._on_mousewheel, add="+")

    def _on_mousewheel(self, event):
        self._canvas.yview_scroll(int(-event.delta / 120), "units")
        return "break"

    def _language_changed(self):
        if self.winfo_exists():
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
        if columnspan > 1:
            widget.grid(
                row=row, column=column, columnspan=columnspan, sticky="ew", pady=grid_pady
            )
        else:
            widget.grid(row=row, column=column, sticky="nsew", pady=grid_pady)
        self._bind_wheel(widget)
        return widget

    def _render(self):
        for widget in self._inner.winfo_children():
            widget.destroy()

        row = 0
        stripe = 0
        for entry in self._rows:
            if entry[0] is None:
                self._label(
                    row,
                    0,
                    render(entry[1]),
                    bg=STRIPE_EVEN,
                    fg=TEXT_FOREGROUND,
                    padx=8,
                    columnspan=3,
                    grid_pady=(10 if row else 6, 6),
                    font=("Segoe UI", 11, "bold"),
                )
                row += 1
                continue

            bg = STRIPE_ODD if stripe % 2 else STRIPE_EVEN
            style = entry[3] if len(entry) > 3 else None
            fg = ERROR_FOREGROUND if style == "error" else TEXT_FOREGROUND
            indent = bool(entry[4]) if len(entry) > 4 else False

            self._label(row, 0, INDENT + render(entry[0]) if indent else render(entry[0]),
                        bg=bg, fg=fg)
            self._label(row, 1, render(entry[1]), bg=bg, fg=fg)
            note = entry[2] if len(entry) > 2 else None
            self._label(
                row,
                2,
                render(note) if note else "",
                bg=bg,
                fg=fg,
                anchor="e",
                padx=12,
            )
            row += 1
            stripe += 1

        if self._hint:
            self._label(
                row,
                0,
                render(self._hint),
                bg=STRIPE_EVEN,
                fg=HINT_FOREGROUND,
                padx=8,
                columnspan=3,
                grid_pady=(16, 4),
            )
        self._update_scrollregion()
