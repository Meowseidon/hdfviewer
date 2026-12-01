"""Read-only placeholder shown in the table area when no Dataset is displayed.

Rows render as ``label | value | right-aligned note`` inside a vertically
scrollable canvas, so long summaries stay reachable when the window is short.
The value column has a minimum width so a wide note can never squeeze the
values out of view. Every label is a localized ``Message``; the ``ttk.Label``
wrappers re-render them on a language change.
"""

from __future__ import annotations

from localized_ui import tk, ttk

VALUE_MIN_WIDTH = 60
INDENT_WIDTH = 28


class InfoView(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self._canvas = tk.Canvas(self, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=scrollbar.set)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self._inner = ttk.Frame(self._canvas, padding=(8, 8))
        self._inner.grid_columnconfigure(0, weight=0)
        self._inner.grid_columnconfigure(1, weight=1, minsize=VALUE_MIN_WIDTH)
        self._inner.grid_columnconfigure(2, weight=0)
        self._window = self._canvas.create_window((0, 0), window=self._inner, anchor="nw")
        self._inner.bind("<Configure>", self._update_scrollregion)
        self._canvas.bind("<Configure>", self._resize_inner)
        self._bind_wheel(self._canvas)
        self._bind_wheel(self._inner)

    def _resize_inner(self, event):
        self._canvas.itemconfigure(self._window, width=event.width)
        self._update_scrollregion()

    def _update_scrollregion(self, _event=None):
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _bind_wheel(self, widget):
        widget.bind("<MouseWheel>", self._on_mousewheel, add="+")

    def _on_mousewheel(self, event):
        if self._canvas.bbox("all") is None:
            return
        self._canvas.yview_scroll(int(-event.delta / 120), "units")
        return "break"

    def set_content(self, rows, hint=None):
        for widget in self._inner.winfo_children():
            widget.destroy()
        row = 0
        for entry in rows:
            if entry[0] is None:
                heading = ttk.Label(
                    self._inner,
                    text=entry[1],
                    anchor="w",
                    justify="left",
                    font=("Segoe UI", 11, "bold"),
                )
                heading.grid(
                    row=row, column=0, columnspan=3, sticky="w", pady=(10 if row else 0, 4)
                )
                self._bind_wheel(heading)
                row += 1
                continue

            label, value = entry[0], entry[1]
            note = entry[2] if len(entry) > 2 else None
            style = entry[3] if len(entry) > 3 else None
            indent = bool(entry[4]) if len(entry) > 4 else False
            foreground = "#c0392b" if style == "error" else None

            label_widget = ttk.Label(self._inner, text=label, anchor="nw", justify="left")
            label_widget.grid(
                row=row,
                column=0,
                sticky="nw",
                padx=(INDENT_WIDTH if indent else 0, 16),
                pady=2,
            )

            value_options = {"anchor": "w", "justify": "left"}
            if foreground:
                value_options["foreground"] = foreground
            value_widget = ttk.Label(self._inner, text=value, **value_options)
            value_widget.grid(row=row, column=1, sticky="w", pady=2)

            note_widget = None
            if note:
                note_options = {"anchor": "e", "justify": "right"}
                if foreground:
                    note_options["foreground"] = foreground
                note_widget = ttk.Label(self._inner, text=note, **note_options)
                note_widget.grid(row=row, column=2, sticky="e", padx=(24, 0), pady=2)

            for widget in (label_widget, value_widget, note_widget):
                if widget is not None:
                    self._bind_wheel(widget)
            row += 1
        if hint:
            hint_widget = ttk.Label(
                self._inner,
                text=hint,
                anchor="w",
                justify="left",
                foreground="#6b7280",
            )
            hint_widget.grid(row=row, column=0, columnspan=3, sticky="w", pady=(16, 0))
            self._bind_wheel(hint_widget)
        self._update_scrollregion()
