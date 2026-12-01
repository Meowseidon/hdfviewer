"""Read-only placeholder shown in the table area when no Dataset is displayed.

It renders the SN handoff summary as a list of label/value rows. Every label is
a localized ``Message``; the ``ttk.Label`` wrappers re-render them on a language
change, so this view keeps no translation state of its own.
"""

from __future__ import annotations

from localized_ui import ttk


class InfoView(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self._canvas = ttk.Frame(self)
        self._canvas.pack(fill="both", expand=True, padx=8, pady=8)
        # Label | value | right-aligned note.
        self._canvas.columnconfigure(1, weight=1)
        self._canvas.columnconfigure(2, weight=0)

    def set_content(self, rows, hint=None):
        for widget in self._canvas.winfo_children():
            widget.destroy()
        row = 0
        for entry in rows:
            if entry[0] is None:
                ttk.Label(
                    self._canvas,
                    text=entry[1],
                    anchor="w",
                    justify="left",
                    font=("Segoe UI", 11, "bold"),
                ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(10 if row else 0, 4))
                row += 1
                continue

            label, value = entry[0], entry[1]
            note = entry[2] if len(entry) > 2 else None
            style = entry[3] if len(entry) > 3 else None
            foreground = "#c0392b" if style == "error" else None

            ttk.Label(self._canvas, text=label, anchor="nw", justify="left").grid(
                row=row, column=0, sticky="nw", padx=(0, 16), pady=2
            )
            ttk.Label(self._canvas, text=value, anchor="w", justify="left").grid(
                row=row, column=1, sticky="w", pady=2
            )
            if note:
                note_options = {"anchor": "e", "justify": "right"}
                if foreground:
                    note_options["foreground"] = foreground
                ttk.Label(self._canvas, text=note, **note_options).grid(
                    row=row, column=2, sticky="e", padx=(24, 0), pady=2
                )
            elif foreground:
                # Keep the value coloured even when there is no note.
                for widget in self._canvas.grid_slaves(row=row):
                    if int(widget.grid_info().get("column", -1)) == 1:
                        widget.configure(foreground=foreground)
            row += 1
        if hint:
            ttk.Label(
                self._canvas,
                text=hint,
                anchor="w",
                justify="left",
                wraplength=640,
                foreground="#6b7280",
            ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(16, 0))
