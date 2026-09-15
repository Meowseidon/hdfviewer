from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Mapping
from tkinter import ttk

from dataset_statistics import STATISTICS_HIGHLIGHT_KINDS


class StatisticsWindow:
    def __init__(
        self,
        parent,
        on_close,
        on_highlight: Callable[[str], None] | None = None,
        on_clear_highlight: Callable[[], None] | None = None,
    ):
        self._on_close = on_close
        self._on_highlight = on_highlight or (lambda _kind: None)
        self._on_clear_highlight = on_clear_highlight or (lambda: None)
        self._highlight_buttons: dict[str, ttk.Button] = {}
        self.window = tk.Toplevel(parent)
        self.window.title("Dataset Statistics")
        self.window.geometry("430x320")
        self.window.minsize(360, 240)
        self.window.protocol("WM_DELETE_WINDOW", self.close)

        self.status_label = ttk.Label(
            self.window, text="", anchor="w", justify="left", padding=(10, 8)
        )
        self.status_label.pack(fill="x")
        self.output = tk.Text(self.window, height=10, width=48, state="disabled")
        self.output.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self.highlight_frame = ttk.Frame(self.window)
        self.highlight_frame.pack(fill="x", padx=10, pady=(0, 8))
        self.clear_highlight_button = ttk.Button(
            self.window, text="Clear table highlight", command=self._clear_highlight
        )
        self.clear_highlight_button.pack(pady=(0, 10))
        ttk.Button(self.window, text="Close", command=self.close).pack(pady=(0, 10))

    def show_running(self, dataset_path: str, scope: str, page_indices: tuple[int, ...]):
        self._show_window()
        self.status_label.configure(text=self._header(dataset_path, scope, page_indices))
        self._clear_highlight_buttons()
        self._set_output("Calculating statistics...")

    def show_result(
        self,
        dataset_path: str,
        scope: str,
        page_indices: tuple[int, ...],
        values: Mapping[str, int],
    ):
        self._show_window()
        self.status_label.configure(text=self._header(dataset_path, scope, page_indices))
        self._set_output("Click a statistic to highlight matching cells in the table.")
        self._set_highlight_buttons(values)

    def show_error(self, text: str):
        self._show_window()
        self.status_label.configure(text=text)
        self._clear_highlight_buttons()
        self._set_output("")

    def show_stale(self):
        self._show_window()
        self.status_label.configure(text="Dataset or file changed; statistics result discarded.")
        self._clear_highlight_buttons()
        self._set_output("")

    def _set_highlight_buttons(self, values: Mapping[str, int]):
        self._clear_highlight_buttons()
        for name, value in values.items():
            if name in STATISTICS_HIGHLIGHT_KINDS:
                button = ttk.Button(
                    self.highlight_frame,
                    text=f"{name}: {value:,}",
                    command=lambda kind=name: self._on_highlight(kind),
                )
                button.pack(fill="x", pady=1)
                self._highlight_buttons[name] = button
            else:
                ttk.Label(self.highlight_frame, text=f"{name}: {value:,}").pack(anchor="w", pady=1)

    def _clear_highlight_buttons(self):
        for child in self.highlight_frame.winfo_children():
            child.destroy()
        self._highlight_buttons = {}

    def _clear_highlight(self):
        self._on_clear_highlight()

    def _show_window(self):
        self.window.deiconify()
        self.window.lift()

    def _set_output(self, text: str):
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", text)
        self.output.configure(state="disabled")

    @staticmethod
    def _header(dataset_path: str, scope: str, page_indices: tuple[int, ...]) -> str:
        lines = [f"Dataset: /{dataset_path.strip('/')}", f"Scope: {scope}"]
        if scope == "Current Page":
            lines.append(f"Page indices: {list(page_indices)}")
        return "\n".join(lines)

    def close(self):
        self._on_close()
        if self.window.winfo_exists():
            self.window.destroy()
