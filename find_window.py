from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Iterable
from tkinter import ttk

from search import SearchResult, SearchSummary


class FindWindow:
    def __init__(
        self,
        parent,
        on_search: Callable[[str, str], None],
        on_result: Callable[[SearchResult], None],
        on_close: Callable[[], None],
    ):
        self._on_search = on_search
        self._on_result = on_result
        self._on_close = on_close
        self._results: dict[str, SearchResult] = {}

        self.window = tk.Toplevel(parent)
        self.window.title("Find")
        self.window.geometry("760x500")
        self.window.minsize(560, 320)
        self.window.protocol("WM_DELETE_WINDOW", self.close)

        top = ttk.Frame(self.window, padding=8)
        top.pack(fill="x")
        self.query_var = tk.StringVar()
        self.query_entry = ttk.Entry(top, textvariable=self.query_var)
        self.query_entry.pack(side="left", fill="x", expand=True)
        self.query_entry.bind("<Return>", self._submit)
        ttk.Button(top, text="Search", command=self._submit).pack(side="left", padx=(6, 0))

        modes = ttk.Frame(self.window, padding=(8, 0, 8, 6))
        modes.pack(fill="x")
        self.mode_var = tk.StringVar(value="name")
        ttk.Radiobutton(modes, text="名称搜索", variable=self.mode_var, value="name").pack(
            side="left", padx=(0, 12)
        )
        ttk.Radiobutton(modes, text="字符串搜索", variable=self.mode_var, value="string").pack(
            side="left", padx=(0, 12)
        )
        ttk.Radiobutton(modes, text="全量数据搜索", variable=self.mode_var, value="data").pack(
            side="left"
        )

        status_frame = ttk.Frame(self.window, padding=(8, 0, 8, 6))
        status_frame.pack(fill="x")
        self.status_label = ttk.Label(status_frame, text="", anchor="w", justify="left")
        self.status_label.pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(status_frame, mode="determinate", length=180)
        self.progress.pack(side="right", padx=(8, 0))

        result_frame = ttk.Frame(self.window, padding=(8, 0, 8, 8))
        result_frame.pack(fill="both", expand=True)
        self.results = ttk.Treeview(
            result_frame,
            columns=("location", "context"),
            show="headings",
            selectmode="browse",
        )
        self.results.heading("location", text="Location")
        self.results.heading("context", text="Context")
        self.results.column("location", width=260, anchor="w")
        self.results.column("context", width=420, anchor="w")
        scrollbar = ttk.Scrollbar(result_frame, orient="vertical", command=self.results.yview)
        self.results.configure(yscrollcommand=scrollbar.set)
        self.results.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        result_frame.rowconfigure(0, weight=1)
        result_frame.columnconfigure(0, weight=1)
        self.results.bind("<<TreeviewSelect>>", self._result_selected)

        self.query_entry.focus_set()

    def _submit(self, event=None):
        query = self.query_var.get()
        if not query.strip():
            self.set_status("请输入搜索内容。")
            return "break" if event is not None else None
        self._on_search(query, self.mode_var.get())
        return "break" if event is not None else None

    def _result_selected(self, event=None):
        selection = self.results.selection()
        if selection and selection[0] in self._results:
            self._on_result(self._results[selection[0]])

    def begin_search(self, query: str, mode: str):
        self.query_var.set(query)
        self.clear_results()
        self.progress.configure(value=0, maximum=1)
        self.set_status(f"Searching ({self._mode_label(mode)})...")

    def add_results(self, results: Iterable[SearchResult]):
        for result in results:
            iid = self.results.insert("", "end", values=(result.location, result.context))
            self._results[iid] = result

    def update_progress(self, path: str, processed: int, total: int):
        self.progress.configure(maximum=max(1, total), value=processed)
        percent = 100 if total == 0 else int(processed * 100 / total)
        location = f" {path}" if path else ""
        self.set_status(f"Searching{location}\n{percent}%   {processed:,} / {total:,} values")

    def finish(self, summary: SearchSummary):
        if summary.cancelled:
            self.set_status("搜索已取消。")
            return
        lines = [f"Found {summary.total_matches:,} matches"]
        if summary.shown_matches < summary.total_matches:
            lines.append(f"Showing first {summary.shown_matches:,} results")
        else:
            lines.append(f"Showing {summary.shown_matches:,} results")
        if summary.errors:
            lines.append(
                f"Skipped {len(summary.errors):,} Dataset(s). First error: {summary.errors[0]}"
            )
        self.progress.configure(
            maximum=max(1, summary.total_elements), value=summary.processed_elements
        )
        self.set_status("\n".join(lines))

    def clear_results(self, status: str | None = None):
        self.results.delete(*self.results.get_children())
        self._results.clear()
        if status is not None:
            self.set_status(status)

    def set_status(self, text: str):
        self.status_label.configure(text=text)

    def show_error(self, text: str):
        self.clear_results()
        self.progress.configure(value=0, maximum=1)
        self.set_status(text)

    @staticmethod
    def _mode_label(mode: str) -> str:
        return {"name": "名称搜索", "string": "字符串搜索", "data": "全量数据搜索"}.get(mode, mode)

    def close(self):
        self._on_close()
        if self.window.winfo_exists():
            self.window.destroy()
