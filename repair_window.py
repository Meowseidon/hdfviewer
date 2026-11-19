import threading
from pathlib import Path
from queue import Empty, Queue

from hdf_repair import RepairCancelled, rebuild_hdf, scan_hdf
from i18n import error_text, join_text, msg
from localized_ui import DisplayVar, filedialog, messagebox, tk, ttk


class RepairWindow:
    def __init__(self, parent, initial_source="", on_open=None):
        self.window = tk.Toplevel(parent)
        self.window.title(msg("Repair / Rebuild HDF"))
        self.window.geometry("760x570")
        self.window.minsize(600, 460)
        self.window.transient(parent)
        self.window.grab_set()
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self._on_open = on_open
        self._queue = Queue()
        self._cancel = threading.Event()
        self._busy = False
        self._scan = None
        self._result = None
        self._poll_id = None
        self._close_pending = False
        self.source = tk.StringVar(value=initial_source)
        self.status = DisplayVar(
            self.window, value=msg("Choose a source file, then scan its structure.")
        )
        main = ttk.Frame(self.window, padding=12)
        main.pack(fill="both", expand=True)
        ttk.Label(
            main,
            text=msg(
                "Rebuild readable objects into a new file. The source file is kept unchanged.\nExcluded Groups and their contents will not be included in the result."
            ),
            justify="left",
        ).pack(anchor="w", pady=(0, 10))
        row = ttk.Frame(main)
        row.pack(fill="x")
        self.source_entry = ttk.Entry(row, textvariable=self.source)
        self.source_entry.pack(side="left", fill="x", expand=True)
        self.browse_button = ttk.Button(row, text=msg("Browse..."), command=self._browse)
        self.browse_button.pack(side="left", padx=(6, 0))
        self.scan_button = ttk.Button(row, text=msg("Scan"), command=self._start_scan)
        self.scan_button.pack(side="left", padx=(6, 0))
        ttk.Label(
            main,
            text=msg(
                "Scan findings (metadata only; all retained data is verified during rebuild):"
            ),
        ).pack(anchor="w", pady=(12, 4))
        self.findings = tk.Text(main, height=8, wrap="word", state="disabled")
        self.findings.pack(fill="both", expand=True)
        ttk.Label(
            main,
            text=msg("Exclude object paths, one per line (edit and review before rebuilding):"),
        ).pack(anchor="w", pady=(12, 4))
        self.exclusions = tk.Text(main, height=5, wrap="none")
        self.exclusions.pack(fill="x")
        self.progress = ttk.Progressbar(main, mode="indeterminate")
        self.progress.pack(fill="x", pady=(12, 6))
        ttk.Label(main, textvariable=self.status, wraplength=710, justify="left").pack(fill="x")
        buttons = ttk.Frame(main)
        buttons.pack(fill="x", pady=(12, 0))
        self.rebuild_button = ttk.Button(
            buttons,
            text=msg("Rebuild to New File..."),
            command=self._start_rebuild,
            state="disabled",
        )
        self.rebuild_button.pack(side="left")
        self.open_button = ttk.Button(
            buttons, text=msg("Open Result"), command=self._open_result, state="disabled"
        )
        self.open_button.pack(side="left", padx=6)
        self.cancel_button = ttk.Button(
            buttons, text=msg("Cancel Task"), command=self._cancel_task, state="disabled"
        )
        self.cancel_button.pack(side="right")
        self.close_button = ttk.Button(buttons, text=msg("Close"), command=self.close)
        self.close_button.pack(side="right", padx=6)

    def _browse(self):
        path = filedialog.askopenfilename(
            parent=self.window,
            title=msg("Select HDF file to rebuild"),
            filetypes=[(msg("HDF5 files"), "*.hdf *.h5 *.hdf5 *.HDF"), (msg("All files"), "*.*")],
        )
        if path:
            self.source.set(path)
            self._scan = None
            self.rebuild_button.configure(state="disabled")

    def _start_scan(self):
        if self._busy:
            return
        source = self.source.get().strip()
        if not source:
            messagebox.showerror(
                msg("Scan"), msg("Choose a source file first."), parent=self.window
            )
            return
        self._scan = None
        self._result = None
        self.open_button.configure(state="disabled")
        self._launch(
            lambda: scan_hdf(source, cancel_event=self._cancel, on_progress=self._progress), "scan"
        )

    def _start_rebuild(self):
        if self._busy or self._scan is None:
            return
        if str(Path(self.source.get()).resolve()) != self._scan.source:
            messagebox.showerror(
                msg("Rebuild"), msg("Source selection changed; scan it again."), parent=self.window
            )
            return
        exclusions = tuple(
            line.strip() for line in self.exclusions.get("1.0", "end").splitlines() if line.strip()
        )
        listing = "\n".join(exclusions) if exclusions else msg("(none)")
        if not messagebox.askyesno(
            msg("Confirm Rebuild"),
            msg(
                "Create a new HDF file and exclude these paths and all their contents?\n\n{0}\n\nThe source file will remain unchanged.",
                listing,
            ),
            default=messagebox.NO,
            icon="warning",
            parent=self.window,
        ):
            return
        source_path = Path(self._scan.source)
        target = filedialog.asksaveasfilename(
            parent=self.window,
            title=msg("Save rebuilt HDF as a NEW file"),
            initialdir=source_path.parent,
            initialfile=source_path.stem + ".rebuilt.HDF",
            defaultextension=".HDF",
            filetypes=[(msg("HDF5 files"), "*.HDF *.hdf *.h5 *.hdf5")],
        )
        if not target:
            return
        self._result = None
        self.open_button.configure(state="disabled")
        self._launch(
            lambda: rebuild_hdf(
                self._scan.source,
                target,
                exclusions,
                scan=self._scan,
                cancel_event=self._cancel,
                on_progress=self._progress,
            ),
            "rebuild",
        )

    def _progress(self, text):
        self._queue.put(("progress", text))

    def _launch(self, operation, kind):
        self._busy = True
        self._cancel.clear()
        self._set_controls()
        self.progress.start(12)
        self.status.set(
            msg("Scanning...")
            if kind == "scan"
            else msg("Rebuilding and verifying all retained data...")
        )

        def worker():
            try:
                self._queue.put((kind, operation()))
            except RepairCancelled as exc:
                self._queue.put(("cancelled", error_text(exc)))
            except Exception as exc:
                self._queue.put(("error", error_text(exc)))

        threading.Thread(target=worker, name="hdfviewer-repair", daemon=True).start()
        self._poll_id = self.window.after(50, self._poll)

    def _set_controls(self):
        for widget in (self.source_entry, self.browse_button, self.scan_button):
            widget.configure(state="disabled" if self._busy else "normal")
        self.exclusions.configure(state="disabled" if self._busy else "normal")
        self.cancel_button.configure(state="normal" if self._busy else "disabled")
        self.rebuild_button.configure(
            state="normal" if not self._busy and self._scan else "disabled"
        )

    def _poll(self):
        self._poll_id = None
        for _ in range(200):
            try:
                kind, value = self._queue.get_nowait()
            except Empty:
                break
            if kind == "progress":
                if not self._cancel.is_set():
                    self.status.set(value)
                continue
            self._busy = False
            self.progress.stop()
            self._set_controls()
            if kind == "scan":
                self._scan = value
                text = join_text(
                    "\n\n", (msg("{0}\n{1}", issue.path, issue.error) for issue in value.issues)
                )
                self.findings.configure(state="normal")
                self.findings.delete("1.0", "end")
                self.findings.insert(
                    "1.0", text or msg("Metadata scan passed ({0} objects).", value.objects)
                )
                self.findings.configure(state="disabled")
                self.exclusions.delete("1.0", "end")
                self.exclusions.insert("1.0", "\n".join(issue.path for issue in value.issues))
                self.status.set(
                    msg("Review the exclusions. Dataset contents will be checked during rebuild.")
                )
                self._set_controls()
            elif kind == "rebuild":
                self._result = value["output"]
                self.status.set(
                    msg("Verified {0} Datasets. Saved: {1}", value["dataset_count"], self._result)
                )
                self.open_button.configure(state="normal")
                messagebox.showinfo(
                    msg("Rebuild Complete"),
                    msg(
                        "Verified {0} Datasets.\n\n{1}\n\nReport: {2}.repair.json\n\nSymbolic links are preserved; their targets are not verified.",
                        value["dataset_count"],
                        self._result,
                        self._result,
                    ),
                    parent=self.window,
                )
            else:
                self.status.set(value)
                if kind == "error":
                    messagebox.showerror(msg("Repair / Rebuild Error"), value, parent=self.window)
        if self._close_pending and not self._busy:
            self.close()
        elif self._busy:
            self._poll_id = self.window.after(50, self._poll)

    def _cancel_task(self):
        self._cancel.set()
        self.status.set(
            msg("Cancelling after the current object finishes; no result will be published.")
        )

    def _open_result(self):
        if self._result and not self._busy:
            target = self._result
            self.close()
            if self._on_open:
                self._on_open(target)

    def close(self):
        if self._busy:
            self._close_pending = True
            self._cancel_task()
            return
        if self._poll_id is not None:
            self.window.after_cancel(self._poll_id)
        self.window.grab_release()
        self.window.destroy()
