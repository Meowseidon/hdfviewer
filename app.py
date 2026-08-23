import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import tkinterdnd2
from tkinterdnd2 import TkinterDnD

from edit_state import EditState
from hdf_io import HdfManager
from table_panel import TablePanel
from tree_panel import TreePanel


class App:
    def __init__(self):
        self.root = TkinterDnD.Tk()
        self.root.title("HDF Viewer/Editor")
        self.root.geometry("1200x750")
        self.root.minsize(800, 500)

        self.hdf = HdfManager()
        self.state = EditState()

        self._current_ds_path: str | None = None
        self._build_menu()
        self._build_main_area()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Control-s>", lambda e: self._save())
        self.root.bind("<Control-S>", lambda e: self._save_as())
        self.root.bind("<Control-o>", lambda e: self._open_file())
        self.root.bind("<Control-O>", lambda e: self._open_file())

        self.root.drop_target_register(tkinterdnd2.DND_FILES)
        self.root.dnd_bind("<<Drop>>", self._on_file_drop)

    def _build_menu(self):
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=False)
        file_menu.add_command(label="Open", accelerator="Ctrl+O", command=self._open_file)
        file_menu.add_command(label="Save", accelerator="Ctrl+S", command=self._save)
        file_menu.add_command(label="Save As...", accelerator="Ctrl+Shift+S", command=self._save_as)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", accelerator="Alt+F4", command=self._on_close)
        menubar.add_cascade(label="File", menu=file_menu)
        self.root.config(menu=menubar)

    def _build_main_area(self):
        main_pw = ttk.PanedWindow(self.root, orient="horizontal")
        main_pw.pack(fill="both", expand=True)

        left_frame = ttk.Frame(main_pw, width=300)
        left_label = ttk.Label(left_frame, text="HDF Structure", anchor="w", padding=(6, 2))
        left_label.pack(fill="x")
        self.tree_panel = TreePanel(left_frame, on_dataset_select=self._on_dataset_selected)
        self.tree_panel.pack(fill="both", expand=True)
        main_pw.add(left_frame, weight=1)

        right_frame = ttk.Frame(main_pw)
        self.table_panel = TablePanel(right_frame, on_data_modified=self._on_data_modified)
        self.table_panel.pack(fill="both", expand=True)
        main_pw.add(right_frame, weight=3)

        self.status_label = ttk.Label(self.root, anchor="w", relief="sunken", padding=(4, 2))
        self.status_label.pack(fill="x", side="bottom")

    def _open_file(self, filepath: str | None = None):
        if self._check_dirty_before_action() == "cancel":
            return
        if filepath is None:
            filepath = filedialog.askopenfilename(
                title="Open HDF File",
                filetypes=[("HDF5 files", "*.hdf *.h5 *.hdf5"), ("All files", "*.*")],
            )
        if not filepath:
            return
        try:
            self.hdf.open(filepath)
            self.state.open(filepath)
            self._current_ds_path = None
            self.tree_panel.load_hdf(self.hdf)
            self.table_panel.load_hdf(self.hdf)
            self._update_title()
            self.status_label.config(text=f"Opened: {filepath}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open file:\n{e}")

    def _on_dataset_selected(self, ds_path: str):
        self.table_panel.show_dataset(ds_path)

    def _on_data_modified(self, ds_path: str):
        self.state.mark_dirty(ds_path)
        self._update_title()

    def _on_file_drop(self, event):
        raw = event.data
        paths = self.root.tk.splitlist(raw)
        for p in paths:
            p = p.strip("{}").strip()
            if p:
                self._open_file(p)
                break

    def _save(self):
        if not self.hdf.is_open:
            return
        self.table_panel.sync_to_cache()
        if not self.state.any_dirty():
            self.status_label.config(text="Nothing to save")
            return
        try:
            dirty = self.state.dirty_datasets
            self.hdf.save(datasets=dirty)
            self.state.mark_clean()
            self._update_title()
            self.status_label.config(text="Saved")
        except Exception as e:
            messagebox.showerror("Save Error", str(e))

    def _save_as(self):
        if not self.hdf.is_open:
            return
        filepath = filedialog.asksaveasfilename(
            title="Save HDF As",
            defaultextension=".hdf",
            filetypes=[("HDF5 files", "*.hdf *.h5 *.hdf5"), ("All files", "*.*")],
        )
        if not filepath:
            return
        self.table_panel.sync_to_cache()
        try:
            dirty = self.state.dirty_datasets
            self.hdf.save(target_path=filepath, datasets=dirty)
            self.state.mark_clean()
            self._update_title()
            self.status_label.config(text=f"Saved as: {filepath}")
        except Exception as e:
            messagebox.showerror("Save Error", str(e))

    def _on_close(self):
        if self._check_dirty_before_action() == "cancel":
            return
        self.hdf.close()
        self.root.destroy()

    def _check_dirty_before_action(self) -> str:
        self.table_panel.sync_to_cache()
        if not self.state.any_dirty():
            return "proceed"
        result = messagebox.askyesnocancel(
            "Unsaved Changes",
            f"'{self.state.file_basename}' has unsaved changes.\n"
            "Do you want to save before closing?",
        )
        if result is None:
            return "cancel"
        if result:
            try:
                dirty = self.state.dirty_datasets
                self.hdf.save(datasets=dirty)
                self.state.mark_clean()
            except Exception as e:
                messagebox.showerror("Save Error", str(e))
                return "cancel"
        return "proceed"

    def _update_title(self):
        base = self.state.file_basename
        if self.state.any_dirty():
            self.root.title(f"HDF Viewer/Editor - {base} *")
        else:
            self.root.title(f"HDF Viewer/Editor - {base}")

    def run(self):
        self.root.mainloop()
