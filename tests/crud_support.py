"""Real App/Tk fixtures for persisted CRUD regression tests."""

import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from tk_support import HiddenTkTestCase

from app import App


class CrudFixture(HiddenTkTestCase):
    def setUp(self):
        super().setUp()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.path = Path(self.directory) / "source.h5"
        self.target = Path(self.directory) / "copy.h5"
        self.matrix = np.arange(12, dtype=np.int64).reshape(3, 4)
        self.volume = np.arange(24, dtype=np.int64).reshape(2, 3, 4)
        with h5py.File(self.path, "w") as f:
            f["group/matrix"] = self.matrix
            f["group/volume"] = self.volume
            f["scalar"] = np.int64(7)
            f["vector"] = np.array([1, 2, 3])
            f["other"] = np.full((3, 4), 50, dtype=np.int64)
            f["floats"] = np.array([[np.nan, np.inf, -np.inf, 2.5]])
            f["large_int"] = np.array([[2**53 + 1, 3]], dtype=np.int64)
            f["bools"] = np.array([[False, False]], dtype=bool)
            f.create_dataset(
                "utf8",
                data=np.array([["alpha", "中文"]], dtype=object),
                dtype=h5py.string_dtype("utf-8"),
            )
            f["fixed_bytes"] = np.array([[b"alpha", b"beta"]], dtype="S8")
            f["small_int"] = np.array([[1, 2]], dtype=np.int8)
        self.errors = self.stack.enter_context(patch("app.messagebox.showerror"))
        self.app = App()
        self.callbacks = []
        self.app.root.report_callback_exception = lambda *args: self.callbacks.append(args)
        self.app._open_file(str(self.path))
        self.assertFalse(self.errors.called, self.errors.call_args_list)
        self.addCleanup(self.close_app)

    def close_app(self):
        if self.app.root.winfo_exists():
            self.app._cancel_background_tasks()
            for callback in self.app.root.tk.call("after", "info"):
                self.app.root.tk.call("after", "cancel", callback)
            self.app.hdf.close()
            self.app.root.destroy()

    @property
    def panel(self):
        return self.app.table_panel

    @property
    def sheet(self):
        return self.panel._sheet

    def select(self, path):
        self.app._on_dataset_selected(path)

    def edit(self, row, column, value):
        # Use tksheet's public mutation API, with its normal event and undo record.
        self.sheet.set_data((row, column), data=value, undo=True, emit_event=True)
        self.assertFalse(self.callbacks, self.callbacks)

    def save(self, *, copy=False):
        if copy:
            with patch("app.filedialog.asksaveasfilename", return_value=str(self.target)):
                self.app._save_as()
        else:
            self.app._save()
        self.assertFalse(self.errors.called, self.errors.call_args_list)
        self.assertFalse(self.app.state.any_dirty())
        self.app.hdf._file.flush()

    def persisted(self, path, *, copy=False):
        with h5py.File(self.target if copy else self.path, "r") as f:
            return f[path][()]

    def find(self, query, mode):
        self.app._show_find()
        self.app._start_find_search(query, mode)
        deadline = time.monotonic() + 10
        while self.app._has_background_task() and time.monotonic() < deadline:
            self.app.root.update()
            time.sleep(0.005)
        self.assertFalse(self.app._has_background_task(), "Search did not complete")
        self.assertFalse(self.callbacks, self.callbacks)
        return list(self.app._find_window._results.values())
