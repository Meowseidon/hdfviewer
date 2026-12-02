import os
import tempfile
import threading
import time
import tkinter as tk
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import h5py
from test_handoff_info import _write_handoff, _write_plain
from tk_support import HiddenTkTestCase

from app import App
from handoff_info import _mesh_geometry
from i18n import set_language


class AsyncHandoffTests(HiddenTkTestCase):
    def setUp(self):
        super().setUp()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "handoff.h5"
        self.other = Path(self.directory.name) / "plain.h5"
        _write_handoff(self.path)
        _write_plain(self.other)
        self.app = App()
        self.addCleanup(self._cleanup_app)
        errors_patch = patch("app.messagebox.showerror")
        self.errors = errors_patch.start()
        self.addCleanup(errors_patch.stop)
        self.callbacks = []
        self.app.root.report_callback_exception = lambda *args: self.callbacks.append(args)

    def _cleanup_app(self):
        self.app._cancel_background_tasks()
        self.app.hdf.close()
        try:
            for callback in self.app.root.tk.call("after", "info"):
                self.app.root.tk.call("after", "cancel", callback)
            self.app.root.destroy()
        except tk.TclError:
            pass  # The close-during-summary test already destroyed this root.

    @contextmanager
    def blocked_geometry(self):
        entered, release = threading.Event(), threading.Event()
        workers = []

        def scan(*args, **kwargs):
            workers.append(threading.current_thread())
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release summary scan")
            return _mesh_geometry(*args, **kwargs)

        with patch("handoff_info._mesh_geometry", side_effect=scan):
            try:
                yield entered, workers
            finally:
                release.set()
                for worker in workers:
                    worker.join(5)
                    self.assertFalse(worker.is_alive())

    def wait_for_summary(self):
        deadline = time.monotonic() + 5
        while self.app._summary_active is not None and time.monotonic() < deadline:
            self.app.root.update()
            time.sleep(0.005)
        self.assertIsNone(self.app._summary_active, "Summary did not complete")
        self.assertFalse(self.callbacks, self.callbacks)
        self.errors.assert_not_called()

    def summary_text(self):
        return "\n".join(
            str(widget.cget("text"))
            for widget in self.app.table_panel._info_view._inner.winfo_children()
        )

    def test_loading_keeps_tk_and_dataset_browsing_responsive(self):
        with self.blocked_geometry() as (entered, workers):
            self.app._open_file(str(self.path))
            self.assertTrue(entered.wait(2))
            self.assertIsNot(workers[0], threading.current_thread())
            self.assertIn("Reading SN handoff summary", self.summary_text())
            ticks = []
            self.app.root.after(0, lambda: ticks.append(True))
            self.app.root.update()
            self.assertEqual(ticks, [True])
            self.app._on_dataset_selected("Angle/QuadSets")
            self.assertTrue(workers[0].is_alive())
            self.assertEqual(self.app.table_panel.current_dataset, "Angle/QuadSets")
            self.assertFalse(self.app.table_panel._editing_blocked)
        self.wait_for_summary()
        # A completed summary warms the cache without replacing the table.
        self.assertEqual(self.app.table_panel.current_dataset, "Angle/QuadSets")
        self.assertTrue(self.app.hdf.cached_handoff_info()[0])
        with patch.object(self.app.hdf, "read_handoff_info") as scan:
            self.app._show_handoff_summary()
            self.assertIn("SN handoff summary", self.summary_text())
            scan.assert_not_called()

    def test_switching_files_discards_late_results_and_keeps_the_new_cache(self):
        with self.blocked_geometry() as (entered, _workers):
            self.app._open_file(str(self.path))
            self.assertTrue(entered.wait(2))
            old = self.app._summary_active
            self.app._open_file(str(self.other))
            self.assertTrue(old.cancel_event.is_set())
            self.wait_for_summary()
            self.assertIn(self.other.name, self.summary_text())
        # Drain the late result as a future background poll would do.
        self.app._poll_background_events()
        self.assertIn(self.other.name, self.summary_text())
        self.assertNotIn(self.path.name, self.summary_text())
        self.assertEqual(self.app.hdf.cached_handoff_info(), (True, None))

    def test_save_cancels_the_scan_without_retaining_an_extra_read_lock(self):
        with self.blocked_geometry() as (entered, _workers):
            self.app._open_file(str(self.path))
            self.assertTrue(entered.wait(2))
            job = self.app._summary_active
            self.app._on_dataset_selected("Input/General/MaterialNum")
            self.app.table_panel._sheet.set_data((0, 0), data="3", undo=True, emit_event=True)
            self.app._save()
            self.errors.assert_not_called()
            self.assertTrue(job.cancel_event.is_set())
            self.assertFalse(self.app.state.any_dirty())
            self.assertEqual(self.app.hdf._file.mode, "r")
            with h5py.File(self.path, "r") as hdf:
                self.assertEqual(hdf["Input/General/MaterialNum"][0, 0], 3)
        self.assertEqual(self.app.hdf.cached_handoff_info(), (False, None))
        self.assertFalse(self.callbacks, self.callbacks)

    def test_closing_cancels_work_and_does_not_touch_destroyed_tk(self):
        with self.blocked_geometry() as (entered, _workers):
            self.app._open_file(str(self.path))
            self.assertTrue(entered.wait(2))
            job = self.app._summary_active
            self.app._on_close()
            self.assertTrue(job.cancel_event.is_set())
            self.assertTrue(self.app._closing)
            self.assertFalse(self.app.hdf.is_open)
        self.assertFalse(self.callbacks, self.callbacks)

    def test_loading_and_completed_summary_follow_language_changes(self):
        with self.blocked_geometry() as (entered, _workers):
            self.app._open_file(str(self.path))
            self.assertTrue(entered.wait(2))
            set_language("zh_CN")
            self.assertIn("正在读取 SN 交接文件摘要", self.summary_text())
        self.wait_for_summary()
        self.assertIn("SN 交接文件摘要", self.summary_text())
        self.assertNotIn("正在读取", self.summary_text())

    def test_worker_errors_are_distinct_from_missing_metadata_and_can_be_retried(self):
        with patch("hdf_io.read_handoff_info", side_effect=OSError("unreadable mesh")):
            self.app._open_file(str(self.path))
            self.wait_for_summary()
        self.assertIn("Cannot read SN handoff summary: unreadable mesh", self.summary_text())
        self.assertNotIn("This file has no SN handoff metadata", self.summary_text())
        self.app._show_handoff_summary()
        self.wait_for_summary()
        self.assertIn("SN handoff summary", self.summary_text())
        self.assertNotIn("Cannot read", self.summary_text())

    def test_timestamp_change_during_scan_retries_the_summary(self):
        with self.blocked_geometry() as (entered, _workers):
            self.app._open_file(str(self.path))
            self.assertTrue(entered.wait(2))
            stat = self.path.stat()
            os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        self.wait_for_summary()
        self.assertIn("SN handoff summary", self.summary_text())
        self.assertNotIn("This file has no SN handoff metadata", self.summary_text())
        self.assertTrue(self.app.hdf.cached_handoff_info()[0])


if __name__ == "__main__":
    unittest.main()
