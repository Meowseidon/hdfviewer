import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app import App, _SearchJob, _StatisticsJob
from dataset_statistics import STATISTICS_BLOCK_ELEMENTS
from search import DATA_SEARCH, NAME_SEARCH, STRING_SEARCH, SearchSummary
from table_panel import EDITING_BLOCK_BINDINGS, TablePanel


class _FakeRoot:
    def __init__(self):
        self.cancelled_ids = []
        self.destroyed = False
        self.tk = SimpleNamespace(splitlist=lambda value: (value.strip("{}"),))

    def after_cancel(self, callback_id):
        self.cancelled_ids.append(callback_id)

    def after(self, delay, callback):
        return "poll-id"

    def destroy(self):
        self.destroyed = True


class _FakeHdf:
    def __init__(self):
        self.opened_path = None
        self.closed = False

    @property
    def is_open(self):
        return self.opened_path is not None and not self.closed

    @property
    def filepath(self):
        return self.opened_path

    def open(self, path):
        self.opened_path = path
        self.closed = False

    def close(self):
        self.closed = True

    @staticmethod
    def read_handoff_info():
        return None


class _FakePanel:
    def __init__(self):
        self.loaded_hdf = None
        self.editing_blocked = False
        self.editing_calls = []
        self.current_dataset = None

    def load_hdf(self, hdf):
        self.loaded_hdf = hdf

    def show_handoff_summary(self, rows, hint=None):
        self.summary = (rows, hint)

    def set_editing_blocked(self, blocked):
        self.editing_blocked = blocked
        self.editing_calls.append(blocked)

    def sync_to_cache(self):
        pass


class _FakeLabel:
    def __init__(self):
        self.text = None

    def config(self, **kwargs):
        self.text = kwargs.get("text")


class _SearchHdf:
    filepath = "search.h5"
    is_open = True

    @staticmethod
    def iter_objects():
        return [{"name": "Needle", "path": "Needle", "type": "dataset"}]

    @staticmethod
    def get_cached_data(path):
        return None


class _FakeFindWindow:
    def __init__(self):
        self.statuses = []
        self.results = []
        self.finished = []

    def begin_search(self, query, mode):
        self.statuses.append(("begin", query, mode))

    def set_status(self, text):
        self.statuses.append(text)

    def add_results(self, results):
        self.results.extend(results)

    def finish(self, summary):
        self.finished.append(summary)

    def show_error(self, text):
        self.statuses.append(text)


class _FakeQueue:
    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)


class _FakeSheet:
    def __init__(self):
        self.disabled = []
        self.enabled = []

    def disable_bindings(self, *bindings):
        self.disabled.append(bindings)

    def enable_bindings(self, *bindings):
        self.enabled.append(bindings)


class AppLifecycleTests(unittest.TestCase):
    def _make_app(self):
        app = App.__new__(App)
        app.root = _FakeRoot()
        app.hdf = _FakeHdf()
        app.state = SimpleNamespace(
            open=lambda path: None,
            any_dirty=lambda: False,
        )
        app.tree_panel = _FakePanel()
        app.table_panel = _FakePanel()
        app.status_label = _FakeLabel()
        app._current_ds_path = None
        app._file_generation = 0
        app._closing = False
        app._find_window = None
        app._statistics_window = None
        app._search_queue = SimpleNamespace()
        app._statistics_queue = SimpleNamespace()
        app._search_generation = 3
        app._statistics_generation = 4
        app._search_active = SimpleNamespace(cancel_event=threading.Event())
        app._search_pending = SimpleNamespace(cancel_event=threading.Event())
        app._search_thread = object()
        app._statistics_active = SimpleNamespace(cancel_event=threading.Event())
        app._statistics_thread = object()
        app._background_editing_blocked = True
        app._background_poll_id = "poll-id"
        app._update_statistics_menu_state = lambda: None
        app._update_title = lambda: None
        app._check_dirty_before_action = lambda: "proceed"
        app._show_initial_summary = lambda: None
        return app

    def test_open_file_cancels_background_work_and_continues(self):
        app = self._make_app()
        search_active = app._search_active
        search_pending = app._search_pending
        statistics_active = app._statistics_active

        App._open_file(app, str(Path("example.h5")))

        self.assertEqual(app.hdf.opened_path, str(Path("example.h5")))
        self.assertIs(app.tree_panel.loaded_hdf, app.hdf)
        self.assertIs(app.table_panel.loaded_hdf, app.hdf)
        self.assertTrue(search_active.cancel_event.is_set())
        self.assertTrue(search_pending.cancel_event.is_set())
        self.assertTrue(statistics_active.cancel_event.is_set())
        self.assertIsNone(app._search_active)
        self.assertIsNone(app._statistics_active)
        self.assertEqual(app.root.cancelled_ids, ["poll-id"])
        self.assertEqual(app.status_label.text, f"Opened: {Path('example.h5')}")

    def test_name_search_pending_after_async_search_releases_editing_once(self):
        for active_mode in (DATA_SEARCH, STRING_SEARCH):
            with self.subTest(active_mode=active_mode):
                app = App.__new__(App)
                app.root = _FakeRoot()
                app.hdf = _SearchHdf()
                app.state = SimpleNamespace(dirty_datasets=())
                app.table_panel = _FakePanel()
                app.table_panel.current_dataset = "Needle"
                app._find_window = _FakeFindWindow()
                app._statistics_window = None
                app._search_queue = _FakeQueue()
                app._statistics_queue = _FakeQueue()
                app._file_generation = 1
                app._closing = False
                app._search_generation = 1
                app._statistics_generation = 0
                app._search_pending = None
                app._search_thread = object()
                app._statistics_active = None
                app._statistics_thread = None
                app._background_poll_id = None
                app._background_editing_blocked = False
                app._update_statistics_menu_state = lambda: None

                active = _SearchJob(
                    generation=1,
                    file_generation=1,
                    file_path="search.h5",
                    mode=active_mode,
                    query="old",
                    objects=(),
                    datasets=(),
                    dirty_data={},
                    cancel_event=threading.Event(),
                )
                app._set_background_editing_blocked(True)
                app._search_active = active

                App._start_find_search(app, "Needle", NAME_SEARCH)
                self.assertIsNotNone(app._search_pending)
                self.assertEqual(app._search_pending.mode, NAME_SEARCH)

                App._finish_search_job(app, active.generation, SearchSummary(0, 0, 1, 1))

                self.assertIsNone(app._search_active)
                self.assertIsNone(app._search_pending)
                self.assertFalse(app.table_panel.editing_blocked)
                self.assertEqual(app.table_panel.editing_calls, [True, False])
                self.assertEqual(len(app._find_window.finished), 1)

    def test_cancelled_statistics_worker_emits_cancel_and_restores_editing(self):
        app = App.__new__(App)
        app._statistics_queue = _FakeQueue()
        app._search_active = None
        app._search_pending = None
        app._statistics_active = None
        app._statistics_thread = object()
        app._statistics_window = None
        app._closing = False
        app._file_generation = 1
        app._background_editing_blocked = False
        app._update_statistics_menu_state = lambda: None
        app.table_panel = _FakePanel()
        app._set_background_editing_blocked(True)
        job = _StatisticsJob(
            generation=1,
            file_generation=1,
            dataset_path="dataset",
            scope="Entire Dataset",
            page_indices=(),
            data=np.ones(STATISTICS_BLOCK_ELEMENTS * 2, dtype=np.int64),
            cancel_event=threading.Event(),
        )
        job.cancel_event.set()
        app._statistics_active = job

        App._run_statistics_worker(app, job)

        self.assertEqual(app._statistics_queue.items, [("cancelled", 1)])
        App._handle_statistics_event(app, app._statistics_queue.items[0])
        self.assertIsNone(app._statistics_active)
        self.assertIsNone(app._statistics_thread)
        self.assertFalse(app.table_panel.editing_blocked)
        self.assertEqual(app.table_panel.editing_calls, [True, False])

    def test_file_drop_reaches_the_same_open_path(self):
        app = self._make_app()

        App._on_file_drop(app, SimpleNamespace(data="{d:/data/dropped.h5}"))

        self.assertEqual(app.hdf.opened_path, "d:/data/dropped.h5")

    def test_close_destroys_root_after_cancelling_background_work(self):
        app = self._make_app()

        App._on_close(app)

        self.assertTrue(app._closing)
        self.assertTrue(app.hdf.closed)
        self.assertTrue(app.root.destroyed)
        self.assertIsNone(app._search_active)
        self.assertIsNone(app._statistics_active)


class TablePanelEditingTests(unittest.TestCase):
    def test_editing_block_uses_only_edit_bindings_and_is_idempotent(self):
        panel = TablePanel.__new__(TablePanel)
        panel._current_ds_path = "dataset"
        panel._editing_blocked = False
        panel._modifications_enabled = True
        panel._sheet = _FakeSheet()

        panel.set_editing_blocked(True)
        panel.set_editing_blocked(True)
        panel.set_editing_blocked(False)
        panel.set_editing_blocked(False)

        self.assertEqual(panel._sheet.disabled, [EDITING_BLOCK_BINDINGS])
        self.assertEqual(panel._sheet.enabled, [("all",)])
        self.assertNotIn("all", EDITING_BLOCK_BINDINGS)
        self.assertFalse(panel._editing_blocked)
        self.assertTrue(panel._modifications_enabled)


if __name__ == "__main__":
    unittest.main()
