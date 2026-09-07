import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from app import App


class _FakeRoot:
    def __init__(self):
        self.cancelled_ids = []
        self.destroyed = False
        self.tk = SimpleNamespace(splitlist=lambda value: (value.strip("{}"),))

    def after_cancel(self, callback_id):
        self.cancelled_ids.append(callback_id)

    def destroy(self):
        self.destroyed = True


class _FakeHdf:
    def __init__(self):
        self.opened_path = None
        self.closed = False

    @property
    def is_open(self):
        return self.opened_path is not None and not self.closed

    def open(self, path):
        self.opened_path = path
        self.closed = False

    def close(self):
        self.closed = True


class _FakePanel:
    def __init__(self):
        self.loaded_hdf = None

    def load_hdf(self, hdf):
        self.loaded_hdf = hdf


class _FakeLabel:
    def __init__(self):
        self.text = None

    def config(self, **kwargs):
        self.text = kwargs.get("text")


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
        app._background_poll_id = "poll-id"
        app._update_statistics_menu_state = lambda: None
        app._update_title = lambda: None
        app._check_dirty_before_action = lambda: "proceed"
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


if __name__ == "__main__":
    unittest.main()
