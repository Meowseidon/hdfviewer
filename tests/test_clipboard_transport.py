import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

import clipboard_transport
from clipboard_transport import PREFIX, cleanup_spool, is_token, load, publish, token_path
from hdf_clipboard import ClipboardDataset, ClipboardError, ClipboardGroup, ClipboardLink
from hdf_io import HdfManager


class ClipboardTransportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.spool = root / "spool"
        self.spool.mkdir()
        spool_patch = patch("clipboard_transport.spool_directory", return_value=self.spool)
        spool_patch.start()
        self.addCleanup(spool_patch.stop)

        self.source_path = root / "source.h5"
        with h5py.File(self.source_path, "w") as hdf:
            group = hdf.create_group("src")
            group.attrs["label"] = "hello"
            group.create_dataset("matrix", data=np.arange(6).reshape(2, 3), compression="gzip")
            group.create_dataset("null", data=h5py.Empty("i4"))
            group["alias"] = group["matrix"]
        self.manager = HdfManager()
        self.manager.open(str(self.source_path))
        self.addCleanup(self.manager.close)

    def publish_source(self):
        return publish(self.manager.capture_object("src"))

    def test_publish_and_load_round_trip(self):
        token = self.publish_source()

        self.assertTrue(is_token(token))
        path = token_path(token)
        self.assertIsNotNone(path)
        self.assertTrue(Path(path).is_file())
        self.assertTrue(Path(path).is_relative_to(self.spool))

        loaded = load(token)

        self.assertIsInstance(loaded, ClipboardGroup)
        self.assertEqual(loaded.name, "src")
        self.assertEqual([attribute.name for attribute in loaded.attributes], ["label"])
        nodes = {child.name: child for child in loaded.children}
        self.assertEqual(set(nodes), {"matrix", "alias", "null"})
        self.assertEqual(
            sorted(type(node).__name__ for node in nodes.values()),
            ["ClipboardDataset", "ClipboardDataset", "ClipboardLink"],
        )
        link = next(node for node in nodes.values() if isinstance(node, ClipboardLink))
        dataset = nodes[link.target]
        self.assertIsInstance(dataset, ClipboardDataset)
        np.testing.assert_array_equal(dataset.data, np.arange(6).reshape(2, 3))
        self.assertIsNone(nodes["null"].data)

    def test_rejects_foreign_or_broken_tokens(self):
        with self.assertRaises(ClipboardError):
            load("plain text")
        with self.assertRaises(ClipboardError):
            load(PREFIX + "not-json")
        with self.assertRaises(ClipboardError):
            load(PREFIX + json.dumps({"version": 99, "path": "x", "name": "y"}))
        with self.assertRaises(ClipboardError):
            load(PREFIX + json.dumps({"version": 1, "path": str(self.source_path), "name": "src"}))
        with self.assertRaises(ClipboardError):
            load(PREFIX + json.dumps({"version": 1, "path": "x", "name": "a/b"}))

        token = self.publish_source()
        Path(token_path(token)).unlink()
        with self.assertRaises(ClipboardError) as raised:
            load(token)
        self.assertIn("no longer available", str(raised.exception))

    def test_independent_process_loads_and_saves_after_publisher_exits(self):
        # Pass only the small token across the process boundary. No Python
        # snapshot or HDF handle survives from the publishing process.
        script = """
import sys
from pathlib import Path
import clipboard_transport
from hdf_io import HdfManager
clipboard_transport.spool_directory = lambda: Path(sys.argv[1])
manager = HdfManager()
manager.open(sys.argv[2])
try:
    if sys.argv[3] == 'publish':
        token = clipboard_transport.publish(manager.capture_object('src'))
        Path(sys.argv[4]).write_text(token, encoding='utf-8')
    else:
        token = Path(sys.argv[4]).read_text(encoding='utf-8')
        manager.paste_object('', clipboard_transport.load(token))
        manager.save()
finally:
    manager.close()
"""
        root = Path(self.directory.name)
        token_file = root / "token.txt"
        target = root / "target.h5"
        with h5py.File(target, "w"):
            pass
        self.manager.close()
        for path, action in ((self.source_path, "publish"), (target, "paste")):
            result = subprocess.run(
                [sys.executable, "-c", script, str(self.spool), str(path), action, str(token_file)],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self.assertEqual(result.returncode, 0, result.stderr)

        with h5py.File(target, "r") as hdf:
            np.testing.assert_array_equal(hdf["src/matrix"][:], np.arange(6).reshape(2, 3))
            self.assertEqual(hdf["src"].attrs["label"], "hello")
            self.assertEqual(hdf["src/matrix"].compression, "gzip")
            self.assertIsNone(hdf["src/null"].shape)
            self.assertEqual(hdf["src/alias"].id, hdf["src/matrix"].id)

    def test_cleanup_keeps_the_file_the_clipboard_points_at(self):
        first = token_path(self.publish_source())
        second = token_path(self.publish_source())
        old = time.time() - 3600
        os.utime(first, (old, old))
        os.utime(second, (old, old))

        cleanup_spool(exempt_path=second, max_age_seconds=1800)

        self.assertFalse(Path(first).exists())
        self.assertTrue(Path(second).exists())

    def test_cleanup_keeps_a_bounded_number_of_files(self):
        paths = [token_path(self.publish_source()) for _ in range(4)]
        for path in paths:
            os.utime(path, (time.time() - 10, time.time() - 10))

        with patch.object(clipboard_transport, "SPOOL_MAX_FILES", 2):
            cleanup_spool(max_age_seconds=3600)

        self.assertEqual(sum(Path(path).exists() for path in paths), 2)


if __name__ == "__main__":
    unittest.main()
