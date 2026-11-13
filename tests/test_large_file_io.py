import stat
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from dataset_statistics import StatisticsCancelled, compute_statistics
from hdf_io import HdfManager


class LargeFileIoTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "source.h5"
        self.target = Path(self.directory.name) / "copy.h5"
        self.values = np.arange(-120, 120, dtype=np.float64).reshape(10, 6, 4)
        self.values[0, 0] = [np.nan, np.inf, -np.inf, 0]
        with h5py.File(self.path, "w") as hdf:
            hdf["volume"] = self.values
            hdf["vector"] = np.arange(10)
            hdf["scalar"] = 7
            hdf.create_dataset("empty", shape=(2, 3, 0), dtype="f8")
            # Huge logical shape, with no allocated data chunks.
            hdf.create_dataset(
                "huge", shape=(200000, 200, 20), chunks=(100, 100, 1), dtype="f8", fillvalue=3
            )
        self.manager = HdfManager()
        self.addCleanup(self.manager.close)
        self.manager.open(str(self.path))

    def test_open_browse_and_staged_edits_remain_read_only(self):
        self.manager.get_children("")
        self.manager.extract_2d_slice("volume", (1,))
        self.manager.write_cell("vector", 0, 0, 99)
        self.manager.rename_object("volume", "renamed")
        self.manager.create_group("", "new")
        self.manager.delete_object("scalar")
        self.assertEqual(self.manager._file.mode, "r")
        with h5py.File(self.path, "r") as source:
            self.assertEqual(source["vector"][0], 0)
            self.assertIn("volume", source)
            self.assertIn("scalar", source)
            self.assertNotIn("new", source)

    def test_save_returns_to_read_only_and_releases_clean_arrays(self):
        self.manager.write_cell("vector", 0, 0, 99)
        self.manager.save()
        self.assertEqual(self.manager._file.mode, "r")
        self.assertIsNone(self.manager.get_cached_data("vector"))
        self.assertEqual(self.manager.extract_2d_slice("vector", ())[0], 99)

    def test_failed_upgrade_retains_edits_and_allows_save_as(self):
        self.manager.write_cell("vector", 0, 0, 99)
        with h5py.File(self.path, "r"):
            with self.assertRaisesRegex(OSError, "Unsaved edits are retained"):
                self.manager.save()
            self.assertEqual(self.manager._file.mode, "r")
            self.assertTrue(self.manager.has_dirty_data)
            self.assertEqual(self.manager.read_data("vector")[0], 99)
            self.manager.save(str(self.target))
        self.assertEqual(self.manager._file.mode, "r")
        with h5py.File(self.target, "r") as hdf:
            self.assertEqual(hdf["vector"][0], 99)

    def test_write_failure_restores_read_mode_and_can_retry(self):
        self.manager.write_cell("vector", 0, 0, 99)
        with patch.object(self.manager, "_write_dataset", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                self.manager.save()
        self.assertEqual(self.manager._file.mode, "r")
        self.assertTrue(self.manager.has_dirty_data)
        self.manager.save()
        self.assertFalse(self.manager.has_dirty_data)

    def test_read_only_source_can_be_opened_and_saved_as(self):
        self.manager.close()
        self.path.chmod(stat.S_IREAD)
        try:
            self.manager.open(str(self.path))
            self.manager.write_cell("vector", 0, 0, 99)
            self.manager.save(str(self.target))
            self.assertEqual(self.manager._file.mode, "r")
            with h5py.File(self.path, "r") as hdf:
                self.assertEqual(hdf["vector"][0], 0)
            with h5py.File(self.target, "r") as hdf:
                self.assertEqual(hdf["vector"][0], 99)
        finally:
            self.path.chmod(stat.S_IREAD | stat.S_IWRITE)

    def test_huge_dataset_window_never_reads_or_caches_full_array(self):
        original = h5py.Dataset.__getitem__
        selections = []

        def read(dataset, selection, *args, **kwargs):
            selections.append(selection)
            return original(dataset, selection, *args, **kwargs)

        with patch.object(h5py.Dataset, "__getitem__", read):
            data = self.manager.extract_2d_slice(
                "huge", (17,), rows=slice(1000, 2000), columns=slice(100, 200)
            )
        self.assertEqual(selections, [(slice(1000, 2000), slice(100, 200), 17)])
        self.assertEqual(data.shape, (1000, 100))
        self.assertTrue(np.all(data == 3))
        self.assertIsNone(self.manager.get_cached_data("huge"))

    def test_slices_include_cached_and_renamed_edits(self):
        self.manager.write_cell("volume", 1, 2, 99)
        self.manager.rename_object("volume", "renamed")
        data = self.manager.extract_2d_slice("renamed", (3,), rows=slice(1, 3), columns=slice(2, 4))
        self.assertEqual(data[0, 0], 99)
        self.assertEqual(self.manager.extract_2d_slice("scalar", ()).item(), 7)
        self.assertEqual(self.manager.extract_2d_slice("empty", (0,)).shape, (0, 0))

    def test_block_statistics_match_numpy_without_filling_cache(self):
        self.assertEqual(self.manager.compute_statistics("volume"), compute_statistics(self.values))
        self.assertEqual(
            self.manager.compute_statistics("volume", (2,)),
            compute_statistics(self.values[:, :, 2]),
        )
        self.assertIsNone(self.manager.get_cached_data("volume"))
        self.assertEqual(self.manager.compute_statistics("scalar")["Total"], 1)
        self.assertEqual(self.manager.compute_statistics("empty")["Total"], 0)

    def test_statistics_read_bounded_blocks_and_can_cancel_between_reads(self):
        original = h5py.Dataset.__getitem__
        event = threading.Event()
        counts = []

        def read(dataset, selection, *args, **kwargs):
            data = original(dataset, selection, *args, **kwargs)
            counts.append(data.size)
            event.set()
            return data

        with patch.object(h5py.Dataset, "__getitem__", read):
            with self.assertRaises(StatisticsCancelled):
                self.manager.compute_statistics("huge", cancel_event=event)
        self.assertEqual(len(counts), 1)
        self.assertLessEqual(counts[0], 65536)
        self.assertIsNone(self.manager.get_cached_data("huge"))

    def test_statistics_include_unsaved_renamed_and_pasted_data(self):
        self.manager.write_cell("vector", 1, 0, -99)
        self.manager.rename_object("vector", "renamed")
        self.assertEqual(self.manager.compute_statistics("renamed")["Negative"], 1)
        self.manager.create_group("", "dest")
        self.manager.paste_object("dest", self.manager.capture_object("renamed"))
        self.assertEqual(self.manager.compute_statistics("dest/renamed")["Negative"], 1)

    def test_partial_save_retains_other_unsaved_arrays(self):
        self.manager.write_cell("vector", 0, 0, 99)
        self.manager.write_cell("volume", 0, 0, 88)
        self.manager.save(datasets={"vector"})
        self.assertEqual(self.manager.dirty_datasets, {"volume"})
        self.assertEqual(self.manager.get_cached_data("volume")[0, 0, 0], 88)


if __name__ == "__main__":
    unittest.main()
