import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from hdf_io import HdfManager


class HdfManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.source_path = Path(self.temp_dir.name) / "source.h5"
        with h5py.File(self.source_path, "w") as hdf:
            group = hdf.create_group("group")
            group.create_dataset("matrix", data=np.arange(6).reshape(2, 3))
            group.create_dataset("volume", data=np.arange(24).reshape(2, 3, 4))
            hdf.create_dataset("vector", data=np.arange(4))

        self.manager = HdfManager()
        self.manager.open(str(self.source_path))

    def tearDown(self):
        self.manager.close()
        self.temp_dir.cleanup()

    def test_lists_groups_first_and_reads_multidimensional_slice(self):
        children = self.manager.get_children("")

        self.assertEqual([item["name"] for item in children], ["group", "vector"])
        self.assertEqual([item["type"] for item in children], ["group", "dataset"])
        self.assertEqual(
            self.manager.get_dataset_info("group/volume")["shape"],
            (2, 3, 4),
        )
        np.testing.assert_array_equal(
            self.manager.extract_2d_slice("group/volume", (2,)),
            np.arange(24).reshape(2, 3, 4)[:, :, 2],
        )

    def test_edits_cached_data_and_saves_to_original_file(self):
        self.manager.write_cell("group/matrix", 0, 1, 99)
        self.manager.write_region("group/matrix", 1, 0, [[7, 8]])

        self.assertTrue(self.manager.has_dirty_data)
        self.assertEqual(self.manager.dirty_datasets, {"group/matrix"})

        self.manager.save()

        self.assertFalse(self.manager.has_dirty_data)
        self.manager.close()
        with h5py.File(self.source_path, "r") as hdf:
            np.testing.assert_array_equal(hdf["group/matrix"][:], [[0, 99, 2], [7, 8, 5]])

    def test_save_as_without_edits_still_creates_a_copy(self):
        target_path = Path(self.temp_dir.name) / "copy.h5"

        self.manager.save(target_path=str(target_path), datasets=set())

        self.assertEqual(self.manager.filepath, str(target_path))
        self.assertTrue(target_path.exists())
        with h5py.File(target_path, "r") as hdf:
            np.testing.assert_array_equal(hdf["vector"][:], np.arange(4))

    def test_save_as_writes_edits_without_changing_source(self):
        target_path = Path(self.temp_dir.name) / "edited-copy.h5"
        self.manager.write_cell("vector", 2, 0, 42)

        self.manager.save(target_path=str(target_path))

        self.assertEqual(self.manager.filepath, str(target_path))
        self.assertFalse(self.manager.has_dirty_data)
        with h5py.File(self.source_path, "r") as source:
            self.assertEqual(source["vector"][2], 2)
        with h5py.File(target_path, "r") as target:
            self.assertEqual(target["vector"][2], 42)


if __name__ == "__main__":
    unittest.main()
