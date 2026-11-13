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

    def test_delete_columns_saves_new_shape_and_preserves_dtype_and_attributes(self):
        with self.manager._writable_file():
            ds = self.manager._file["group/matrix"]
            ds.attrs["units"] = "cm"
            ds.attrs.create("version", np.array([2], dtype=np.int16))
        self.manager.write_cell("group/matrix", 0, 2, 99)

        self.manager.delete_columns("group/matrix", [1])

        self.assertEqual(self.manager.get_dataset_info("group/matrix")["shape"], (2, 2))
        self.assertEqual(self.manager._file["group/matrix"].shape, (2, 3))
        self.manager.save()
        self.manager.close()
        with h5py.File(self.source_path, "r") as hdf:
            ds = hdf["group/matrix"]
            np.testing.assert_array_equal(ds[:], [[0, 99], [3, 5]])
            self.assertEqual(ds.dtype, np.dtype(np.int64))
            self.assertEqual(ds.attrs["units"], "cm")
            self.assertEqual(ds.attrs.get_id("version").dtype, np.dtype(np.int16))

    def test_delete_columns_applies_to_all_pages_and_save_as_preserves_source(self):
        target = Path(self.temp_dir.name) / "deleted-columns.h5"
        original = np.arange(24).reshape(2, 3, 4)
        self.manager.delete_columns("group/volume", [0, 2])
        self.manager.save(target_path=str(target))
        self.manager.close()

        with h5py.File(target, "r") as hdf:
            np.testing.assert_array_equal(hdf["group/volume"][:], original[:, [1], :])
        with h5py.File(self.source_path, "r") as hdf:
            np.testing.assert_array_equal(hdf["group/volume"][:], original)

    def test_delete_all_columns_and_compressed_dataset(self):
        with self.manager._writable_file():
            self.manager._file.create_dataset(
                "compressed", data=np.arange(6).reshape(2, 3), compression="gzip", shuffle=True
            ).attrs["label"] = "keep"
        self.manager.delete_columns("compressed", [0, 1, 2])
        self.manager.delete_columns("group/matrix", [0, 1, 2])
        self.manager.save()
        self.manager.close()

        with h5py.File(self.source_path, "r") as hdf:
            self.assertEqual(hdf["compressed"].shape, (2, 0))
            self.assertEqual(hdf["compressed"].compression, "gzip")
            self.assertTrue(hdf["compressed"].shuffle)
            self.assertEqual(hdf["compressed"].attrs["label"], "keep")
            self.assertEqual(hdf["group/matrix"].shape, (2, 0))

    def test_delete_group_is_staged_hides_descendants_and_clears_their_edits(self):
        self.manager.write_cell("group/matrix", 0, 0, 99)
        self.manager.write_cell("vector", 0, 0, 88)
        self.manager.delete_object("group/matrix")
        self.manager.delete_object("group")

        self.assertEqual(self.manager.deleted_paths, {"group"})
        self.assertEqual([item["path"] for item in self.manager.iter_objects()], ["vector"])
        self.assertEqual([item["path"] for item in self.manager.get_children("")], ["vector"])
        self.assertIsNone(self.manager.get_cached_data("group/matrix"))
        self.assertEqual(self.manager.dirty_datasets, {"vector"})
        with self.assertRaises(KeyError):
            self.manager.read_data("group/volume")
        self.assertIn("group", self.manager._file)

        self.manager.save()
        self.manager.close()
        with h5py.File(self.source_path, "r") as hdf:
            self.assertNotIn("group", hdf)
            self.assertEqual(hdf["vector"][0], 88)

    def test_delete_dataset_save_as_changes_only_the_copy(self):
        target = Path(self.temp_dir.name) / "deleted-object.h5"
        self.manager.delete_object("group/matrix")
        self.assertTrue(self.manager.has_dirty_data)
        self.manager.save(target_path=str(target), datasets=set())
        self.assertFalse(self.manager.has_dirty_data)
        self.manager.close()

        with h5py.File(target, "r") as hdf:
            self.assertNotIn("group/matrix", hdf)
            self.assertIn("group/volume", hdf)
        with h5py.File(self.source_path, "r") as hdf:
            self.assertIn("group/matrix", hdf)

    def test_discarding_deletions_leaves_original_file_unchanged(self):
        self.manager.delete_columns("group/matrix", [1])
        self.manager.delete_object("group/volume")
        self.manager.close()
        self.manager.open(str(self.source_path))

        self.assertFalse(self.manager.has_dirty_data)
        self.assertEqual(self.manager.get_dataset_info("group/matrix")["shape"], (2, 3))
        self.assertEqual(self.manager.get_dataset_info("group/volume")["shape"], (2, 3, 4))

    def test_root_and_invalid_deletions_are_rejected_without_changes(self):
        for path in ("", "/", "."):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.manager.delete_object(path)
        with self.assertRaises(KeyError):
            self.manager.delete_object("missing")
        with self.assertRaises(ValueError):
            self.manager.delete_columns("vector", [0])
        with self.assertRaises(ValueError):
            self.manager.delete_columns("group/matrix", [3])
        self.assertFalse(self.manager.has_dirty_data)


if __name__ == "__main__":
    unittest.main()
