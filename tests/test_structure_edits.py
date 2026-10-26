import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from hdf_clipboard import ClipboardError
from hdf_io import HdfManager


class StructureEditTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name) / "edits.h5"
        with h5py.File(self.path, "w") as hdf:
            group = hdf.create_group("group")
            group.attrs["label"] = "g"
            group.create_dataset("one", data=np.arange(6).reshape(2, 3))
            group.create_dataset("two", data=np.arange(4))
            hdf.create_dataset("top", data=[1, 2, 3])
        self.manager = HdfManager()
        self.manager.open(str(self.path))
        self.addCleanup(self.open_cleanup)

    def open_cleanup(self):
        self.manager.close()

    def names(self, path=""):
        return [child["name"] for child in self.manager.get_children(path)]

    def test_new_group_is_staged_then_saved(self):
        self.assertEqual(self.manager.create_group("", "new"), "new")
        self.assertEqual(self.manager.create_group("group", "nested"), "group/nested")
        self.assertEqual(self.manager.create_group("new", "child"), "new/child")

        self.assertEqual(self.names(), ["group", "new", "top"])
        self.assertEqual(self.names("new"), ["child"])
        self.assertNotIn("new", self.manager._file)
        self.assertTrue(self.manager.has_dirty_data)

        self.manager.save(datasets=set())

        with h5py.File(self.path, "r") as hdf:
            self.assertEqual(list(hdf), ["group", "new", "top"])
            self.assertIn("nested", hdf["group"])
            self.assertIn("child", hdf["new"])

    def test_new_group_rejects_bad_names_and_non_group_parents(self):
        with self.assertRaises(ClipboardError):
            self.manager.create_group("", "group")
        with self.assertRaises(ClipboardError):
            self.manager.create_group("", "top")
        with self.assertRaises(ClipboardError):
            self.manager.create_group("group/one", "child")
        with self.assertRaises(ClipboardError):
            self.manager.create_group("missing", "child")
        for name in ("", "   ", "a/b", ".", ".."):
            with self.subTest(name=name), self.assertRaises(ClipboardError):
                self.manager.create_group("", name)

    def test_rename_dataset_keeps_edits_and_hides_the_old_path(self):
        self.manager.write_cell("group/one", 0, 0, 99)

        renamed = self.manager.rename_object("group/one", "renamed")

        self.assertEqual(renamed, "group/renamed")
        self.assertEqual(self.names("group"), ["renamed", "two"])
        self.assertEqual(self.manager.dirty_datasets, {"group/renamed"})
        with self.assertRaises(KeyError):
            self.manager.read_data("group/one")
        with self.assertRaises(KeyError):
            self.manager.get_dataset_info("group/one")
        self.assertEqual(self.manager.read_data("group/renamed")[0, 0], 99)

        self.manager.save(datasets={"group/renamed"})

        with h5py.File(self.path, "r") as hdf:
            self.assertEqual(list(hdf["group"]), ["renamed", "two"])
            self.assertEqual(hdf["group/renamed"][0, 0], 99)

    def test_rename_group_keeps_unsaved_edits_in_children(self):
        self.manager.write_cell("group/one", 1, 2, 42)

        self.manager.rename_object("group", "folder")
        self.manager.save(datasets=self.manager.dirty_datasets | {"folder"})

        with h5py.File(self.path, "r") as hdf:
            self.assertEqual(hdf["folder/one"][1, 2], 42)

    def test_rename_group_that_holds_staged_objects(self):
        self.manager.create_group("group", "dest")
        self.manager.paste_object("group/dest", self.manager.capture_object("group/one"))

        self.manager.rename_object("group", "folder")

        self.assertEqual(self.names("folder/dest"), ["one"])
        self.manager.save(datasets=set())
        with h5py.File(self.path, "r") as hdf:
            self.assertIn("folder/dest/one", hdf)
            self.assertNotIn("group", hdf)

    def test_rename_group_moves_children_and_keeps_attributes(self):
        renamed = self.manager.rename_object("group", "folder")

        self.assertEqual(renamed, "folder")
        self.assertEqual(self.names(), ["folder", "top"])
        self.assertEqual(self.names("folder"), ["one", "two"])

        self.manager.save(datasets=set())

        with h5py.File(self.path, "r") as hdf:
            self.assertEqual(list(hdf), ["folder", "top"])
            self.assertEqual(dict(hdf["folder"].attrs), {"label": "g"})
            np.testing.assert_array_equal(hdf["folder/one"][:], np.arange(6).reshape(2, 3))

    def test_rename_parent_then_child_and_child_then_parent(self):
        self.manager.rename_object("group", "folder")
        self.manager.rename_object("folder/two", "three")
        self.assertEqual(self.names("folder"), ["one", "three"])
        self.manager.save(datasets=set())

        with h5py.File(self.path, "r") as hdf:
            self.assertIn("folder/three", hdf)
            self.assertNotIn("folder/two", hdf)

    def test_rename_child_then_parent(self):
        self.manager.rename_object("group/two", "three")
        self.manager.rename_object("group", "folder")
        self.assertEqual(self.names("folder"), ["one", "three"])
        self.manager.save(datasets=set())

        with h5py.File(self.path, "r") as hdf:
            self.assertIn("folder/three", hdf)
            self.assertNotIn("group", hdf)

    def test_three_levels_of_renames_save_and_reopen(self):
        self.manager.close()
        with h5py.File(self.path, "r+") as hdf:
            hdf.create_dataset("group/nested/data", data=[5, 6])
        self.manager.open(str(self.path))
        self.manager.rename_object("group", "folder")
        self.manager.rename_object("folder/nested", "child")
        self.manager.rename_object("folder/child/data", "values")
        self.manager.write_cell("folder/child/values", 0, 0, 99)

        self.manager.save()
        self.manager.close()

        with h5py.File(self.path, "r") as hdf:
            self.assertNotIn("group", hdf)
            np.testing.assert_array_equal(hdf["folder/child/values"][:], [99, 6])

    def test_rename_inside_shared_file_group_is_rejected_without_changes(self):
        self.manager.close()
        with h5py.File(self.path, "r+") as hdf:
            hdf["alias"] = hdf["group"]
        self.manager.open(str(self.path))

        with self.assertRaisesRegex(ClipboardError, "hard-linked Group"):
            self.manager.rename_object("group/one", "renamed")

        self.assertFalse(self.manager.has_dirty_data)
        self.assertEqual(self.names("group"), ["one", "two"])
        self.assertEqual(self.names("alias"), ["one", "two"])

    def test_failed_paste_creation_reverts_nested_renames_and_can_retry(self):
        self.manager.close()
        with h5py.File(self.path, "r+") as hdf:
            hdf.create_dataset("group/nested/data", data=[5, 6])
        self.manager.open(str(self.path))
        self.manager.rename_object("group", "folder")
        self.manager.rename_object("folder/nested", "child")
        self.manager.rename_object("folder/child/data", "values")
        self.manager.create_group("", "dest")
        self.manager.paste_object("dest", self.manager.capture_object("top"))

        with patch.object(h5py.Group, "create_dataset", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                self.manager.save()

        self.assertIn("group/nested/data", self.manager._file)
        self.assertNotIn("folder", self.manager._file)
        self.assertNotIn("dest", self.manager._file)
        self.assertTrue(self.manager.has_dirty_data)
        self.manager.save()
        self.manager.close()
        with h5py.File(self.path, "r") as hdf:
            self.assertIn("folder/child/values", hdf)
            np.testing.assert_array_equal(hdf["dest/top"][:], [1, 2, 3])

    def test_rename_staged_group_and_dataset(self):
        self.manager.create_group("", "dest")
        self.manager.paste_object("dest", self.manager.capture_object("group"))

        self.assertEqual(self.manager.rename_object("dest/group", "copied"), "dest/copied")
        self.assertEqual(self.names("dest"), ["copied"])
        self.assertEqual(self.names("dest/copied"), ["one", "two"])
        self.manager.write_cell("dest/copied/one", 0, 0, 5)
        self.assertEqual(
            self.manager.rename_object("dest/copied/one", "first"), "dest/copied/first"
        )
        self.assertEqual(self.manager.read_data("dest/copied/first")[0, 0], 5)

        self.manager.save(datasets=set())

        self.assertFalse(self.manager.has_dirty_data)
        with h5py.File(self.path, "r") as hdf:
            self.assertEqual(list(hdf["dest/copied"]), ["first", "two"])
            self.assertEqual(hdf["dest/copied/first"][0, 0], 5)

    def test_rename_conflicts_and_invalid_names(self):
        with self.assertRaises(ClipboardError):
            self.manager.rename_object("group/one", "two")
        with self.assertRaises(ClipboardError):
            self.manager.rename_object("group/one", "")
        with self.assertRaises(ClipboardError):
            self.manager.rename_object("group/one", "a/b")
        with self.assertRaises(ClipboardError):
            self.manager.rename_object("", "root")
        with self.assertRaises(KeyError):
            self.manager.rename_object("missing", "x")

        self.manager.rename_object("group/one", "renamed")
        with self.assertRaises(ClipboardError) as raised:
            self.manager.rename_object("group/two", "one")
        self.assertIn("unsaved rename", str(raised.exception))
        with self.assertRaises(KeyError):
            self.manager.rename_object("group/one", "again")

    def test_rename_back_to_the_original_name_cancels_the_move(self):
        self.manager.rename_object("group/one", "renamed")
        self.manager.rename_object("group/renamed", "one")

        self.assertEqual(self.names("group"), ["one", "two"])
        self.assertFalse(self.manager.has_staged_renames)
        self.manager.save(datasets=set())
        with h5py.File(self.path, "r") as hdf:
            self.assertIn("group/one", hdf)
            self.assertNotIn("group/renamed", hdf)

    def test_rename_child_back_after_parent_rename(self):
        self.manager.rename_object("group", "folder")
        self.manager.rename_object("folder/one", "first")
        self.manager.rename_object("folder/first", "one")

        self.assertEqual(self.names("folder"), ["one", "two"])
        self.manager.save(datasets=set())
        with h5py.File(self.path, "r") as hdf:
            self.assertIn("folder/one", hdf)
            self.assertNotIn("folder/first", hdf)
            self.assertNotIn("group", hdf)

    def test_rename_and_new_group_are_discarded_on_close(self):
        self.manager.rename_object("group/two", "three")
        self.manager.create_group("", "new")
        self.manager.close()

        with h5py.File(self.path, "r") as hdf:
            self.assertIn("group/two", hdf)
            self.assertNotIn("group/three", hdf)
            self.assertNotIn("new", hdf)

    def test_delete_after_rename_removes_the_new_path(self):
        self.manager.rename_object("group/two", "three")
        self.manager.delete_object("group/three")

        self.assertNotIn("group/three", self.names("group"))
        self.manager.save(datasets=set())
        with h5py.File(self.path, "r") as hdf:
            self.assertNotIn("group/three", hdf)
            self.assertIn("group/one", hdf)

    def test_rename_then_resized_dataset_saves_the_new_shape(self):
        self.manager.delete_columns("group/one", [1])
        self.manager.rename_object("group/one", "renamed")

        self.manager.save(datasets=self.manager.dirty_datasets)

        with h5py.File(self.path, "r") as hdf:
            self.assertEqual(hdf["group/renamed"].shape, (2, 2))
            np.testing.assert_array_equal(hdf["group/renamed"][:], [[0, 2], [3, 5]])

    def test_copy_after_rename_uses_display_names_and_cached_edits(self):
        self.manager.write_cell("group/one", 0, 1, 77)
        self.manager.rename_object("group/one", "data")
        self.manager.create_group("", "dest")

        self.manager.paste_object("dest", self.manager.capture_object("group"))

        self.assertEqual(self.names("dest/group"), ["data", "two"])
        self.assertEqual(self.manager.read_data("dest/group/data")[0, 1], 77)
        self.manager.save(datasets=set())
        with h5py.File(self.path, "r") as hdf:
            self.assertIn("group/data", hdf)
            self.assertNotIn("group/one", hdf)
            self.assertEqual(hdf["dest/group/data"][0, 1], 77)

    def test_copy_skips_staged_deletions(self):
        self.manager.delete_object("group/two")
        self.manager.create_group("", "dest")

        self.manager.paste_object("dest", self.manager.capture_object("group"))

        self.assertEqual(self.names("dest/group"), ["one"])
        self.manager.save(datasets=set())
        with h5py.File(self.path, "r") as hdf:
            self.assertNotIn("group/two", hdf)
            self.assertNotIn("dest/group/two", hdf)
            self.assertIn("dest/group/one", hdf)

    def test_save_as_applies_renames_to_the_copy(self):
        copy_path = Path(self.temp_dir.name) / "copy.h5"
        self.manager.rename_object("group", "folder")

        self.manager.save(target_path=str(copy_path), datasets=set())

        self.assertEqual(self.manager.filepath, str(copy_path))
        with h5py.File(copy_path, "r") as hdf:
            self.assertIn("folder", hdf)
            self.assertNotIn("group", hdf)
        with h5py.File(self.path, "r") as hdf:
            self.assertIn("group", hdf)
            self.assertNotIn("folder", hdf)

    def test_stored_dataset_paths_follow_renames(self):
        self.assertEqual(self.manager.stored_dataset_paths, {})

        self.manager.rename_object("group/two", "three")
        self.assertEqual(self.manager.stored_dataset_paths, {"group/three": "group/two"})

        self.manager.rename_object("group", "folder")
        self.assertEqual(
            self.manager.stored_dataset_paths,
            {"folder/one": "group/one", "folder/three": "group/two"},
        )

    def test_rename_preserves_hard_links(self):
        path = Path(self.temp_dir.name) / "links.h5"
        with h5py.File(path, "w") as hdf:
            group = hdf.create_group("g")
            group.create_dataset("a", data=np.arange(3))
            group["b"] = group["a"]
        manager = HdfManager()
        manager.open(str(path))

        manager.rename_object("g/a", "c")
        manager.save(datasets=set())
        manager.close()

        with h5py.File(path, "r") as hdf:
            self.assertEqual(list(hdf["g"]), ["b", "c"])
            self.assertEqual(
                h5py.h5o.get_info(hdf["g/b"].id).addr,
                h5py.h5o.get_info(hdf["g/c"].id).addr,
            )


if __name__ == "__main__":
    unittest.main()
