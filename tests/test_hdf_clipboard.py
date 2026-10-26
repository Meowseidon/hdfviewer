import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from hdf_clipboard import ClipboardError
from hdf_io import HdfManager


class HdfClipboardTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        root = Path(self.temp_dir.name)
        self.source_path = root / "source.h5"
        self.target_path = root / "target.h5"
        backing_path = root / "backing.h5"

        with h5py.File(backing_path, "w") as hdf:
            hdf.create_dataset("data", data=np.arange(4, dtype="i4"))

        with h5py.File(self.source_path, "w") as hdf:
            group = hdf.create_group("src", track_order=True)
            group.attrs["label"] = "hello"
            group.attrs.create("version", np.array([2], dtype=np.int16))
            nested = group.create_group("nested")
            nested.create_dataset(
                "matrix",
                data=np.arange(6).reshape(2, 3),
                compression="gzip",
                shuffle=True,
                chunks=(1, 3),
            )
            nested["matrix"].attrs["units"] = "cm"
            group.create_dataset("volume", data=np.arange(24).reshape(2, 3, 4))
            group.create_dataset("null", data=h5py.Empty("i4"))
            group.create_dataset(
                "text",
                data=np.array([["alpha", "中文"]], dtype=object),
                dtype=h5py.string_dtype("utf-8"),
            )
            group["alias"] = nested["matrix"]
            group.create_dataset("scalar", data=np.int64(7))
            group.create_dataset(
                "compound",
                data=np.array([(1, 2.5), (3, 4.5)], dtype=[("id", "i4"), ("value", "f8")]),
            )

            hdf.create_dataset("ref", data=np.array([], dtype=h5py.ref_dtype))
            links = hdf.create_group("links")
            links["soft"] = h5py.SoftLink("/src/volume")
            links["external"] = h5py.ExternalLink("other.h5", "/data")
            layout = h5py.VirtualLayout(shape=(4,), dtype="i4")
            layout[:] = h5py.VirtualSource(str(backing_path), "data", shape=(4,))
            hdf.create_virtual_dataset("virtual", layout)
            hdf.create_dataset(
                "external", shape=(4,), dtype="i4", external=[("payload.bin", 0, 16)]
            )

        with h5py.File(self.target_path, "w") as hdf:
            hdf.create_dataset("keep", data=[1, 2, 3])
            hdf.create_group("dest")
            hdf.create_dataset("dest/blocker", data=[0])

        self.source = HdfManager()
        self.source.open(str(self.source_path))
        self.target = HdfManager()
        self.target.open(str(self.target_path))
        self.addCleanup(self.source.close)
        self.addCleanup(self.target.close)

    def copy(self, path):
        return self.source.capture_object(path)

    def test_paste_group_keeps_data_attributes_and_links_until_save(self):
        pasted = self.target.paste_object("dest", self.copy("src"))

        self.assertEqual(pasted, "dest/src")
        self.assertEqual(
            [child["name"] for child in self.target.get_children("dest")],
            ["src", "blocker"],
        )
        self.assertEqual(
            [child["name"] for child in self.target.get_children("dest/src")],
            ["nested", "alias", "compound", "null", "scalar", "text", "volume"],
        )
        self.assertNotIn("dest/src", self.target._file)
        self.assertTrue(self.target.has_dirty_data)
        np.testing.assert_array_equal(
            self.target.read_data("dest/src/nested/matrix"), np.arange(6).reshape(2, 3)
        )
        np.testing.assert_array_equal(
            self.target.read_data("dest/src/alias"), np.arange(6).reshape(2, 3)
        )
        self.assertIsNone(self.target.get_dataset_info("dest/src/null")["shape"])
        np.testing.assert_array_equal(
            self.target.read_data("dest/src/scalar"), np.array(7, dtype=np.int64)
        )

        self.target.save(datasets=set())

        self.assertFalse(self.target.has_dirty_data)
        with h5py.File(self.target_path, "r") as hdf:
            group = hdf["dest/src"]
            self.assertEqual(group.attrs["label"], "hello")
            self.assertEqual(group.attrs["version"].tolist(), [2])
            self.assertEqual(group.attrs.get_id("version").dtype, np.dtype(np.int16))
            self.assertTrue(
                group.id.get_create_plist().get_link_creation_order() & h5py.h5p.CRT_ORDER_TRACKED
            )
            matrix = group["nested/matrix"]
            np.testing.assert_array_equal(matrix[:], np.arange(6).reshape(2, 3))
            self.assertEqual(matrix.compression, "gzip")
            self.assertEqual(matrix.chunks, (1, 3))
            self.assertTrue(matrix.shuffle)
            self.assertEqual(dict(matrix.attrs), {"units": "cm"})
            self.assertIsNone(group["null"].shape)
            self.assertEqual(group["null"].dtype, np.dtype(np.int32))
            self.assertEqual(group["text"][:].tolist(), [[b"alpha", "中文".encode()]])
            self.assertEqual(
                h5py.h5o.get_info(group["nested/matrix"].id).addr,
                h5py.h5o.get_info(group["alias"].id).addr,
            )
            self.assertEqual(group["scalar"][()], 7)
            compound = group["compound"]
            self.assertEqual(compound.dtype.names, ("id", "value"))
            self.assertEqual(compound[:].tolist(), [(1, 2.5), (3, 4.5)])
        with h5py.File(self.source_path, "r") as hdf:
            self.assertIn("src", hdf)

    def test_capture_includes_unsaved_cell_edits(self):
        self.source.write_cell("src/nested/matrix", 0, 1, 99)
        self.target.paste_object("dest", self.copy("src"))

        self.target.save(datasets={"dest/src"})

        with h5py.File(self.target_path, "r") as hdf:
            self.assertEqual(hdf["dest/src/nested/matrix"][0, 1], 99)
        with h5py.File(self.source_path, "r") as hdf:
            self.assertEqual(hdf["src/nested/matrix"][0, 1], 1)
        self.assertEqual(self.source.dirty_datasets, {"src/nested/matrix"})

    def test_clipboard_is_a_snapshot_of_the_source(self):
        item = self.copy("src/nested/matrix")
        self.source.write_cell("src/nested/matrix", 0, 0, 99)

        self.target.paste_object("dest", item)

        np.testing.assert_array_equal(
            self.target.read_data("dest/matrix"), np.arange(6).reshape(2, 3)
        )

    def test_editing_a_paste_does_not_change_the_clipboard_or_another_paste(self):
        item = self.copy("src/nested/matrix")
        self.target.paste_object("dest", item)
        self.target.paste_object("", item)

        self.target.write_cell("dest/matrix", 0, 0, 99)

        self.assertEqual(item.data[0, 0], 0)
        np.testing.assert_array_equal(self.target.read_data("matrix"), np.arange(6).reshape(2, 3))
        self.target.save(datasets={"dest/matrix", "matrix"})
        with h5py.File(self.target_path, "r") as hdf:
            self.assertEqual(hdf["dest/matrix"][0, 0], 99)
            self.assertEqual(hdf["matrix"][0, 0], 0)

    def test_capture_rejects_new_children_in_existing_group(self):
        self.source.create_group("src", "unsaved")

        with self.assertRaisesRegex(ClipboardError, "containing unsaved new objects"):
            self.copy("src")

        self.assertIn("src/unsaved", self.source._staged)
        self.assertFalse(self.target.has_dirty_data)

    def test_capture_rejects_new_children_through_a_group_alias(self):
        self.source.close()
        with h5py.File(self.source_path, "r+") as hdf:
            hdf["other"] = hdf["src"]
        self.source.open(str(self.source_path))
        self.source.create_group("other", "unsaved")

        with self.assertRaisesRegex(ClipboardError, "containing unsaved new objects"):
            self.copy("src")

    def test_capture_finds_dirty_data_under_a_later_hard_link(self):
        # The walk encounters /src/alias before /src/nested/matrix.
        self.source.read_data("src/alias")
        self.source.write_cell("src/nested/matrix", 0, 0, 99)
        self.target.paste_object("dest", self.copy("src"))
        self.target.save()

        with h5py.File(self.target_path, "r") as hdf:
            self.assertEqual(hdf["dest/src/alias"][0, 0], 99)
            self.assertEqual(hdf["dest/src/nested/matrix"][0, 0], 99)

    def test_capture_does_not_reuse_stale_alias_cache_after_save(self):
        self.source.read_data("src/alias")
        self.source.write_cell("src/nested/matrix", 0, 0, 99)
        self.source.save()
        self.target.paste_object("dest", self.copy("src"))
        self.target.save()

        with h5py.File(self.target_path, "r") as hdf:
            self.assertEqual(hdf["dest/src/alias"][0, 0], 99)

    def test_copy_grown_chunked_data_expands_creation_bounds(self):
        # This fixture's matrix has an alias and the file contains references;
        # use a separate, reference-free Dataset for the structural edit.
        self.source.close()
        grow_path = Path(self.temp_dir.name) / "grow.h5"
        with h5py.File(grow_path, "w") as hdf:
            hdf.create_dataset(
                "matrix", data=np.arange(6).reshape(2, 3), chunks=(1, 3), compression="gzip"
            )
        self.source.open(str(grow_path))
        self.source.insert_entries("matrix", 1, [3])
        self.target.paste_object("dest", self.copy("matrix"))
        self.target.save()

        with h5py.File(self.target_path, "r") as hdf:
            dataset = hdf["dest/matrix"]
            np.testing.assert_array_equal(dataset[:], [[0, 1, 2, 0], [3, 4, 5, 0]])
            self.assertEqual(dataset.maxshape, (2, 4))
            self.assertEqual(dataset.chunks, (1, 3))
            self.assertEqual(dataset.compression, "gzip")

    def test_pasted_dataset_can_be_edited_before_save(self):
        self.target.paste_object("dest", self.copy("src/volume"))
        self.target.write_cell("dest/volume", 0, 0, -1)

        self.target.save(datasets=self.target.dirty_datasets)

        with h5py.File(self.target_path, "r") as hdf:
            self.assertEqual(hdf["dest/volume"][0, 0, 0], -1)
            self.assertEqual(hdf["dest/volume"].shape, (2, 3, 4))

    def test_paste_into_the_root_group(self):
        self.assertEqual(self.target.paste_object("", self.copy("src/volume")), "volume")

        self.assertEqual(
            [child["path"] for child in self.target.get_children("")],
            ["dest", "keep", "volume"],
        )
        self.target.save(datasets={"volume"})
        with h5py.File(self.target_path, "r") as hdf:
            self.assertIn("volume", hdf)

    def test_paste_rejects_existing_names_and_invalid_parents(self):
        self.target.paste_object("dest", self.copy("src/volume"))

        with self.assertRaises(ClipboardError):
            self.target.paste_object("dest", self.copy("src/volume"))
        with self.assertRaises(ClipboardError):
            self.target.paste_object("dest/blocker", self.copy("src"))
        with self.assertRaises(ClipboardError):
            self.target.paste_object("missing", self.copy("src"))

        self.target.delete_object("dest/volume")
        self.target.delete_object("dest")
        with self.assertRaises(ClipboardError):
            self.target.paste_object("dest", self.copy("src"))

    def test_unsaved_paste_is_discarded_when_the_file_closes(self):
        self.target.paste_object("dest", self.copy("src"))
        self.target.close()

        with h5py.File(self.target_path, "r") as hdf:
            self.assertNotIn("src", hdf["dest"])

    def test_delete_unsaved_group_removes_the_staged_tree(self):
        self.target.paste_object("dest", self.copy("src"))

        self.target.delete_object("dest/src")

        self.assertEqual([child["name"] for child in self.target.get_children("dest")], ["blocker"])
        self.assertFalse(self.target.has_dirty_data)
        self.target.save(datasets=set())
        with h5py.File(self.target_path, "r") as hdf:
            self.assertNotIn("src", hdf["dest"])

    def test_deleting_a_file_group_discards_pastes_below_it(self):
        self.target.paste_object("dest", self.copy("src"))

        self.target.delete_object("dest")

        self.assertEqual([child["path"] for child in self.target.get_children("")], ["keep"])
        self.target.save(datasets=set())
        with h5py.File(self.target_path, "r") as hdf:
            self.assertNotIn("dest", hdf)
            self.assertIn("keep", hdf)

    def test_delete_unsaved_object_linked_elsewhere_is_rejected(self):
        self.target.paste_object("dest", self.copy("src"))

        with self.assertRaises(ValueError) as raised:
            self.target.delete_object("dest/src/nested/matrix")

        self.assertIn("dest/src/alias", str(raised.exception))
        self.assertIsNotNone(self.target.get_dataset_info("dest/src/nested/matrix"))

    def test_capture_rejects_references_links_and_external_storage(self):
        for path in ("ref", "virtual", "external", "links"):
            with self.subTest(path=path), self.assertRaises(ClipboardError):
                self.copy(path)
        self.assertIsNotNone(self.copy("src"))
        self.assertEqual(self.source.estimate_object_size("src/nested/matrix"), 6 * 8)

    def test_save_as_with_only_pasted_objects_writes_the_copy(self):
        copy_path = Path(self.temp_dir.name) / "copy.h5"
        self.target.paste_object("dest", self.copy("src"))

        self.target.save(target_path=str(copy_path), datasets=set())

        self.assertEqual(self.target.filepath, str(copy_path))
        self.assertFalse(self.target.has_dirty_data)
        with h5py.File(copy_path, "r") as hdf:
            self.assertIn("dest/src", hdf)
        with h5py.File(self.target_path, "r") as hdf:
            self.assertNotIn("dest/src", hdf)


if __name__ == "__main__":
    unittest.main()
