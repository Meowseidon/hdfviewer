import hashlib
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from hdf_repair import RepairCancelled, rebuild_hdf, scan_hdf


class HdfRepairTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.source = Path(self.directory.name) / "source.h5"
        self.target = Path(self.directory.name) / "rebuilt.h5"
        with h5py.File(self.source, "w") as hdf:
            hdf.attrs["title"] = "generated fixture"
            group = hdf.create_group("keep", track_order=True)
            group.attrs.create("version", [2], dtype=np.int16)
            matrix = group.create_dataset(
                "matrix",
                data=np.arange(60, dtype=np.float64).reshape(3, 4, 5),
                compression="gzip",
                compression_opts=3,
                shuffle=True,
                fletcher32=True,
            )
            matrix.attrs["units"] = "cm"
            hdf.create_dataset("Iteration/broken/child", data=[1, 2])
            hdf.create_dataset("Iteration/readable", data=[3, 4])

    def tearDown(self):
        self.directory.cleanup()

    def _corrupt_group_header(self):
        with h5py.File(self.source, "r") as hdf:
            address = h5py.h5o.get_info(hdf["Iteration/broken"].id).addr
        with self.source.open("r+b") as stream:
            stream.seek(address)
            stream.write(b"\xff" * 16)

    def _hash_source(self):
        return hashlib.sha256(self.source.read_bytes()).hexdigest()

    def test_corrupt_branch_detected_and_explicit_parent_exclusion_recovers_other_data(self):
        self._corrupt_group_header()
        before = self._hash_source()
        scan = scan_hdf(str(self.source))
        self.assertEqual([item.path for item in scan.issues], ["/Iteration/broken"])
        report = rebuild_hdf(str(self.source), str(self.target), ["/Iteration"], scan=scan)

        self.assertEqual(self._hash_source(), before)
        self.assertTrue(report["source_unchanged"])
        self.assertEqual(report["dataset_count"], 1)
        self.assertEqual(report["excluded_paths"], ["/Iteration"])
        with h5py.File(self.target, "r") as hdf:
            self.assertEqual(list(hdf), ["keep"])
            np.testing.assert_array_equal(hdf["keep/matrix"][:], np.arange(60).reshape(3, 4, 5))
            self.assertEqual(hdf["keep/matrix"].compression, "gzip")
            self.assertEqual(hdf["keep/matrix"].compression_opts, 3)
            self.assertTrue(hdf["keep/matrix"].fletcher32)
            self.assertEqual(hdf["keep/matrix"].attrs["units"], "cm")
            self.assertEqual(hdf["keep"].attrs.get_id("version").dtype, np.dtype(np.int16))
        saved_report = json.loads(
            Path(str(self.target) + ".repair.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            saved_report["output_sha256"], hashlib.sha256(self.target.read_bytes()).hexdigest()
        )
        self.assertFalse(list(self.target.parent.glob(".hdf-rebuild-*")))

    def test_exclude_only_broken_child_retains_readable_sibling(self):
        self._corrupt_group_header()
        rebuild_hdf(str(self.source), str(self.target), ["/Iteration/broken"])
        with h5py.File(self.target, "r") as hdf:
            self.assertEqual(list(hdf["Iteration"]), ["readable"])
            np.testing.assert_array_equal(hdf["Iteration/readable"][:], [3, 4])

    def test_unreadable_objects_are_never_silently_skipped(self):
        self._corrupt_group_header()
        before = self._hash_source()
        with self.assertRaisesRegex(ValueError, "explicitly excluded"):
            rebuild_hdf(str(self.source), str(self.target))
        self.assertEqual(self._hash_source(), before)
        self.assertFalse(self.target.exists())

    def test_source_and_existing_outputs_cannot_be_overwritten(self):
        before = self._hash_source()
        with self.assertRaises(ValueError):
            rebuild_hdf(str(self.source), str(self.source))
        self.target.write_bytes(b"existing data")
        with self.assertRaises(ValueError):
            rebuild_hdf(str(self.source), str(self.target))
        self.assertEqual(self.target.read_bytes(), b"existing data")
        self.assertEqual(self._hash_source(), before)

    def test_invalid_or_missing_exclusions_fail(self):
        for exclusions in (["/"], ["keep/../matrix"], ["missing"]):
            with self.subTest(exclusions=exclusions), self.assertRaises(ValueError):
                rebuild_hdf(str(self.source), str(self.target), exclusions)
        self.assertFalse(self.target.exists())
        self.assertFalse(list(self.target.parent.glob(".hdf-rebuild-*")))

    def test_cancellation_discards_temporary_output(self):
        cancel = threading.Event()

        def progress(text):
            if text.startswith("Copying"):
                cancel.set()

        with self.assertRaises(RepairCancelled):
            rebuild_hdf(
                str(self.source), str(self.target), cancel_event=cancel, on_progress=progress
            )
        self.assertFalse(self.target.exists())
        self.assertFalse(list(self.target.parent.glob(".hdf-rebuild-*")))

    def test_source_change_since_scan_requires_rescan(self):
        scan = scan_hdf(str(self.source))
        os.utime(self.source, ns=(self.source.stat().st_atime_ns, scan.mtime_ns + 1_000_000))
        with self.assertRaisesRegex(RuntimeError, "changed since scanning"):
            rebuild_hdf(str(self.source), str(self.target), scan=scan)

    def test_hard_links_cycles_and_symbolic_link_definitions_are_preserved(self):
        with h5py.File(self.source, "r+") as hdf:
            hdf["alias"] = hdf["keep/matrix"]
            hdf["keep/loop"] = hdf["keep"]
            hdf["soft"] = h5py.SoftLink("/keep/matrix")
            hdf["external"] = h5py.ExternalLink("missing.h5", "/data")
        report = rebuild_hdf(str(self.source), str(self.target))
        with h5py.File(self.target, "r") as hdf:
            self.assertEqual(hdf["alias"].id, hdf["keep/matrix"].id)
            self.assertEqual(hdf["keep"].id, hdf["keep/loop"].id)
            self.assertEqual(hdf.get("external", getlink=True).filename, "missing.h5")
        self.assertEqual(set(report["symbolic_links"]), {"/external", "/soft"})

    def test_reference_objects_require_explicit_exclusion(self):
        with h5py.File(self.source, "r+") as hdf:
            hdf.create_dataset("refs", data=[hdf["keep/matrix"].ref], dtype=h5py.ref_dtype)
        scan = scan_hdf(str(self.source))
        self.assertIn("/refs", [issue.path for issue in scan.issues])
        with self.assertRaises(ValueError):
            rebuild_hdf(str(self.source), str(self.target), scan=scan)
        rebuild_hdf(str(self.source), str(self.target), ["/refs"], scan=scan)

    def test_scalars_empty_null_variable_strings_nan_and_compound_values_verify(self):
        with h5py.File(self.source, "r+") as hdf:
            hdf.attrs["null"] = h5py.Empty("f")
            hdf.create_dataset("scalar", data=np.float64(np.nan))
            hdf.create_dataset("empty", shape=(2, 0), dtype=np.int32)
            hdf.create_dataset("null", data=h5py.Empty("f"))
            hdf.create_dataset("text", data=["abc", "中文"], dtype=h5py.string_dtype())
            dtype = np.dtype([("name", h5py.string_dtype()), ("value", np.int32)])
            hdf.create_dataset("compound", data=np.array([("cat", 3)], dtype=dtype))
        report = rebuild_hdf(str(self.source), str(self.target))
        self.assertEqual(report["dataset_count"], 8)
        with h5py.File(self.target, "r") as hdf:
            self.assertEqual(hdf["text"].asstr()[:].tolist(), ["abc", "中文"])
            self.assertIsNone(hdf["null"].shape)

    def test_content_verification_failure_publishes_nothing(self):
        copy = h5py.Group.copy

        def corrupt_copy(group, source, dest, name=None, **kwargs):
            result = copy(group, source, dest, name=name, **kwargs)
            if name == "matrix":
                dest[name][0, 0, 0] = -999
            return result

        before = self._hash_source()
        with (
            patch.object(h5py.Group, "copy", corrupt_copy),
            self.assertRaisesRegex(RuntimeError, "content differs"),
        ):
            rebuild_hdf(str(self.source), str(self.target))
        self.assertFalse(self.target.exists())
        self.assertFalse(Path(str(self.target) + ".repair.json").exists())
        self.assertFalse(list(self.target.parent.glob(".hdf-rebuild-*")))
        self.assertEqual(self._hash_source(), before)

    def test_save_preflight_rejects_corrupt_group_before_writing_other_edits(self):
        from hdf_io import HdfManager

        self._corrupt_group_header()
        before = self._hash_source()
        manager = HdfManager()
        manager.open(str(self.source))
        try:
            manager.write_cell("keep/matrix", 0, 0, -99)
            manager.delete_object("Iteration")
            with self.assertRaisesRegex(RuntimeError, "Repair / Rebuild HDF"):
                manager.save()
            self.assertTrue(manager.has_dirty_data)
        finally:
            manager.close()
        self.assertEqual(self._hash_source(), before)


if __name__ == "__main__":
    unittest.main()
