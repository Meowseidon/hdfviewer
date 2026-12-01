import hashlib
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from crud_support import CrudFixture

from hdf_compact import _chunks
from hdf_io import HdfManager
from i18n import set_language


def create_nullterm_string_file(path):
    """Write full-width S1 values through a NULLTERM type, like old writers."""
    with h5py.File(path, "w") as f:
        type_id = h5py.h5t.py_create(np.dtype("S1"))
        type_id.set_strpad(h5py.h5t.STR_NULLTERM)
        space = h5py.h5s.create_simple((1, 3), (1, 3))
        dataset = h5py.Dataset(h5py.h5d.create(f.id, b"FCMethod", type_id, space))
        dataset.id.write(
            h5py.h5s.ALL,
            h5py.h5s.ALL,
            np.array([[b"y", b"e", b"s"]], dtype="S1"),
            mtype=type_id,
        )


class RebuiltSaveTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.source = self.folder / "source.h5"
        self.target = self.folder / "target.h5"
        with h5py.File(self.source, "w", userblock_size=512, track_order=True) as f:
            f["large"] = np.arange(512 * 1024, dtype=np.float64)
            ds = f.create_dataset("keep/data", data=np.arange(12).reshape(3, 4), compression="gzip")
            ds.attrs["units"] = "cm"
            f["alias"] = ds
        with self.source.open("r+b") as stream:
            stream.write(b"user block marker")
        self.manager = HdfManager()
        self.addCleanup(self.manager.close)
        self.manager.open(str(self.source))

    def digest(self, path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def stage_changes(self):
        self.manager.delete_object("large")
        self.manager.write_cell("keep/data", 0, 0, 99)
        self.manager.rename_object("keep/data", "renamed")
        self.manager.create_group("", "new")

    def test_in_place_rebuild_compacts_and_preserves_edits_links_and_userblock(self):
        before = self.source.stat().st_size
        self.stage_changes()
        progress = []
        result = self.manager.save_rebuilt(on_progress=progress.append)
        self.assertLess(result["after_bytes"], before // 4)
        self.assertEqual(self.manager._file.mode, "r")
        self.assertFalse(self.manager.has_dirty_data)
        self.assertIsNone(self.manager.get_cached_data("keep/renamed"))
        self.assertTrue(progress)
        self.manager.close()
        with h5py.File(self.source, "r") as f:
            self.assertNotIn("large", f)
            self.assertNotIn("keep/data", f)
            self.assertIn("new", f)
            self.assertEqual(f["keep/renamed"][0, 0], 99)
            self.assertEqual(f["alias"].id, f["keep/renamed"].id)
            self.assertEqual(f["alias"].compression, "gzip")
            self.assertEqual(f["alias"].attrs["units"], "cm")
            self.assertEqual(list(f), ["keep", "alias", "new"])
            self.assertEqual(f.userblock_size, 512)
        self.assertTrue(self.source.read_bytes().startswith(b"user block marker"))
        self.assertFalse(list(self.folder.glob(".hdfviewer-save-*")))

    def test_save_as_rebuild_keeps_source_and_replaces_existing_destination(self):
        original = self.digest(self.source)
        self.target.write_bytes(b"previous destination")
        self.stage_changes()
        self.manager.save_rebuilt(str(self.target))
        self.assertEqual(self.digest(self.source), original)
        self.assertEqual(self.manager.filepath, str(self.target.resolve()))
        self.assertEqual(self.manager.read_data("keep/renamed")[0, 0], 99)
        self.assertLess(self.target.stat().st_size, self.source.stat().st_size // 4)

    def test_no_pending_edits_still_reclaims_previously_deleted_middle_data(self):
        self.manager.delete_object("large")
        self.manager.save()
        before = self.source.stat().st_size
        self.assertFalse(self.manager.has_dirty_data)
        self.manager.save_rebuilt()
        self.assertLess(self.source.stat().st_size, before // 4)

    def test_verification_failure_keeps_source_destination_and_pending_changes(self):
        original = self.digest(self.source)
        self.target.write_bytes(b"old destination")
        self.stage_changes()
        with (
            patch("hdf_compact.write_rebuilt", side_effect=RuntimeError("verification failed")),
            self.assertRaisesRegex(RuntimeError, "verification failed"),
        ):
            self.manager.save_rebuilt(str(self.target))
        self.assertEqual(self.digest(self.source), original)
        self.assertEqual(self.target.read_bytes(), b"old destination")
        self.assertEqual(self.manager.filepath, str(self.source))
        self.assertTrue(self.manager.has_dirty_data)

    def test_streaming_skips_deleted_data_and_avoids_full_scan_copy_and_source_hash(self):
        self.manager.close()
        with h5py.File(self.source, "r+") as f:
            f["retained"] = np.arange(128 * 1024, dtype=np.int64).reshape(256, 512)
        self.manager.open(str(self.source))
        self.manager.delete_object("large")
        read = h5py.Dataset.__getitem__
        source_reads = []

        def bounded_read(dataset, selection, *args, **kwargs):
            if Path(dataset.file.filename).resolve() == self.source.resolve():
                self.assertNotEqual(dataset.name, "/large")
                value = read(dataset, selection, *args, **kwargs)
                self.assertLessEqual(np.asarray(value).nbytes, 4096)
                source_reads.append(np.asarray(value).nbytes)
                return value
            return read(dataset, selection, *args, **kwargs)

        with (
            patch("hdf_io.shutil.copyfile", side_effect=AssertionError("whole-file copy")),
            patch("hdf_repair.scan_hdf", side_effect=AssertionError("metadata pre-scan")),
            patch("hdf_repair._hash_file", side_effect=AssertionError("whole-file source hash")),
            patch("hdf_compact.BLOCK_BYTES", 4096),
            patch.object(h5py.Dataset, "__getitem__", bounded_read),
        ):
            self.manager.save_rebuilt(str(self.target))
        self.assertEqual(sum(source_reads), 128 * 1024 * 8)
        with h5py.File(self.target, "r") as f:
            np.testing.assert_array_equal(
                f["retained"][...], np.arange(128 * 1024).reshape(256, 512)
            )

    def test_sparse_huge_dataset_keeps_only_allocated_chunks_and_filter_pipeline(self):
        self.manager.close()
        with h5py.File(self.source, "r+") as f:
            ds = f.create_dataset(
                "sparse",
                shape=(1_000_000_000,),
                chunks=(1024,),
                dtype="i8",
                fillvalue=3,
                compression="gzip",
                shuffle=True,
                fletcher32=True,
            )
            ds[5] = 9
        self.manager.open(str(self.source))
        self.manager.delete_object("large")
        self.manager.save_rebuilt(str(self.target))
        self.assertLess(self.target.stat().st_size, 100 * 1024)
        with h5py.File(self.target, "r") as f:
            ds = f["sparse"]
            self.assertEqual(ds.id.get_num_chunks(), 1)
            self.assertEqual(ds[5], 9)
            self.assertEqual(ds[-1], 3)
            self.assertEqual(ds.compression, "gzip")
            self.assertTrue(ds.shuffle)
            self.assertTrue(ds.fletcher32)

    def test_pasted_group_cycles_and_dirty_staged_arrays_are_preserved(self):
        self.manager.close()
        with h5py.File(self.source, "r+") as f:
            f["keep/loop"] = f["keep"]
        self.manager.open(str(self.source))
        item = self.manager.capture_object("keep")
        self.manager.create_group("", "new")
        self.manager.paste_object("new", item)
        self.manager.write_cell("new/keep/data", 0, 0, 88)
        self.manager.delete_object("large")
        self.manager.save_rebuilt(str(self.target))
        with h5py.File(self.target, "r") as f:
            self.assertEqual(f["new/keep"].id, f["new/keep/loop"].id)
            self.assertEqual(f["new/keep/data"][0, 0], 88)
            self.assertEqual(f["keep/data"][0, 0], 0)

    def test_edits_inside_group_alias_apply_to_all_group_links(self):
        self.manager.close()
        with h5py.File(self.source, "r+") as f:
            f["group_alias"] = f["keep"]
        self.manager.open(str(self.source))
        self.manager.delete_object("group_alias/data")
        self.manager.create_group("group_alias", "nested")
        self.manager.save_rebuilt(str(self.target))
        with h5py.File(self.target, "r") as f:
            self.assertEqual(f["keep"].id, f["group_alias"].id)
            self.assertNotIn("data", f["keep"])
            self.assertIn("nested", f["keep"])
            self.assertIn("alias", f)

    def test_corrupt_output_is_detected_without_reading_the_source_again(self):
        before = self.digest(self.source)
        self.stage_changes()
        write = h5py.Dataset.__setitem__

        def corrupt(dataset, selection, value):
            write(dataset, selection, value)
            if dataset.name == "/keep/renamed":
                write(dataset, (0, 0), -999)

        with (
            patch.object(h5py.Dataset, "__setitem__", corrupt),
            self.assertRaisesRegex(RuntimeError, "Verification failed"),
        ):
            self.manager.save_rebuilt(str(self.target))
        self.assertFalse(self.target.exists())
        self.assertEqual(self.digest(self.source), before)
        self.assertTrue(self.manager.has_dirty_data)
        self.assertEqual(self.manager.read_data("keep/renamed")[0, 0], 99)
        self.assertFalse(list(self.folder.glob(".hdfviewer-save-*")))
        self.manager.save_rebuilt(str(self.target))

    def test_changed_shapes_and_special_dataset_values_survive_streaming(self):
        self.manager.close()
        with h5py.File(self.source, "r+") as f:
            f["scalar"] = 7
            f["contiguous"] = np.arange(12).reshape(3, 4)
            f.create_dataset("chunked", data=np.arange(12).reshape(3, 4), chunks=(2, 2))
            f.create_dataset("empty", shape=(2, 0), dtype="f8")
            f.create_dataset("null", data=h5py.Empty("f"))
            f.create_dataset("text", data=["中文", "cat"], dtype=h5py.string_dtype())
            dtype = np.dtype([("name", h5py.string_dtype()), ("value", np.int32)])
            f["compound"] = np.array([("中文", 3)], dtype=dtype)
            f["nonfinite"] = [np.nan, np.inf, -np.inf, -0.0]
            f["soft"] = h5py.SoftLink("/keep/data")
            f["external"] = h5py.ExternalLink("missing.h5", "/data")
        self.manager.open(str(self.source))
        for name in ("contiguous", "chunked"):
            self.manager.delete_columns(name, [1])
        self.manager.delete_object("large")
        self.manager.save_rebuilt(str(self.target))
        with h5py.File(self.target, "r") as f:
            expected = np.delete(np.arange(12).reshape(3, 4), 1, axis=1)
            for name in ("contiguous", "chunked"):
                np.testing.assert_array_equal(f[name][...], expected)
            self.assertEqual(f["scalar"][()], 7)
            self.assertEqual(f["empty"].shape, (2, 0))
            self.assertIsNone(f["null"].shape)
            self.assertEqual(f["text"].asstr()[...].tolist(), ["中文", "cat"])
            self.assertEqual(f["compound"][0]["name"].decode(), "中文")
            np.testing.assert_array_equal(f["nonfinite"][...], [np.nan, np.inf, -np.inf, -0.0])
            self.assertEqual(f.get("soft", getlink=True).path, "/keep/data")
            self.assertEqual(f.get("external", getlink=True).filename, "missing.h5")

    def test_replace_failure_reopens_original_and_retains_pending_edits(self):
        original = self.digest(self.source)
        self.stage_changes()
        with (
            patch("hdf_io.os.replace", side_effect=PermissionError("destination is busy")),
            self.assertRaisesRegex(PermissionError, "destination is busy"),
        ):
            self.manager.save_rebuilt()
        self.assertEqual(self.digest(self.source), original)
        self.assertEqual(self.manager._file.mode, "r")
        self.assertTrue(self.manager.has_dirty_data)
        self.assertEqual(self.manager.read_data("keep/renamed")[0, 0], 99)

    def test_unsupported_reference_is_not_silently_excluded(self):
        self.manager.close()
        with h5py.File(self.source, "r+") as f:
            f.create_dataset("refs", data=[f["alias"].ref], dtype=h5py.ref_dtype)
        self.manager.open(str(self.source))
        original = self.digest(self.source)
        self.manager.delete_object("large")
        with self.assertRaisesRegex(ValueError, "refs"):
            self.manager.save_rebuilt()
        self.assertEqual(self.digest(self.source), original)
        self.assertTrue(self.manager.has_dirty_data)

    def test_nullterm_fixed_string_values_survive_rebuild(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "strings.h5"
            target = Path(folder) / "strings.rebuilt.h5"
            create_nullterm_string_file(source)
            manager = HdfManager()
            manager.open(str(source))
            try:
                manager.save_rebuilt(str(target))
            finally:
                manager.close()
            with h5py.File(target, "r") as f:
                dataset = f["FCMethod"]
                np.testing.assert_array_equal(
                    dataset[...], np.array([[b"y", b"e", b"s"]], dtype="S1")
                )
                self.assertEqual(dataset.id.get_type().get_strpad(), h5py.h5t.STR_NULLPAD)

    def test_plain_save_preserves_nullterm_fixed_string_values(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "strings.h5"
            create_nullterm_string_file(source)
            manager = HdfManager()
            manager.open(str(source))
            try:
                manager.write_cell("FCMethod", 0, 1, b"X")
                manager.save()
            finally:
                manager.close()
            with h5py.File(source, "r") as f:
                np.testing.assert_array_equal(
                    f["FCMethod"][...], np.array([[b"y", b"X", b"s"]], dtype="S1")
                )

    def test_chunk_iteration_matches_indexed_lookup_and_fallback(self):
        with h5py.File(self.source, "r") as f:
            dataset = f["keep/data"]
            enumerated = sorted(_chunks(dataset))
            indexed = []
            for index in range(dataset.id.get_num_chunks()):
                chunk = dataset.id.get_chunk_info(index)
                indexed.append((chunk.chunk_offset, chunk.size))
            self.assertTrue(indexed)
            self.assertEqual(enumerated, sorted(indexed))
            with patch("hdf_compact.MAX_ENUMERATED_CHUNKS", 0):
                fallback = sorted(_chunks(dataset))
            self.assertEqual(fallback, sorted(indexed))

    def test_destination_changed_during_work_is_not_overwritten(self):
        self.target.write_bytes(b"old destination")
        original = self.digest(self.source)
        self.manager.delete_object("large")

        def progress(_text):
            if self.target.read_bytes() == b"old destination":
                self.target.write_bytes(b"another application changed this")

        with self.assertRaisesRegex(RuntimeError, "destination changed"):
            self.manager.save_rebuilt(str(self.target), on_progress=progress)
        self.assertEqual(self.target.read_bytes(), b"another application changed this")
        self.assertEqual(self.digest(self.source), original)
        self.assertTrue(self.manager.has_dirty_data)


class RebuiltSaveUiTests(CrudFixture):
    def wait_for_save(self):
        deadline = time.monotonic() + 15
        while self.app._save_active and time.monotonic() < deadline:
            self.app.root.update()
            time.sleep(0.005)
        self.assertFalse(self.app._save_active, "Save worker did not finish")

    def test_background_save_keeps_tk_responsive_blocks_io_and_updates_identity(self):
        self.select("group/volume")
        self.panel.set_page_indices((2,))
        self.edit(0, 0, "123")
        entered, release = threading.Event(), threading.Event()
        original = self.app.hdf.save_rebuilt
        worker_threads = []

        def save(*args, **kwargs):
            worker_threads.append(threading.get_ident())
            entered.set()
            if not release.wait(10):
                raise TimeoutError("Test did not release worker")
            return original(*args, **kwargs)

        with patch.object(self.app.hdf, "save_rebuilt", side_effect=save):
            try:
                with patch("app.filedialog.asksaveasfilename", return_value=str(self.target)):
                    self.app._save_as_rebuilt()
                self.assertTrue(entered.wait(2))
                self.assertNotEqual(worker_threads, [threading.get_ident()])
                self.assertTrue(self.panel._io_blocked)
                self.assertTrue(self.app.tree_panel._io_blocked)
                self.assertTrue(self.app.save_progress.winfo_manager())
                self.assertEqual(self.app._file_menu.entrycget(0, "state"), "disabled")
                ticks = []
                self.app.root.after(0, lambda: ticks.append(True))
                self.app.root.update()
                self.assertEqual(ticks, [True])
                with patch.object(self.app.hdf, "extract_2d_slice") as read:
                    self.assertFalse(self.panel._load_scroll_buffer([1000, 0]))
                    self.assertFalse(self.panel.set_page_indices((1,)))
                    self.app._on_dataset_selected("other")
                    read.assert_not_called()
                with patch("app.messagebox.showinfo"):
                    self.app._on_close()
                self.assertFalse(self.app._closing)
                self.app._open_file(str(self.target))
                self.assertEqual(self.app.state.file, str(self.path.absolute()))
                set_language("zh_CN")
                self.assertEqual(self.app._file_menu.entrycget(3, "label"), "保存并重建")
            finally:
                release.set()
                self.wait_for_save()
        self.assertFalse(self.errors.called, self.errors.call_args_list)
        self.assertFalse(self.app.state.any_dirty())
        self.assertEqual(self.app.state.file, str(self.target.resolve()))
        self.assertEqual(self.panel.page_indices, (2,))
        self.assertFalse(self.panel._io_blocked)
        self.assertFalse(self.app.save_progress.winfo_manager())
        self.assertIn("已保存并重建", self.app.status_label.cget("text"))
        self.assertEqual(self.persisted("group/volume", copy=True)[0, 0, 2], 123)
        self.assertEqual(self.persisted("group/volume")[0, 0, 2], 2)
        self.assertFalse(self.callbacks, self.callbacks)

    def test_error_restores_controls_and_keeps_unsaved_values(self):
        self.select("group/matrix")
        self.edit(0, 0, "99")
        with patch.object(self.app.hdf, "save_rebuilt", side_effect=OSError("disk full")):
            self.app._save_rebuilt()
            self.wait_for_save()
        self.assertTrue(self.errors.called)
        self.assertTrue(self.app.state.any_dirty())
        self.assertFalse(self.panel._io_blocked)
        self.assertFalse(self.app.tree_panel._io_blocked)
        self.assertEqual(self.app._file_menu.entrycget(0, "state"), "normal")
        self.assertEqual(self.app.hdf.read_data("group/matrix")[0, 0], 99)
        self.assertEqual(self.persisted("group/matrix")[0, 0], 0)

    def test_invalid_input_and_cancelled_file_dialog_do_not_start_worker(self):
        self.select("small_int")
        self.edit(0, 0, "999")
        self.app._save_rebuilt()
        self.assertTrue(self.errors.called)
        self.assertFalse(self.app._save_active)
        with patch("app.filedialog.asksaveasfilename", return_value=""):
            self.app._save_as_rebuilt()
        self.assertFalse(self.app._save_active)
