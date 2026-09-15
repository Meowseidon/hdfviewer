import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from dataset_statistics import (
    STATISTICS_BLOCK_ELEMENTS,
    StatisticsCancelled,
    compute_statistics,
    current_page,
    statistics_mask,
)
from search import (
    DATA_SEARCH,
    MAX_SEARCH_RESULTS,
    SEARCH_BLOCK_BYTES,
    SEARCH_BLOCK_ELEMENTS,
    STRING_BLOCK_ELEMENTS,
    STRING_CELL_BLOCK_ELEMENTS,
    STRING_SEARCH,
    DatasetMeta,
    block_elements_for_dtype,
    iter_block_slices,
    iter_name_matches,
    scan_datasets,
)
from table_panel import map_full_index_to_table, table_cells_for_statistics


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "search.h5"

    def tearDown(self):
        self.temp_dir.cleanup()

    def _metadata(self):
        with h5py.File(self.path, "r") as hdf:
            objects = []

            def visit(path, obj):
                if isinstance(obj, h5py.Dataset):
                    objects.append(
                        {
                            "path": path,
                            "shape": tuple(obj.shape),
                            "dtype": str(obj.dtype),
                            "dtype_obj": obj.dtype,
                            "size": obj.size,
                        }
                    )

            hdf.visititems(visit)
        return tuple(DatasetMeta.from_mapping(item) for item in objects)

    @staticmethod
    def _scan(path, metadata, query, mode, dirty_data=None):
        results = []
        summary = scan_datasets(
            str(path),
            metadata,
            query,
            mode,
            dirty_data=dirty_data,
            cancel_event=threading.Event(),
            on_results=results.extend,
        )
        return summary, results

    def test_name_search_traverses_unexpanded_nested_tree(self):
        with h5py.File(self.path, "w") as hdf:
            inner = hdf.create_group("Outer").create_group("Inner")
            inner.create_dataset("Temperature", data=np.arange(2))

        from hdf_io import HdfManager

        manager = HdfManager()
        manager.open(str(self.path))
        try:
            objects = manager.iter_objects()
            matches = list(iter_name_matches(objects, "temp"))
            self.assertEqual([item.location for item in matches], ["/Outer/Inner/Temperature"])
            self.assertEqual(matches[0].object_type, "Dataset")
            self.assertIn("parent: /Outer/Inner", matches[0].context)
            self.assertEqual(
                [item.object_path for item in iter_name_matches(objects, "OUT")], ["Outer"]
            )
            self.assertEqual(list(iter_name_matches(objects, "missing")), [])
        finally:
            manager.close()

    def test_string_search_only_uses_one_by_n_string_datasets(self):
        with h5py.File(self.path, "w") as hdf:
            hdf.create_dataset("char_row", data=np.array([[b"P", b"n", b"T", b"n"]]))
            hdf.create_dataset("multi_char_row", data=np.array([[b"AB", b"CD"]], dtype="S2"))
            hdf.create_dataset("vector", data=np.arange(4))
            hdf.create_dataset("column", data=np.arange(4).reshape(4, 1))
            hdf.create_dataset("numeric_row", data=np.arange(4).reshape(1, 4))

        metadata = self._metadata()
        summary, results = self._scan(self.path, metadata, "nT", STRING_SEARCH)
        self.assertEqual(summary.total_matches, 1)
        self.assertEqual(results[0].object_path, "char_row")
        self.assertEqual(results[0].index, (0, 1))
        self.assertIn("char 1", results[0].location)
        self.assertNotIn("b'", results[0].context)

        summary, results = self._scan(self.path, metadata, "BC", STRING_SEARCH)
        self.assertEqual(summary.total_matches, 1)
        self.assertEqual(results[0].object_path, "multi_char_row")
        self.assertEqual(results[0].index, (0, 0))
        self.assertNotIn("vector", {item.object_path for item in results})
        self.assertNotIn("column", {item.object_path for item in results})
        self.assertNotIn("numeric_row", {item.object_path for item in results})

    def test_full_search_covers_all_dataset_shapes_and_scalar_text(self):
        with h5py.File(self.path, "w") as hdf:
            hdf.create_group("GroupName").create_dataset(
                "volume", data=np.arange(24).reshape(2, 3, 4)
            )
            hdf["GroupName/volume"][1, 2, 3] = 314
            hdf.create_dataset("vector", data=np.array([1, 42, 7]))
            hdf.create_dataset("scalar", data=np.float64(123.45))
            hdf.create_dataset("words", data=np.array([b"Needle", b"other"], dtype="S6"))

        metadata = self._metadata()
        summary, results = self._scan(self.path, metadata, "314", DATA_SEARCH)
        self.assertEqual(summary.total_matches, 1)
        self.assertEqual(results[0].location, "/GroupName/volume [1, 2, 3]")

        summary, results = self._scan(self.path, metadata, "123", DATA_SEARCH)
        self.assertEqual(summary.total_matches, 1)
        self.assertEqual(results[0].location, "/scalar")

        summary, results = self._scan(self.path, metadata, "needle", DATA_SEARCH)
        self.assertEqual(summary.total_matches, 1)
        self.assertEqual(results[0].index, (0,))
        self.assertNotIn("b'", results[0].context)

        summary, results = self._scan(self.path, metadata, "groupname", DATA_SEARCH)
        self.assertEqual(summary.total_matches, 0)
        self.assertEqual(results, [])

        summary, results = self._scan(self.path, metadata, "", DATA_SEARCH)
        self.assertEqual(summary, summary.__class__(0, 0, 0, 0))
        self.assertEqual(results, [])

    def test_viewer_cache_can_read_scalar_datasets(self):
        with h5py.File(self.path, "w") as hdf:
            hdf.create_dataset("scalar", data=np.int64(7))

        from hdf_io import HdfManager

        manager = HdfManager()
        manager.open(str(self.path))
        try:
            data = manager.read_data("scalar")
            self.assertEqual(data.shape, ())
            self.assertEqual(data.item(), 7)
        finally:
            manager.close()

    def test_full_search_does_not_populate_viewer_cache(self):
        with h5py.File(self.path, "w") as hdf:
            hdf.create_dataset("unopened", data=np.array([111, 222]))

        from hdf_io import HdfManager

        manager = HdfManager()
        manager.open(str(self.path))
        try:
            metadata = [DatasetMeta.from_mapping(item) for item in manager.iter_dataset_metadata()]
            self.assertIsNone(manager.get_cached_data("unopened"))
            summary, _ = self._scan(self.path, metadata, "222", DATA_SEARCH)
            self.assertEqual(summary.total_matches, 1)
            self.assertIsNone(manager.get_cached_data("unopened"))
        finally:
            manager.close()

    def test_full_search_keeps_only_the_result_limit(self):
        with h5py.File(self.path, "w") as hdf:
            hdf.create_dataset("many", data=np.zeros(MAX_SEARCH_RESULTS + 17, dtype=np.int8))

        summary, results = self._scan(self.path, self._metadata(), "0", DATA_SEARCH)
        self.assertEqual(summary.total_matches, MAX_SEARCH_RESULTS + 17)
        self.assertEqual(summary.shown_matches, MAX_SEARCH_RESULTS)
        self.assertEqual(len(results), MAX_SEARCH_RESULTS)

    def test_search_uses_current_dirty_cache_values(self):
        with h5py.File(self.path, "w") as hdf:
            hdf.create_dataset("edited", data=np.array([1, 2, 3]))

        from hdf_io import HdfManager

        manager = HdfManager()
        manager.open(str(self.path))
        try:
            cached = manager.read_data("edited")
            cached[1] = 999
            metadata = [DatasetMeta.from_mapping(item) for item in manager.iter_dataset_metadata()]
            summary, results = self._scan(
                self.path,
                metadata,
                "999",
                DATA_SEARCH,
                dirty_data={"edited": cached},
            )
            self.assertEqual(summary.total_matches, 1)
            self.assertEqual(results[0].index, (1,))
            self.assertEqual(compute_statistics(cached)["Non-zero"], 3)
        finally:
            manager.close()

    def test_failed_dataset_is_reported_while_other_datasets_continue(self):
        with h5py.File(self.path, "w") as hdf:
            hdf.create_dataset("valid", data=np.array([10, 20]))

        metadata = (
            DatasetMeta("missing", (1,), np.dtype("int64"), 1),
            *self._metadata(),
        )
        summary, results = self._scan(self.path, metadata, "20", DATA_SEARCH)
        self.assertEqual(summary.total_matches, 1)
        self.assertEqual(results[0].object_path, "valid")
        self.assertEqual(len(summary.errors), 1)
        self.assertIn("missing", summary.errors[0])

    def test_search_scans_across_numeric_and_string_blocks(self):
        numeric_length = SEARCH_BLOCK_ELEMENTS * 2 + 3
        numeric = np.zeros(numeric_length, dtype=np.int64)
        numeric[SEARCH_BLOCK_ELEMENTS - 1] = 777
        numeric[SEARCH_BLOCK_ELEMENTS] = 888
        with h5py.File(self.path, "w") as hdf:
            hdf.create_dataset("large", data=numeric)
            chars = np.full(STRING_BLOCK_ELEMENTS + 1, b"x", dtype="S1")
            chars[-2:] = [b"B", b"C"]
            hdf.create_dataset("char_row", data=chars.reshape(1, -1))

        metadata = self._metadata()
        summary, results = self._scan(self.path, metadata, "888", DATA_SEARCH)
        self.assertEqual(summary.total_matches, 1)
        self.assertEqual(results[0].index, (SEARCH_BLOCK_ELEMENTS,))

        summary, results = self._scan(self.path, metadata, "BC", STRING_SEARCH)
        self.assertEqual(summary.total_matches, 1)
        self.assertEqual(results[0].index, (0, STRING_BLOCK_ELEMENTS - 1))

    def test_search_block_budget_limits_large_fixed_width_selectors(self):
        dtype = np.dtype("S4096")
        max_elements = block_elements_for_dtype(dtype, SEARCH_BLOCK_ELEMENTS)
        self.assertEqual(max_elements, SEARCH_BLOCK_BYTES // dtype.itemsize)
        self.assertLess(max_elements, SEARCH_BLOCK_ELEMENTS)
        selectors = list(iter_block_slices((SEARCH_BLOCK_ELEMENTS,), max_elements))
        self.assertEqual(selectors[0][0].stop, max_elements)
        self.assertEqual(
            block_elements_for_dtype(np.dtype("int64"), SEARCH_BLOCK_ELEMENTS),
            SEARCH_BLOCK_ELEMENTS,
        )
        self.assertEqual(
            block_elements_for_dtype(np.dtype("O"), STRING_BLOCK_ELEMENTS),
            STRING_CELL_BLOCK_ELEMENTS,
        )

    def test_scanners_use_the_dtype_budget_for_fixed_width_blocks(self):
        dtype = np.dtype("S4096")
        expected_block = SEARCH_BLOCK_BYTES // dtype.itemsize

        for mode, data in (
            (DATA_SEARCH, np.zeros(2 * expected_block, dtype=dtype)),
            (STRING_SEARCH, np.zeros((1, 2 * expected_block), dtype=dtype)),
        ):
            selectors = []

            def read_source(source, selector):
                selectors.append(selector)
                return source[selector]

            metadata = (DatasetMeta("large", data.shape, dtype, data.size),)
            with patch("search._read_source", side_effect=read_source):
                summary = scan_datasets(
                    "unused.h5",
                    metadata,
                    "not-present",
                    mode,
                    dirty_data={"large": data},
                )

            self.assertFalse(summary.errors)
            self.assertEqual(summary.processed_elements, data.size)
            self.assertEqual(len(selectors), 2)
            if mode == DATA_SEARCH:
                self.assertEqual(selectors[0][0].stop, expected_block)
            else:
                self.assertEqual(selectors[0][1].stop, expected_block)


class StatisticsTests(unittest.TestCase):
    def test_statistics_preserve_numpy_comparison_semantics(self):
        values = compute_statistics(np.array([-2, 0, 3, np.nan, np.inf, -np.inf]))
        self.assertEqual(
            values,
            {
                "Total": 6,
                "Zero": 1,
                "Non-zero": 5,
                "Positive": 2,
                "Negative": 2,
                "Non-negative": 3,
            },
        )
        self.assertEqual(
            compute_statistics(np.array([False, True, False])),
            {
                "Total": 3,
                "Zero": 2,
                "Non-zero": 1,
                "Positive": 1,
                "Negative": 0,
                "Non-negative": 3,
            },
        )
        self.assertEqual(compute_statistics(np.array([0, 2], dtype=np.uint32))["Negative"], 0)

    def test_statistics_masks_define_highlight_classification(self):
        values = np.array([-2.0, 0.0, 3.0, np.nan, np.inf, -np.inf])
        expected = {
            "Zero": [False, True, False, False, False, False],
            "Non-zero": [True, False, True, True, True, True],
            "Positive": [False, False, True, False, True, False],
            "Negative": [True, False, False, False, False, True],
            "Non-negative": [False, True, True, False, True, False],
        }
        for kind, mask in expected.items():
            np.testing.assert_array_equal(statistics_mask(values, kind), mask)

        bool_values = np.array([False, True])
        np.testing.assert_array_equal(statistics_mask(bool_values, "Zero"), [True, False])
        np.testing.assert_array_equal(statistics_mask(bool_values, "Non-zero"), [False, True])
        np.testing.assert_array_equal(statistics_mask(bool_values, "Positive"), [False, True])
        np.testing.assert_array_equal(statistics_mask(bool_values, "Negative"), [False, False])

        unsigned_values = np.array([0, 2], dtype=np.uint32)
        np.testing.assert_array_equal(statistics_mask(unsigned_values, "Positive"), [False, True])
        np.testing.assert_array_equal(statistics_mask(unsigned_values, "Negative"), [False, False])

    def test_table_cells_follow_statistics_masks(self):
        values = np.array([[-2.0, 0.0, 3.0], [np.nan, np.inf, -np.inf]])
        self.assertEqual(
            table_cells_for_statistics(values, "Zero"),
            [(0, 1)],
        )
        self.assertEqual(
            table_cells_for_statistics(values, "Non-zero"),
            [(0, 0), (0, 2), (1, 0), (1, 1), (1, 2)],
        )
        self.assertEqual(
            table_cells_for_statistics(values, "Positive"),
            [(0, 2), (1, 1)],
        )
        self.assertEqual(
            table_cells_for_statistics(values, "Negative"),
            [(0, 0), (1, 2)],
        )

    def test_statistics_reject_string_and_complex(self):
        with self.assertRaises(TypeError):
            compute_statistics(np.array([b"0"], dtype="S1"))
        with self.assertRaises(TypeError):
            compute_statistics(np.array([1 + 2j]))

    def test_statistics_cancellation_is_checked_between_blocks(self):
        class CancelAfterFirstBlock:
            def __init__(self):
                self.checks = 0

            def is_set(self):
                self.checks += 1
                return self.checks >= 3

        cancel_event = CancelAfterFirstBlock()
        data = np.ones(STATISTICS_BLOCK_ELEMENTS * 2, dtype=np.int64)
        with self.assertRaises(StatisticsCancelled):
            compute_statistics(data, cancel_event=cancel_event)
        self.assertGreaterEqual(cancel_event.checks, 3)

    def test_current_page_and_full_index_mapping(self):
        data_3d = np.arange(2 * 3 * 4).reshape(2, 3, 4)
        page = current_page(data_3d, [2])
        np.testing.assert_array_equal(page, data_3d[:, :, 2])
        self.assertFalse(page.flags.c_contiguous)
        self.assertEqual(
            compute_statistics(page),
            {
                "Total": 6,
                "Zero": 0,
                "Non-zero": 6,
                "Positive": 6,
                "Negative": 0,
                "Non-negative": 6,
            },
        )
        data_4d = np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
        np.testing.assert_array_equal(current_page(data_4d, [3, 4]), data_4d[:, :, 3, 4])
        location = map_full_index_to_table((3, 7, 19))
        self.assertEqual((location.row, location.column, location.page_indices), (3, 7, (19,)))
        location = map_full_index_to_table((3, 7, 19, 2))
        self.assertEqual((location.row, location.column, location.page_indices), (3, 7, (19, 2)))
        location = map_full_index_to_table((7,))
        self.assertEqual((location.row, location.column, location.page_indices), (7, 0, ()))


if __name__ == "__main__":
    unittest.main()
