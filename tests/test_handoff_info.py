import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from handoff_info import HandoffCancelled, _mesh_geometry, summary_rows
from hdf_io import HdfManager


def _write_handoff(path: Path, *, material_counts=None, input_file_widths=None) -> None:
    counts = material_counts or {}
    widths = input_file_widths or {}
    with h5py.File(path, "w") as hdf:
        transport = hdf.create_group("Input/TransportControls")
        transport.create_dataset("NeuGroupNum", data=[[3]])
        transport.create_dataset("PhoGroupNum", data=[[1]])
        transport.create_dataset("ScatterDegree", data=[[2]])
        transport.create_dataset("SnOrder", data=[[2]])
        hdf.create_dataset("Input/General/MaterialNum", data=[[2]])
        hdf.create_dataset("Input/General/FCMethod", data=np.array([[b"y", b"e", b"s"]]))
        hdf.create_dataset("Input/Acceleration/ProcessorNum", data=[[2, 2, 4]])
        hdf.create_dataset("Angle/QuadSets", data=np.zeros((8, 4)))
        hdf.create_dataset("Angle/DirectionNum", data=[[8]])
        hdf.create_dataset("CrossSection/ScatterInfo/ScatterXS", data=np.zeros((4, 4, 6)))
        for name in ("AbsorptionXS", "Heat", "NuFissionXS", "TotalXS"):
            hdf.create_dataset(f"CrossSection/{name}", data=np.zeros((4, counts.get(name, 2))))
        for name in ("ScatterGroupMax", "ScatterGroupMin"):
            hdf.create_dataset(
                f"CrossSection/ScatterInfo/{name}", data=np.zeros((4, counts.get(name, 2)))
            )
        hdf.create_dataset(
            "Geometry/MeshMaterial", data=np.array([[1], [2], [2]], dtype="i4")
        )
        hdf.create_dataset("Geometry/MeshNum", data=[[2, 2, 2, 8]])
        rows = []
        for z in (0.0, 1.0):
            for y in (0.0, 1.0):
                for x in (0.0, 1.0):
                    rows.append([0.5, 0.5, 1.0, x, x + 0.5, y, y + 0.5, z, z + 1.0])
        hdf.create_dataset("Geometry/MeshSize", data=np.array(rows, dtype="f8"))
        sources = hdf.create_group("Sources")
        for name in ("CollisionFluxMoments", "CollisionOrder", "CollisionPrefixFlux",
                     "DistriSource", "SourceSpectrum"):
            sources.create_dataset(name, data=np.zeros((1,)))
        if widths:
            input_file = hdf.create_group("InputFile")
            for name, width in widths.items():
                input_file.create_dataset(name, data=np.zeros((1, width)))


def _write_plain(path: Path) -> None:
    with h5py.File(path, "w") as hdf:
        hdf.create_dataset("data", data=np.arange(4))


class HandoffInfoTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "handoff.hdf"
        _write_handoff(self.path)
        self.manager = HdfManager()
        self.addCleanup(self.manager.close)

    def test_reads_group_orders_and_mesh(self):
        self.manager.open(str(self.path))
        info = self.manager.read_handoff_info()
        self.assertIsNotNone(info)
        self.assertEqual(info["total_group_num"], 4)
        self.assertEqual(info["neu_group_num"], 3)
        self.assertEqual(info["pho_group_num"], 1)
        self.assertEqual(info["direction_num"], 8)
        self.assertEqual(info["sn_order"], 2)  # declared SnOrder, 2·(2+2)=8 directions
        self.assertTrue(info["sn_order_consistent"])
        self.assertEqual(info["sn_order_sources"], [("SnOrder", 2), ("DirectionNum", 2), ("QuadSets", 2)])
        self.assertEqual(info["material_num"], 2)
        self.assertEqual(info["p_order"], 2)  # 6 moments / 2 materials - 1
        self.assertEqual(info["p_moment_num"], 9)
        self.assertEqual(info["mesh_num"], [2, 2, 2, 8])
        self.assertTrue(info["x_fastest"])
        self.assertTrue(info["cell_counts_match"])
        self.assertTrue(info["fc_enabled"])
        self.assertTrue(info["sources_has_five"])
        self.assertEqual(info["bounds"]["xmax"], 1.5)
        self.assertEqual(info["bounds"]["zmax"], 2.0)
        self.assertEqual(info["processor_num"], [2, 2, 4])
        self.assertEqual(info["thread_count"], 16)
        evidence = info["material_evidence"]
        self.assertTrue(evidence["agrees"])
        self.assertEqual(evidence["majority"], 2)
        self.assertEqual(evidence["entries"][0], {"path": "MaterialNum", "count": 2})

    def test_material_mismatch_reports_each_dataset(self):
        mismatch = Path(self.directory.name) / "mismatch.hdf"
        _write_handoff(mismatch, material_counts={"ScatterGroupMax": 13, "ScatterGroupMin": 13})
        self.manager.open(str(mismatch))
        info = self.manager.read_handoff_info()
        evidence = info["material_evidence"]
        self.assertFalse(evidence["agrees"])
        self.assertEqual(evidence["majority"], 2)

        rows = summary_rows(info, "mismatch.hdf")
        flagged = {str(row[0]): row for row in rows if row[0] is not None}
        self.assertEqual((str(flagged["ScatterGroupMax:"][1]), flagged["ScatterGroupMax:"][3]), ("13", "error"))
        self.assertEqual((str(flagged["ScatterGroupMin:"][1]), flagged["ScatterGroupMin:"][3]), ("13", "error"))
        self.assertEqual(str(flagged["AbsorptionXS:"][1]), "2")
        # Expanded rows are indented under the summary row.
        self.assertTrue(flagged["ScatterGroupMax:"][4])
        self.assertTrue(flagged["AbsorptionXS:"][4])

    def test_material_num_participates_in_material_count_checks(self):
        mismatch = Path(self.directory.name) / "material_num_mismatch.hdf"
        _write_handoff(mismatch)
        with h5py.File(mismatch, "a") as hdf:
            del hdf["Input/General/MaterialNum"]
            hdf["Input/General/MaterialNum"] = np.array([[5]])
        self.manager.open(str(mismatch))
        info = self.manager.read_handoff_info()
        evidence = info["material_evidence"]
        self.assertFalse(evidence["agrees"])
        self.assertEqual(evidence["majority"], 2)
        self.assertIn({"path": "MaterialNum", "count": 5}, evidence["entries"])

        rows = summary_rows(info, "mismatch.hdf")
        flagged = {str(row[0]): row for row in rows if row[0] is not None}
        self.assertEqual(
            (str(flagged["MaterialNum:"][1]), flagged["MaterialNum:"][3]), ("5", "error")
        )
        self.assertTrue(flagged["MaterialNum:"][4])

    def test_sn_order_mismatch_lists_each_source(self):
        mismatch = Path(self.directory.name) / "sn_mismatch.hdf"
        _write_handoff(mismatch)
        with h5py.File(mismatch, "a") as hdf:
            del hdf["Input/TransportControls/SnOrder"]
            hdf["Input/TransportControls/SnOrder"] = np.array([[6]])
            del hdf["Angle/DirectionNum"]
            hdf["Angle/DirectionNum"] = np.array([[80]])
        self.manager.open(str(mismatch))
        info = self.manager.read_handoff_info()
        self.assertFalse(info["sn_order_consistent"])
        self.assertEqual(
            info["sn_order_sources"],
            [("SnOrder", 6), ("DirectionNum", 8), ("QuadSets", 2)],
        )

        rows = summary_rows(info, "sn_mismatch.hdf")
        flagged = {str(row[0]): row for row in rows if row[0] is not None}
        self.assertEqual((str(flagged["DirectionNum:"][1]), flagged["DirectionNum:"][3]), ("8", "error"))
        self.assertEqual((str(flagged["QuadSets:"][1]), flagged["QuadSets:"][3]), ("2", "error"))
        self.assertEqual((str(flagged["SnOrder:"][1]), flagged["SnOrder:"][3]), ("6", None))
        self.assertTrue(flagged["SnOrder:"][4])

    def test_unparseable_direction_count_makes_sn_order_inconsistent(self):
        mismatch = Path(self.directory.name) / "sn_bad_direction.hdf"
        _write_handoff(mismatch)
        with h5py.File(mismatch, "a") as hdf:
            del hdf["Angle/DirectionNum"]
            hdf["Angle/DirectionNum"] = np.array([[10]])
        self.manager.open(str(mismatch))
        info = self.manager.read_handoff_info()
        self.assertFalse(info["sn_order_consistent"])
        self.assertEqual(info["sn_order"], 2)
        self.assertEqual(
            info["sn_order_sources"],
            [("SnOrder", 2), ("DirectionNum", None), ("QuadSets", 2)],
        )

        rows = summary_rows(info, "sn_bad_direction.hdf")
        flagged = {str(row[0]): row for row in rows if row[0] is not None}
        self.assertEqual(str(flagged["SN order:"][1]), "inconsistent")
        self.assertEqual(
            (str(flagged["DirectionNum:"][1]), flagged["DirectionNum:"][3]),
            ("unknown", "error"),
        )
        self.assertEqual(str(flagged["DirectionNum:"][2]), "(declared 10)")

    def test_p0_scatter_xs_participates_in_material_count(self):
        p0 = Path(self.directory.name) / "p0.hdf"
        _write_handoff(p0)
        with h5py.File(p0, "a") as hdf:
            hdf["Input/TransportControls/ScatterDegree"][...] = 0
            del hdf["CrossSection/ScatterInfo/ScatterXS"]
            hdf.create_dataset("CrossSection/ScatterInfo/ScatterXS", data=np.zeros((4, 4, 2)))
        self.manager.open(str(p0))
        info = self.manager.read_handoff_info()
        self.assertEqual(info["p_order"], 0)
        self.assertIn({"path": "ScatterXS", "count": 2}, info["material_evidence"]["entries"])
        self.assertTrue(info["material_evidence"]["agrees"])

    def test_bad_material_declaration_does_not_change_p_or_scatter_material_evidence(self):
        with h5py.File(self.path, "r+") as hdf:
            hdf["Input/General/MaterialNum"][...] = 3
        self.manager.open(str(self.path))
        info = self.manager.read_handoff_info()
        self.assertEqual(info["p_order"], 2)
        self.assertEqual(info["p_moment_num"], 9)
        self.assertTrue(info["p_order_consistent"])
        self.assertIn({"path": "ScatterXS", "count": 2}, info["material_evidence"]["entries"])
        self.assertEqual(info["material_evidence"]["majority"], 2)

    def test_conflicting_p_sources_are_shown_explicitly(self):
        with h5py.File(self.path, "r+") as hdf:
            hdf["Input/TransportControls/ScatterDegree"][...] = 1
        self.manager.open(str(self.path))
        info = self.manager.read_handoff_info()
        self.assertIsNone(info["p_order"])
        self.assertIsNone(info["p_moment_num"])
        self.assertFalse(info["p_order_consistent"])
        self.assertEqual(info["p_order_sources"], [("ScatterDegree", 1), ("ScatterXS", 2)])
        rows = summary_rows(info, self.path.name)
        flagged = {str(row[0]): row for row in rows if row[0] is not None}
        self.assertEqual((str(flagged["P order:"][1]), flagged["P order:"][3]), ("inconsistent", "error"))
        self.assertEqual(str(flagged["ScatterDegree:"][1]), "1")
        # ScatterXS appears once as a P source and again as material evidence.
        self.assertIn(
            ("ScatterXS:", "2", "error"),
            [(str(row[0]), str(row[1]), row[3]) for row in rows if row[0] is not None],
        )

    def test_inferred_p_is_not_reused_as_independent_scatter_material_evidence(self):
        with h5py.File(self.path, "r+") as hdf:
            del hdf["Input/TransportControls/ScatterDegree"]
        self.manager.open(str(self.path))
        info = self.manager.read_handoff_info()
        self.assertEqual(info["p_order"], 2)
        self.assertNotIn("ScatterXS", [entry["path"] for entry in info["material_evidence"]["entries"]])

    def test_mesh_ordering_check_spans_multiple_blocks(self):
        mesh_path = Path(self.directory.name) / "mesh.h5"
        nx = ny = 257  # 66,049 rows, so the scan crosses the chunk-size boundary.
        ordered = np.array(
            [
                [0.0, 0.0, 1.0, float(x), x + 0.5, float(y), y + 0.5, 0.0, 1.0]
                for y in range(ny)
                for x in range(nx)
            ],
            dtype="f8",
        )
        with h5py.File(mesh_path, "w") as hdf:
            geometry = _mesh_geometry(hdf.create_dataset("MeshSize", data=ordered))
        self.assertEqual(geometry["axis_counts"], (nx, ny, 1))
        self.assertTrue(geometry["x_fastest"])

        swapped = ordered[:, [0, 1, 2, 5, 6, 3, 4, 7, 8]]
        with h5py.File(mesh_path, "w") as hdf:
            geometry = _mesh_geometry(hdf.create_dataset("MeshSize", data=swapped))
        self.assertFalse(geometry["x_fastest"])

    def test_handoff_summary_is_cached_until_the_file_changes(self):
        self.manager.open(str(self.path))
        self.assertEqual(self.manager.cached_handoff_info(), (False, None))
        first = self.manager.read_handoff_info()
        self.assertEqual(self.manager.cached_handoff_info(), (True, first))
        self.assertIs(self.manager.read_handoff_info(), first)

        stat = self.path.stat()
        os.utime(self.path, (stat.st_atime, stat.st_mtime + 1))
        self.assertEqual(self.manager.cached_handoff_info(), (False, None))
        self.assertIsNot(self.manager.read_handoff_info(), first)

    def test_cancelling_mesh_scan_stops_before_the_next_read(self):
        cancel = threading.Event()
        original = h5py.Dataset.__getitem__
        reads = []

        def read(dataset, selection):
            data = original(dataset, selection)
            reads.append(selection)
            cancel.set()
            return data

        with h5py.File(self.path, "r") as hdf, patch.object(h5py.Dataset, "__getitem__", read):
            with self.assertRaises(HandoffCancelled):
                _mesh_geometry(hdf["Geometry/MeshSize"], cancel)
        self.assertEqual(len(reads), 1)

    def test_late_summary_cannot_replace_the_new_files_cache(self):
        self.manager.open(str(self.path))
        entered, release = threading.Event(), threading.Event()
        original = self.manager.read_handoff_info
        from handoff_info import read_handoff_info

        results = []

        def delayed(source, **kwargs):
            info = read_handoff_info(source, **kwargs)
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release summary")
            return info

        def worker():
            try:
                original()
            except HandoffCancelled:
                results.append("cancelled")

        other = Path(self.directory.name) / "plain.h5"
        _write_plain(other)
        with patch("hdf_io.read_handoff_info", side_effect=delayed):
            thread = threading.Thread(target=worker)
            thread.start()
            try:
                self.assertTrue(entered.wait(2))
                self.manager.open(str(other))
            finally:
                release.set()
                thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(results, ["cancelled"])
        self.assertEqual(self.manager.cached_handoff_info(), (False, None))
        self.assertIsNone(self.manager.read_handoff_info())
        self.assertEqual(self.manager.cached_handoff_info(), (True, None))

    def test_post_risk_rows_only_include_lines_wider_than_one_thousand(self):
        risky = Path(self.directory.name) / "post_risk.hdf"
        _write_handoff(
            risky,
            input_file_widths={"Line00001": 1000, "Line00002": 1001, "Line00010": 2000},
        )
        self.manager.open(str(risky))
        info = self.manager.read_handoff_info()
        self.assertEqual(
            [(entry["name"], entry["columns"]) for entry in info["post_risk_lines"]],
            [("Line00002", 1001), ("Line00010", 2000)],
        )

        rows = summary_rows(info, "post_risk.hdf")
        flagged = {str(row[0]): row for row in rows if row[0] is not None}
        self.assertEqual(
            (str(flagged["Post risk:"][1]), flagged["Post risk:"][3]), ("Present", "error")
        )
        self.assertEqual(
            (str(flagged["Line00002:"][1]), flagged["Line00002:"][3]), ("1,001 columns", "error")
        )
        self.assertTrue(flagged["Line00002:"][4])
        self.assertEqual(flagged["Line00002:"][5], "InputFile/Line00002")
        self.assertNotIn("Line00001:", flagged)

    def test_no_post_risk_rows_when_all_lines_fit(self):
        self.manager.open(str(self.path))
        info = self.manager.read_handoff_info()
        self.assertEqual(info["post_risk_lines"], [])
        rows = summary_rows(info, "handoff.hdf")
        self.assertNotIn("Post risk:", [str(row[0]) for row in rows if row[0] is not None])

    def test_switch_thread_and_post_risk_rows_point_at_datasets(self):
        risky = Path(self.directory.name) / "post_risk.hdf"
        _write_handoff(risky, input_file_widths={"Line00002": 1001})
        self.manager.open(str(risky))
        info = self.manager.read_handoff_info()
        rows = summary_rows(info, "post_risk.hdf")
        targets = {str(row[0]): row[5] if len(row) > 5 else None for row in rows if row[0] is not None}
        self.assertEqual(targets["First-collision source switch:"], "Input/General/FCMethod")
        self.assertEqual(targets["Thread count:"], "Input/Acceleration/ProcessorNum")
        self.assertEqual(targets["Line00002:"], "InputFile/Line00002")
        self.assertIsNone(targets["Total groups:"])

    def test_non_handoff_file_returns_none(self):
        plain = Path(self.directory.name) / "plain.h5"
        _write_plain(plain)
        self.manager.open(str(plain))
        self.assertIsNone(self.manager.read_handoff_info())

    def test_closed_manager_returns_none(self):
        self.assertIsNone(self.manager.read_handoff_info())

    def test_summary_rows_include_all_sections(self):
        self.manager.open(str(self.path))
        info = self.manager.read_handoff_info()
        rows = summary_rows(info, "handoff.hdf")
        by_label = {str(row[0]): row for row in rows if row[0] is not None}
        for expected in (
            "Total groups:",
            "SN order:",
            "P order:",
            "Mesh cells:",
            "First-collision source switch:",
            "First-collision source arrays:",
            "Material count:",
            "Thread count:",
        ):
            self.assertIn(expected, by_label)
        # Parenthetical details are preserved as right-aligned notes.
        self.assertEqual(str(by_label["Total groups:"][2]), "(neutron 3 + photon 1)")
        self.assertEqual(str(by_label["SN order:"][2]), "(directions 8)")
        self.assertEqual(str(by_label["P order:"][2]), "(9 moments)")

    def test_file_row_carries_size_in_megabytes(self):
        self.manager.open(str(self.path))
        info = self.manager.read_handoff_info()
        rows = summary_rows(info, "handoff.hdf", 8_140_608_152)
        by_label = {str(row[0]): row for row in rows if row[0] is not None}
        self.assertEqual(str(by_label["File:"][2]), "7,763 MB")

        rows = summary_rows(info, "handoff.hdf")
        by_label = {str(row[0]): row for row in rows if row[0] is not None}
        self.assertIsNone(by_label["File:"][2])

    def test_summary_rows_for_missing_metadata(self):
        rows = summary_rows(None, "plain.h5")
        self.assertIn(
            "This file has no SN handoff metadata.", [str(row[1]) for row in rows]
        )

    def test_sources_presence_labels(self):
        self.manager.open(str(self.path))
        info = self.manager.read_handoff_info()
        rows = summary_rows(info, "handoff.hdf")
        by_label = {str(row[0]): row for row in rows if row[0] is not None}
        # The fixture writes exactly five /Sources datasets.
        self.assertEqual(str(by_label["First-collision source arrays:"][1]), "Present")


if __name__ == "__main__":
    unittest.main()
