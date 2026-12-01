import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from handoff_info import summary_rows
from hdf_io import HdfManager


def _write_handoff(path: Path) -> None:
    with h5py.File(path, "w") as hdf:
        transport = hdf.create_group("Input/TransportControls")
        transport.create_dataset("NeuGroupNum", data=[[3]])
        transport.create_dataset("PhoGroupNum", data=[[1]])
        transport.create_dataset("ScatterDegree", data=[[2]])
        hdf.create_dataset("Input/General/MaterialNum", data=[[2]])
        hdf.create_dataset("Input/General/FCMethod", data=np.array([[b"y", b"e", b"s"]]))
        hdf.create_dataset("Input/Acceleration/ProcessorNum", data=[[2, 2, 4]])
        hdf.create_dataset("Angle/QuadSets", data=np.zeros((8, 4)))
        hdf.create_dataset("CrossSection/ScatterInfo/ScatterXS", data=np.zeros((4, 4, 6)))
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
        self.assertEqual(info["sn_order"], 80)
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
        labels = [str(label) for label, _ in rows if label is not None]
        for expected in (
            "Total groups (neutron + photon):",
            "SN order:",
            "P order:",
            "Mesh cells:",
            "First-collision source switch (FCMethod):",
            "First-collision source arrays:",
            "Material count:",
            "Thread count:",
        ):
            self.assertIn(expected, labels)

    def test_summary_rows_for_missing_metadata(self):
        rows = summary_rows(None, "plain.h5")
        self.assertIn("This file has no SN handoff metadata.", [str(value) for _, value in rows])


if __name__ == "__main__":
    unittest.main()
