import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from test_handoff_info import _write_handoff

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from extract_handoff_info import extract  # noqa: E402


class ExtractHandoffInfoTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "handoff.hdf"
        _write_handoff(self.path)

    def test_sn_order_is_derived_from_quad_sets_direction_count(self):
        info = extract(self.path)
        self.assertEqual(info["direction_num"], 8)
        self.assertEqual(info["sn_order"], 2)

    def test_non_square_direction_count_has_no_sn_order(self):
        with h5py.File(self.path, "a") as hdf:
            del hdf["Angle/QuadSets"]
            hdf.create_dataset("Angle/QuadSets", data=np.zeros((10, 4)))
        info = extract(self.path)
        self.assertIsNone(info["sn_order"])


if __name__ == "__main__":
    unittest.main()
