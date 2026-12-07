"""approx_step --fill-l1-from's parts: an .npz's members in one pass (fill.npz_items), the DRAM
records of an l1_from file by enqueue (fill.l1_from_dram), the file's digest (fill.file_mark), the runs cache's fills mark (approx.check_fills) and the routing
summary's override (orrery.moe_routing.summary over)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from orrery import approx, fill  # noqa: E402


class _Cap:
    """Enqueues 3, 5, 9 run route_build (occurrences 0, 1, 2); 4 does not."""

    def __init__(self):
        self.seq = [{"n": n, "ranges": [{"pid": n, "devices": [0, 1]}]} for n in (3, 4, 5, 9)]

    def program(self, pid):
        return SimpleNamespace(kernel_names=["rt_reader"] if pid == 4 else ["route_build", "gu_compute"])


class TestFillL1From(unittest.TestCase):
    def test_dram_records_by_enqueue(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "f.npz"
            np.savez(f, **{"route_build|1|0|D|2|4096": np.arange(8, dtype=np.uint8),
                           "route_build|2|1|D|0|4096": np.ones(4, np.uint8),
                           "rt_compute|0|0|1,2|16": np.zeros(4, np.uint8),  # (L1: not a DRAM record)
                           "other|0|0|D|0|0": np.zeros(4, np.uint8)})
            z = np.load(f)
            items = list(fill.npz_items(f))
            self.assertEqual([k for k, _ in items], z.files)
            for k, v in items:
                self.assertEqual((v.dtype, v.tobytes()), (z[k].dtype, z[k].tobytes()))
            out = fill.l1_from_dram(_Cap(), f, "route_build")
            self.assertEqual(sorted(out), [5, 9])
            self.assertEqual(out[5][0], [(2, 4096, bytes(range(8)))])
            self.assertEqual(out[9][1], [(0, 4096, bytes([1] * 4))])
            m = fill.file_mark(f)
            self.assertEqual(m, fill.file_mark(f))
            g = Path(td) / "g.npz"
            np.savez(g, **{"route_build|0|0|D|0|0": np.zeros(4, np.uint8)})
            self.assertNotEqual(m, fill.file_mark(g))

    def test_occurrence_ranges(self):
        """An occurrence range "a-b" (tools/orrery_cbrec_fill.py: one record for a run of enqueues) stands for each of
        them, in l1_from_dram and l1_from alike."""
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "f.npz"
            np.savez(f, **{"route_build|1-2|0|D|2|4096": np.arange(4, dtype=np.uint8),
                           "route_build|0|1|D|0|64": np.ones(4, np.uint8)})
            out = fill.l1_from_dram(_Cap(), f, "route_build")
            self.assertEqual(sorted(out), [3, 5, 9])
            self.assertEqual(out[5][0], [(2, 4096, bytes(range(4)))])
            self.assertEqual(out[9][0], [(2, 4096, bytes(range(4)))])
            self.assertEqual(out[3], {1: [(0, 64, bytes([1] * 4))]})

    def test_check_fills(self):
        approx.check_fills({}, "x", "c")  # (an empty cache: any)
        approx.check_fills({"timing": "t"}, "x", "c")  # (no runs yet)
        approx.check_fills({("sys", 700, ()): 1, "fills": "x"}, "x", "c")
        approx.check_fills({("sys", 700, ()): 1}, None, "c")  # (as before: no mark either side)
        with self.assertRaises(ValueError):
            approx.check_fills({("sys", 700, ()): 1}, "x", "c")
        with self.assertRaises(ValueError):
            approx.check_fills({("sys", 700, ()): 1, "fills": "x"}, None, "c")
        with self.assertRaises(ValueError):
            approx.check_fills({("sys", 700, ()): 1, "fills": "x"}, "y", "c")


if __name__ == "__main__":
    unittest.main()
