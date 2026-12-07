"""orrery_screen's prelude check: a design whose --snap-changed prelude (its enqueues before its
first fabric one) is not the base's runs on its own; prelude_ns reads it. No engine, a fake capture."""

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _screen():
    spec = importlib.util.spec_from_file_location("orrery_screen", ROOT / "tools" / "orrery_screen.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Cap:
    def __init__(self, ns, fabric_at):
        self.seq = [{"n": n, "fab": i >= fabric_at} for i, n in enumerate(ns)]


class TestPrelude(unittest.TestCase):
    def test_prelude_ns(self):
        scr = _screen()
        from orrery import approx
        with mock.patch.object(approx, "is_fabric", lambda c, e: e["fab"]):
            self.assertEqual(scr.prelude_ns(_Cap([3363, 3364, 3365, 3366, 3367], 3)), (3363, 3364, 3365))
            self.assertEqual(scr.prelude_ns(_Cap([5162, 5163, 5164, 5165], 3)), (5162, 5163, 5164))
            self.assertEqual(scr.prelude_ns(_Cap([7, 8], 0)), ())
            self.assertEqual(scr.prelude_ns(_Cap([7, 8], 5)), (7, 8))
            # (the same capture on both sides: equal, the pair takes the base's runs as before)
            self.assertEqual(scr.prelude_ns(_Cap([1, 2, 3], 2)), scr.prelude_ns(_Cap([1, 2, 3], 2)))


if __name__ == "__main__":
    unittest.main()
