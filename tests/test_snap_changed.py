"""orrery.capture.snap_changed_records (orrery_step.py --snap-changed): a buffer's snapshot written again only
when its bytes changed since the chip's last record at the same place; chips and places kept apart."""

from __future__ import annotations

import unittest

from orrery.capture import snap_changed_records


class SnapChanged(unittest.TestCase):
    def test_changed_only(self):
        last = {}
        a = [("D", 0, 0, 0x100, b"\x00" * 8), ("L", 1, 2, 0x40, b"ab")]
        self.assertEqual(snap_changed_records(a, 0, last), a)  # (first time: all)
        self.assertEqual(snap_changed_records(a, 0, last), [])  # (the same bytes again: none; the run's own kept)
        b = [("D", 0, 0, 0x100, b"\x01" * 8), ("L", 1, 2, 0x40, b"ab")]
        self.assertEqual(snap_changed_records(b, 0, last), [b[0]])  # (the host wrote anew: written)
        self.assertEqual(snap_changed_records(a, 1, last), a)  # (another chip: its own)
        c = [("D", 1, 0, 0x100, b"\x01" * 8), ("D", 0, 0, 0x140, b"\x01" * 8)]
        self.assertEqual(snap_changed_records(c, 0, last), c)  # (another bank, another address: new places)


class MockCapture(unittest.TestCase):
    """orrery_step.py's default for --snap-changed: on when every program the run takes was made by a mock."""

    def test_by_target(self):
        import importlib.util  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        spec = importlib.util.spec_from_file_location("orrery_step", Path(__file__).resolve().parents[1] / "tools" / "orrery_step.py")
        ks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ks)

        class P:
            def __init__(self, t):
                self.d = {"target": t}

        class Cap:
            def __init__(self, targets):
                self.t = targets

            def program(self, pid):
                return P(self.t[pid])

        e = [{"ranges": [{"pid": 1}, {"pid": 2}]}]
        self.assertTrue(ks.mock_capture(Cap({1: "mock", 2: "mock"}), e))
        self.assertFalse(ks.mock_capture(Cap({1: "mock", 2: "silicon"}), e))
        self.assertFalse(ks.mock_capture(Cap({1: "silicon", 2: "silicon"}), e))
        self.assertFalse(ks.mock_capture(Cap({}), []))


if __name__ == "__main__":
    unittest.main()
