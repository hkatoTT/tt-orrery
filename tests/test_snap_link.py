"""orrery.capture.snapshot_file: an enqueue's snapshot, None when the capture has none, and an error when the
snapshot is a link whose target is gone (an assembled or sliced case whose source directory was removed: a run would go
on with zeros where the host wrote)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from orrery.capture import read_snapshot, snapshot_file


class SnapshotFile(unittest.TestCase):
    def test_present_missing_dangling(self):
        with tempfile.TemporaryDirectory() as td:
            src, dump = Path(td) / "src", Path(td) / "case" / "dump"
            src.mkdir()
            dump.mkdir(parents=True)
            rec = bytes([ord("D"), 0, 0, 0, 1, 0, 0, 0]) + (0x40).to_bytes(8, "little") + (4).to_bytes(4, "little") + b"abcd"
            (src / "snap_7.bin").write_bytes(rec)
            os.symlink(src / "snap_7.bin", dump / "snap_7.bin")
            (dump / "snap_8.bin").write_bytes(rec)
            self.assertEqual(read_snapshot(snapshot_file(dump, 7)), [("D", 0, 1, 0, 0x40, b"abcd")])  # (a link: read)
            self.assertEqual(snapshot_file(dump, 8), dump / "snap_8.bin")  # (a file)
            self.assertIsNone(snapshot_file(dump, 9))  # (none taken for that enqueue)
            (src / "snap_7.bin").unlink()
            with self.assertRaises(FileNotFoundError):  # (the link's target removed: not taken for "no snapshot")
                snapshot_file(dump, 7)


if __name__ == "__main__":
    unittest.main()
