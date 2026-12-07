"""A runs cache keeps the timing it was made under (approx.timing_stamp) and stops a run under another
(approx.check_timing); no engine."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import approx  # noqa: E402


class RunsTiming(unittest.TestCase):
    def setUp(self):
        self.env = {k: os.environ.get(k) for k in ("ORRERY_TIMING", "ORRERY_TIMING_SET")}
        for k in self.env:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_stamp(self):
        now = approx.timing_stamp()
        approx.check_timing({"timing": now}, "c")
        approx.check_timing({}, "c")  # (a cache from before the stamp: taken as before)
        import json  # noqa: PLC0415
        import tempfile  # noqa: PLC0415

        from orrery import cache  # noqa: PLC0415

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(dict(cache.named_timing(""), noc_l1_net_xbar_in=0), f)
        os.environ["ORRERY_TIMING"] = f.name
        other = approx.timing_stamp()
        self.assertNotEqual(other, now)  # (a set file other than the defaults)
        with self.assertRaises(ValueError):
            approx.check_timing({"timing": now}, "c")
        os.environ.pop("ORRERY_TIMING")
        os.unlink(f.name)
        os.environ["ORRERY_TIMING_SET"] = "dram_bytes_per_cycle=48"
        with self.assertRaises(ValueError):
            approx.check_timing({"timing": now}, "c")


if __name__ == "__main__":
    unittest.main()
