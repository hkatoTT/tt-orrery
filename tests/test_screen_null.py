"""orrery_screen's null design: a design capture the same as the base, against the base's runs, comes out as the base
exactly, nothing simulated again, in every form (on the 128-user real-routing form a null design whose first pass
does not take the base's rounds comes out +0.11 % and runs every sample again). It runs the engine on a capture's first
enqueues, so it is opt-in: ORRERY_TEST_SCREEN_CASE=<a captured 32-chip decode step> (ORRERY_TEST_SCREEN_COUNT enqueues
of it, default 200), ORRERY_LIB as for any run. About 1-2 minutes a form on 3 threads."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASE = os.environ.get("ORRERY_TEST_SCREEN_CASE")


def _screen():
    spec = importlib.util.spec_from_file_location("orrery_screen", ROOT / "tools" / "orrery_screen.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@unittest.skipUnless(CASE, "ORRERY_TEST_SCREEN_CASE not set (an engine run on a capture)")
class TestNullDesign(unittest.TestCase):
    def _null(self, users, routing):
        sc = _screen()
        form = f"--level program {sc.COMMON} {sc.FORMS[(users, routing)]}".split()
        count = os.environ.get("ORRERY_TEST_SCREEN_COUNT", "200")
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        step = [sys.executable, str(ROOT / "tools" / "orrery_approx_step.py")]
        with tempfile.TemporaryDirectory() as d:
            env.setdefault("ORRERY_CACHE_DIR", str(Path(d) / "cache"))
            common = ["-", CASE, "--chips", "", "--threads", "3", "--count", count, *form, "--strat-member", "0"]
            b = subprocess.run(step + common + ["--runs-cache", f"{d}/b.pkl", "--json", f"{d}/b.json"], env=env,
                               capture_output=True, text=True)
            self.assertEqual(b.returncode, 0, b.stdout[-2000:] + b.stderr[-2000:])
            dz = subprocess.run(step + common + ["--base-runs", f"{d}/b.pkl", "--base-case", CASE, "--runs-cache",
                                                 f"{d}/d.pkl", "--json", f"{d}/d.json"], env=env,
                                capture_output=True, text=True)
            self.assertEqual(dz.returncode, 0, dz.stdout[-2000:] + dz.stderr[-2000:])
            bj, dj = json.loads(Path(f"{d}/b.json").read_text()), json.loads(Path(f"{d}/d.json").read_text())
            self.assertEqual(bj["progs"], dj["progs"])
            # (the design's run calls simulated nothing: every run the base's)
            self.assertEqual(sum(c.get("runs", 0) for c in dj["phases"]["calls"]), 0, dz.stdout[-1500:])

    def test_32(self):
        self._null("32", "syn")

    def test_128_real(self):
        self._null("128", "real")


if __name__ == "__main__":
    unittest.main()
