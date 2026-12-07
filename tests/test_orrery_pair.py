"""orrery_pair.py and orrery_screen's own-snapshot rule without an engine run:
own_snapshots (an assembled capture that kept its mock's snapshots), device_parts keeping them for a mock design,
orrery_pair's reading of orrery_screen's plan, and its exact-record reader."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class OwnSnapshots(unittest.TestCase):
    def setUp(self):
        self.sm = _load("orrery_screen")
        self.d = Path(tempfile.mkdtemp())

    def case(self, rec):
        c = self.d / f"c{len(list(self.d.iterdir()))}"
        c.mkdir()
        if rec is not None:
            (c / "assembled.json").write_text(json.dumps(rec))
        return c

    def test_own(self):
        self.assertTrue(self.sm.own_snapshots(self.case({"programs_from": "c_x", "system_from": "synthetic/step",
                                                         "snaps_from": None})))
        self.assertFalse(self.sm.own_snapshots(self.case({"programs_from": "c_x", "system_from": "real/step",
                                                          "snaps_from": "real/step"})))
        self.assertFalse(self.sm.own_snapshots(self.case(None)))  # (a device capture)

    def test_device_parts_keeps_own(self):
        sysd = self.d / "sys" / "step"
        sysd.mkdir(parents=True)
        base = self.case({"programs_from": "c_x", "system_from": str(sysd), "snaps_from": None})
        gaps = self.sm.bundle_gaps
        self.sm.bundle_gaps = lambda p: []  # (the system part's files are not here)
        try:
            self.assertEqual(self.sm.device_parts(base), (sysd.resolve(), None))
            base2 = self.case({"programs_from": "c_x", "system_from": str(sysd), "snaps_from": str(sysd)})
            self.assertEqual(self.sm.device_parts(base2), (sysd.resolve(), sysd.resolve()))
        finally:
            self.sm.bundle_gaps = gaps


class PairPlan(unittest.TestCase):
    def setUp(self):
        self.pm = _load("orrery_pair")

    def test_kind(self):
        k = self.pm._kind
        self.assertEqual(k("plan: local kinds only: windows ..\nplan: the base's runs missing for members [0]: .."),
                         ("local", False))
        self.assertEqual(k("plan: collectives (fabric kinds) changed, not the experts op: .."), ("collective", True))
        self.assertEqual(k("plan: the experts op changed: the whole system's runs again (about 3 min)"), ("system", True))
        self.assertEqual(k("plan: the design's W1 DRAM-core files differ from the base's: ..\nplan: --full: the "
                           "design's whole approximate run a member\nplan: the experts op changed: the whole system's "
                           "runs again"), ("full", True))

    def test_exact_step(self):
        f = Path(tempfile.mkdtemp()) / "s.json"
        f.write_text(json.dumps({"steps_us": {"0": 30867.7, "1": 30868.9, "2": 30868.1}}))
        self.assertAlmostEqual(self.pm._exact_step(str(f)), 30.8681)
        self.assertIsNone(self.pm._exact_step(None))

    def test_routing_of(self):
        d = Path(tempfile.mkdtemp())
        (d / "assembled.json").write_text(json.dumps({"system_from": "synthetic/step", "snaps_from": None}))
        self.assertEqual(self.pm._routing_of(d), "syn")
        (d / "assembled.json").write_text(json.dumps({"system_from": "real/step", "snaps_from": "real/step"}))
        self.assertIsNone(self.pm._routing_of(d))

    def test_snapc_note(self):
        """The exact records' snapshot mode against the approximate form's."""
        d = Path(tempfile.mkdtemp())
        old, sc, every = d / "old.json", d / "sc.json", d / "every.json"
        old.write_text(json.dumps({"steps_us": {"0": 1.0}}))
        sc.write_text(json.dumps({"steps_us": {"0": 1.0}, "snap_changed": True}))
        every.write_text(json.dumps({"steps_us": {"0": 1.0}, "snap_changed": False}))
        n = self.pm.snapc_note
        self.assertEqual(n(["--snap-changed"], [str(sc), str(sc)]), "")
        self.assertEqual(n([], [str(every)]), "")
        self.assertEqual(n([], [str(old)]), "")  # (a device base: every record either way)
        self.assertIn("do not say", n(["--snap-changed"], [str(old)]))
        self.assertIn("--extra=--no-snap-changed", n(["--snap-changed"], [str(every)]))
        self.assertIn("--extra=--snap-changed", n([], [str(sc)]))
        self.assertEqual(n(["--snap-changed"], []), "")


if __name__ == "__main__":
    unittest.main()


class OpDiffSpread(unittest.TestCase):
    """orrery_screen.op_diffs' members' standard deviation per op kind and orrery_pair's reading of it: which kinds
    carry the members' spread."""

    def test_sd(self):
        sm, pm = _load("orrery_screen"), _load("orrery_pair")
        d = Path(tempfile.mkdtemp())
        pairs = []
        for k, (xb, xd, yb, yd) in enumerate(((10.0, 9.0, 4.0, 4.5), (10.0, 9.2, 4.0, 3.5), (10.0, 9.1, 4.0, 4.0))):
            for side, (x, y) in (("b", (xb, yb)), ("d", (xd, yd))):
                rows = [{"op": "local", "n": 64, "sum_approx_ms": x * 2}, {"op": "chain", "n": 32, "sum_approx_ms": y * 2}]
                (d / f"{side}{k}.json").write_text(json.dumps({"progs": {"0": [], "1": []}, "ops": rows}))
            pairs.append((d / f"b{k}.json", d / f"d{k}.json"))
        od = {r[0]: r for r in sm.op_diffs(pairs)}
        self.assertAlmostEqual(od["local"][5], -0.9)
        self.assertAlmostEqual(od["local"][6], 0.1)
        self.assertAlmostEqual(od["chain"][5], 0.0)
        self.assertAlmostEqual(od["chain"][6], 0.5)
        self.assertIsNone(sm.op_diffs(pairs[:1])[0][6])
        res = {"op_diffs": [{"op": "chain", "diff_ms": 0.0, "sd_ms": 0.5}, {"op": "old", "diff_ms": 0.1}]}
        self.assertEqual(pm._op_sds(res), {"chain": 0.5})
