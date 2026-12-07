"""orrery_screen's ensemble size when --members is not given (default_members): no engine."""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _screen():
    spec = importlib.util.spec_from_file_location("orrery_screen", ROOT / "tools" / "orrery_screen.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class TestDefaultMembers(unittest.TestCase):
    def test_defaults(self):
        dm = _screen().default_members
        for kind in (None, "system", "collective", "local", "full", "local-set"):
            self.assertEqual(dm("32", "real", kind, False), 3)
        for users, routing in (("32", "syn"), ("8", "real"), ("128", "real"), ("any", "syn")):
            self.assertEqual(dm(users, routing, "system", False), 3)
        self.assertEqual(dm("prefill", "real", "system", False), 1)
        self.assertEqual(dm("any", "syn", "system", True), 1)


class TestDriscDiffers(unittest.TestCase):
    """A design whose W1 DRAM-core files differ from the base's runs on its own (taking the base's whole-system runs,
    approx_step's base mode would give +0.000 % on the same capture with another kernel image)."""

    def test_by_content(self):
        import tempfile  # noqa: PLC0415
        dd = _screen().drisc_differs
        with tempfile.TemporaryDirectory() as t:
            f = {n: Path(t) / n for n in ("w1.json", "a.bin", "a.json", "b.bin", "b2.bin")}
            for n, b in (("w1.json", b"{}"), ("a.bin", b"1"), ("a.json", b"[]"), ("b.bin", b"2"), ("b2.bin", b"1")):
                f[n].write_bytes(b)
            base = [f["w1.json"], f["a.bin"], f["a.json"]]
            self.assertFalse(dd(base, None))  # (the base's taken)
            self.assertFalse(dd(base, list(base)))
            self.assertFalse(dd(base, [f["w1.json"], f["b2.bin"], f["a.json"]]))  # (another path, the same bytes)
            self.assertTrue(dd(base, [f["w1.json"], f["b.bin"], f["a.json"]]))
            self.assertTrue(dd(base, None, True))  # (--design-no-drisc)



class TestDesignW1Only(unittest.TestCase):
    """A design with W1 on a base without it takes its own DRAM-core files (looked for only when the base has its own,
    the design's W1 landing would run unfilled)."""

    def test_cases(self):
        import contextlib  # noqa: PLC0415
        import io  # noqa: PLC0415
        import tempfile  # noqa: PLC0415
        w1o = _screen().design_w1_only
        with tempfile.TemporaryDirectory() as t:
            base, des, half = Path(t) / "base", Path(t) / "des", Path(t) / "half"
            for d in (base, des, half):
                d.mkdir()
            for n in ("w1.json", "drisc-l1-def.bin", "w1-def.json"):
                (des / n).write_bytes(b"x")
            (half / "w1.json").write_bytes(b"{}")
            three = [str(des / "w1.json"), str(des / "drisc-l1-def.bin"), str(des / "w1-def.json")]
            self.assertEqual(w1o(base, des, None), three)  # (the base none, the design its three)
            self.assertIsNone(w1o(base, des, ["b1", "b2", "b3"]))  # (the base's own: the old path)
            self.assertIsNone(w1o(base, None, None))  # (no design)
            self.assertIsNone(w1o(base, des, None, no_drisc=True))
            self.assertIsNone(w1o(base, des, None, design_no_drisc=True))
            self.assertEqual(w1o(base, des, None, ["g1", "g2", "g3"]), ["g1", "g2", "g3"])  # (--design-drisc)
            self.assertIsNone(w1o(base, base, None))  # (neither has W1)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertIsNone(w1o(base, half, None))  # (a record without an image: nothing to run)
            self.assertIn("WARNING", out.getvalue())

class TestSeedFromMember0(unittest.TestCase):
    """A later design member starts from member 0's local-system runs and the cache's stamps only (a design of
    collectives too; a --snap-changed form's seed carries "snapc", or run_approx refuses it)."""

    def test_keys(self):
        sm = _screen()
        self.assertEqual(sm.SEED_KINDS, ("local", "collective"))
        c0 = {"timing": "t", "snapc": ("changed", (1, 2)), "msgs": [1], "msgs_for": (), "skew_offsets": [],
              ("sys", 700, ((1, ()),)): {"a": 1}, ("sys", 700, ((2, ()),), ("context", 3)): {"b": 1},
              ("local", 700, ((3, ()),)): {"c": 1}, ("local", 700, ((4, ()),), ("windows", 8, 2)): {"d": 1},
              ("basewin", 700, ((5, ()),)): {"e": 1}}
        got = sm.seed_from_member0(c0)
        self.assertEqual(set(got), {"timing", "snapc", ("local", 700, ((3, ()),)),
                                    ("local", 700, ((4, ()),), ("windows", 8, 2)), ("basewin", 700, ((5, ()),))})
        from orrery import approx  # noqa: PLC0415
        snapc = approx.snapc_marker(True, (1, 2))
        self.assertEqual(got["snapc"], snapc)  # (run_approx's check: a seed of tuple keys keeps its snapshot mode)
        self.assertNotIn("snapc", sm.seed_from_member0({("local", 700, ()): {}}))
        self.assertNotIn("seed_sys", got)  # (whole=False: the local runs only)

    def test_whole(self):
        """whole=True (a design of collectives): member 0's own whole-system runs and its log too, only when it
        simulated none of its samples (approx's live_sys); the samples never."""
        sm = _screen()
        main, ctx, samp = ("sys", 700, ((1, ()),)), ("sys", 700, ((2, ()),), ("context", 3)), ("sys", 700, ((9, ()),))
        c0 = {"timing": "t", "msgs": [1], "msgs_for": (main,), main: {"a": 1}, ctx: {"b": 1}, samp: {"s": 1},
              ("local", 700, ((3, ()),)): {"c": 1}, "live_sys": ((main, ctx), False)}
        got = sm.seed_from_member0(c0, whole=True)
        self.assertEqual(got["seed_sys"], ((main, ctx), True))
        self.assertEqual({k for k in got if isinstance(k, tuple) and k[0] == "sys"}, {main, ctx})
        self.assertEqual(got["msgs"], [1])
        self.assertNotIn(samp, got)
        for live in (((main, samp), True), ((), False)):  # (a sample simulated live, or nothing live: local runs only)
            g2 = sm.seed_from_member0(dict(c0, live_sys=live), whole=True)
            self.assertNotIn("seed_sys", g2)
            self.assertNotIn(main, g2)
            self.assertNotIn("msgs", g2)
        self.assertNotIn("seed_sys", sm.seed_from_member0({k: v for k, v in c0.items() if k != "live_sys"}, whole=True))


class TestFullSeedArgs(unittest.TestCase):
    """A full design's later members take member 0's runs as a base's later members do."""

    def test_args(self):
        import tempfile  # noqa: PLC0415
        fs = _screen().full_seed_args
        with tempfile.TemporaryDirectory() as t:
            m0, d = Path(t) / "m0.pkl", Path(t) / "case"
            self.assertEqual(fs(1, m0, d, [], "", 0), [])  # (no member 0 cache yet)
            m0.write_bytes(b"x")
            self.assertEqual(fs(0, m0, d, [], "", 0), [])
            self.assertEqual(fs(1, m0, d, ["--rounds", "4"], "", 0), ["--base-runs", str(m0), "--base-case", str(d)])
            self.assertEqual(fs(2, m0, d, ["--skew-pass", "1"], "", 0),
                             ["--base-runs", str(m0), "--base-case", str(d), "--skew-offsets", "own"])
            self.assertEqual(fs(2, m0, d, ["--skew-pass", "1"], "--skew-offsets fixed", 0)[-1], str(d))
            self.assertEqual(fs(1, m0, d, [], "", 3), [])  # (a perturbed member: its own runs)


class TestAutoSnapChanged(unittest.TestCase):
    """orrery_screen gives every no-device (mock) base --snap-changed, a mock assembled on a device capture's snapshots
    (e.g. a W1 step's) too, unless the form says either way; a device base keeps every record."""

    def test_rule(self):
        a = _screen().auto_snap_changed
        self.assertTrue(a({"mock": True, "picks": False}, ["--rounds", "8"]))
        self.assertTrue(a({"mock": True, "picks": True}, []))
        self.assertFalse(a({"mock": False, "picks": False}, []))
        self.assertFalse(a({"mock": True, "picks": False}, ["--no-snap-changed"]))
        self.assertFalse(a({"mock": True, "picks": False}, ["--snap-changed"]))  # (already there)


class TestMembersNote(unittest.TestCase):
    """A note for --members 6 when the default members' base steps spread more than 0.5 % (e.g. a 32-user step with
    W1, 3 members 36.679 / 36.471 / 37.379 ms)."""

    def test_note(self):
        mn = _screen().members_note
        self.assertIn("--members 6", mn([36.679, 36.471, 37.379], False))
        self.assertEqual(mn([36.679, 36.471, 37.379], True), "")  # (the count given: no note)
        self.assertEqual(mn([40.313, 40.220, 40.140], False), "")  # (32 users with W1: 0.22 %)
        self.assertEqual(mn([34.394, 34.220, 34.503], False), "")  # (8 users W1: 0.42 %)
        self.assertEqual(mn([36.679], False), "")


if __name__ == "__main__":
    unittest.main()
