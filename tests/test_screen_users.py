"""orrery_screen's form from the captures' experts op (--users auto or a seat count outside the fitted forms:
resolve_users): no engine, small fake captures."""

import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _screen():
    spec = importlib.util.spec_from_file_location("orrery_screen", ROOT / "tools" / "orrery_screen.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _case(root: Path, tile_rows, rows: int = 8, cols: int = 4) -> Path:
    """A capture of rows x cols chips whose second enqueue runs route_build with `tile_rows` (None: no such op)."""
    d = root / "dump"
    d.mkdir(parents=True)
    devs = [{"id": r * cols + c, "coord": [r, c], "harvesting_mask": 0, "eth": []} for r in range(rows) for c in range(cols)]
    (d / "system.json").write_text(json.dumps({"devices": devs, "mesh_shape": [rows, cols]}))
    ids = [v["id"] for v in devs]
    (d / "program_1.json").write_text(json.dumps({"kernels": [{"name": "mm_compute", "compile_time_args": [1, 2]}]}))
    k = [{"name": "dn_compute", "compile_time_args": [64]}]
    if tile_rows is not None:
        k.append({"name": "route_build", "compile_time_args": [73, tile_rows, 3]})
    (d / "program_2.json").write_text(json.dumps({"kernels": k}))
    seq = [{"n": n, "ranges": [{"pid": pid, "devices": [i]} for i in ids]} for n, pid in ((0, 1), (1, 2), (2, 1))]
    (d / "seq.jsonl").write_text("".join(json.dumps(e) + "\n" for e in seq))
    return root


class TestUsers(unittest.TestCase):
    def test_arg(self):
        m = _screen()
        for v in ("8", "32", "64", "128", "any", "prefill", "auto", "16", "48", "72"):
            self.assertEqual(m.users_arg(v), v)
        for v in ("0", "-4", "x", ""):
            with self.assertRaises(argparse.ArgumentTypeError):
                m.users_arg(v)

    def test_forms(self):
        f = _screen().form_for_tokens
        self.assertEqual([f(t) for t in (1, 4, 8, 12, 16, 24, 32, 36, 48, 64, 72)],
                         ["8", "8", "8", "32", "32", "32", "32", "128", "128", "128", "128"])

    def test_resolve(self):
        m = _screen()
        notes = []
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            c16, c32, c64, c8 = (_case(t / n, r) for n, r in (("a", 4), ("b", 8), ("c", 16), ("d", 2)))
            none = _case(t / "e", None)
            self.assertEqual([m.experts_tokens(c) for c in (c16, c32, c64, c8, none)], [16, 32, 64, 8, None])
            self.assertEqual(m.experts_tokens(_case(t / "f", 8, rows=4, cols=8)), 64)  # (4 chips a column)
            self.assertEqual(m.resolve_users("16", c16, c32, out=notes.append), "32")  # (the design's H1 padding)
            self.assertEqual(m.resolve_users("auto", c64, None, out=notes.append), "128")
            self.assertEqual(m.resolve_users("48", c8, None, out=notes.append), "8")
            self.assertEqual(m.resolve_users("auto", none, none, out=notes.append), "any")
            n0 = len(notes)
            self.assertEqual(m.resolve_users("32", c16, c32, out=notes.append), "32")  # (given and agreeing: no note)
            self.assertEqual(len(notes), n0)
            self.assertEqual(m.resolve_users("8", c64, None, out=notes.append), "8")  # (given: kept, with a note)
            self.assertEqual(len(notes), n0 + 1)
            self.assertIn("128-user form", notes[-1])
            self.assertEqual(m.resolve_users("64", c64, None, out=notes.append), "64")  # (64 = the 128 form's shape)
            self.assertEqual(len(notes), n0 + 1)
            self.assertEqual(m.resolve_users("prefill", c32, None, out=notes.append), "prefill")


if __name__ == "__main__":
    unittest.main()
