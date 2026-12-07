"""orrery.moe_routing.prog_f_source: the progressive form's F from the run log, else the capture's recorded environment
(dump/env.json, its own or its programs' capture by assembled.json's programs_from), else none (a mock step capture
keeps no run log; without the recorded environment its F would read as the plain form's)."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _routing():
    spec = importlib.util.spec_from_file_location("routing_s100", ROOT / "orrery" / "moe_routing.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Cap:
    def __init__(self, root):
        self.root = Path(root)


class TestProgFSource(unittest.TestCase):
    def test_sources(self):
        r = _routing()
        with tempfile.TemporaryDirectory() as t, mock.patch.object(r, "prog_f", lambda cap: None):
            t = Path(t)
            cap_dir, c_dir = t / "cap" / "d_x", t / "cap" / "c_x"
            (cap_dir / "dump").mkdir(parents=True)
            (c_dir / "dump").mkdir(parents=True)
            self.assertEqual(r.prog_f_source(_Cap(cap_dir)), (None, ""))  # (no record: the plain form, unsaid)
            (cap_dir / "assembled.json").write_text(json.dumps({"programs_from": "cap/c_x"}))
            env = {"TT_METAL_PROGRAM_DUMP": "x", "TT_METAL_PROGRAM_DUMP_ENV": "GLM53_", "GLM53_MOE_PROG_F": "0.5"}
            (c_dir / "dump" / "env.json").write_text(json.dumps(env))
            f, src = r.prog_f_source(_Cap(cap_dir))  # (the programs' capture: a bench root's layout, R/cap/d_x -> cap/c_x)
            self.assertEqual(f, 0.5)
            self.assertIn("c_x", src)
            del env["GLM53_MOE_PROG_F"]
            (cap_dir / "dump" / "env.json").write_text(json.dumps(env))  # (its own record first: no F, the plain form)
            f, src = r.prog_f_source(_Cap(cap_dir))
            self.assertIsNone(f)
            self.assertIn("plain form", src)
            (cap_dir / "dump" / "env.json").write_text(json.dumps({"TT_METAL_PROGRAM_DUMP": "x"}))  # (no GLM53_ kept)
            self.assertEqual(r.prog_f_source(_Cap(cap_dir)), (None, ""))
        with tempfile.TemporaryDirectory() as t, mock.patch.object(r, "prog_f", lambda cap: 10.5):
            self.assertEqual(r.prog_f_source(_Cap(t)), (10.5, "the run log"))  # (the run log wins)


if __name__ == "__main__":
    unittest.main()
