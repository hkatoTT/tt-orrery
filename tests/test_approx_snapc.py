"""The approximate mode's snapshot mode for no-device captures: snap_changed's record kept per
system across its runs (approx.snapc_setup / _seq with capture.run_sequence snap_state), the prelude run once per
system before its first live run, the runs cache's mode ("snapc"); orrery_screen's capture_traits (a mock base, a
sparse attention's picks readers) and the 64-user form; orrery_pair's exact runs per arm. No engine run."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from orrery import approx

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Chip:
    def __init__(self, i):
        self.id = i


class _Spec:
    def __init__(self, ids):
        self.chips = [_Chip(i) for i in ids]


class _Cap:
    def __init__(self, ids, seq):
        self.spec = _Spec(ids)
        self.seq = seq


class _Sys:
    def __init__(self, cap):
        self.cap = cap


class SnapC(unittest.TestCase):
    def setUp(self):
        self.seq = [{"n": 10, "ranges": [{"pid": 1, "devices": [0, 1, 2, 3]}]},
                    {"n": 11, "ranges": [{"pid": 2, "devices": [0, 1, 2, 3]}]},
                    {"n": 12, "ranges": [{"pid": 3, "devices": [2, 3]}]}]
        self.calls = []

        def fake(m, es, snap_changed=False, snap_state=None, **kw):
            self.calls.append(([e["n"] for e in es], [rg["devices"] for e in es for rg in e["ranges"]], snap_changed,
                               id(snap_state) if snap_state is not None else None))
            return {0: [(es[-1]["n"], 100, 200)], "_wall": {"engine_s": 0.0}}
        self._orig = approx._run_sequence
        approx._run_sequence = fake

    def tearDown(self):
        approx._run_sequence = self._orig

    def test_off_unchanged(self):
        m = _Sys(_Cap([0, 1], self.seq))
        approx._seq(m, self.seq[:1], gap=None)
        self.assertEqual(self.calls, [([10], [[0, 1, 2, 3]], False, None)])  # (no record, no prelude: as before)

    def test_prelude_once_state_kept(self):
        m = _Sys(_Cap([0, 1], self.seq))
        approx.snapc_setup(m, (10, 12))  # (12 has none of m's chips: left out)
        approx.snapc_setup(m, (11,))  # (once per system)
        approx._seq(m, self.seq[1:2], gap=None)
        approx._seq(m, self.seq[1:2], gap=None)
        self.assertEqual([c[0] for c in self.calls], [[10], [11], [11]])
        self.assertEqual(self.calls[0][1], [[0, 1]])  # (the prelude's ranges cut to the system's chips)
        self.assertTrue(all(c[2] for c in self.calls))
        self.assertEqual(len({c[3] for c in self.calls}), 1)  # (one record across the runs)
        self.assertEqual(m.__dict__["_approx_live_end"], {0: 200})

    def test_marker(self):
        self.assertIsNone(approx.snapc_marker(False, (1, 2)))
        self.assertEqual(approx.snapc_marker(True, [3, 4]), ("changed", (3, 4)))


class LocalWaitsLearned(unittest.TestCase):
    """A stalled run raises LocalWaits with its stuck programs' kinds (depth 1, one deeper for a kind already waiting);
    the learned kinds are kept in ORRERY_CACHE_DIR's local_waits.json (the deeper depth kept)."""

    def test_stall_raises_and_learns(self):
        class P:
            def __init__(self, names):
                self.kernel_names = names

        class Cap(_Cap):
            def program(self, pid):
                return P({1: ["split_reader", "split_compute"], 2: ["scores_reader"]}[pid])
        seq = [{"n": 5, "ranges": [{"pid": 2, "devices": [0]}]}, {"n": 6, "ranges": [{"pid": 1, "devices": [0]}]}]
        m = _Sys(Cap([0], seq))
        orig = approx.prog_facts
        approx.prog_facts = lambda c, p: {"dfab": False, "sig_noargs": "S" + "".join(p.kernel_names)}
        keep = dict(approx.WAIT_KINDS)
        try:
            with self.assertRaises(approx.LocalWaits) as cm:
                approx._stall_check(m, {"_stalled": True, "_stuck": {0: {"n": 6}}})
            key = approx.kind_key(m.cap, seq[1])
            self.assertEqual(cm.exception.kinds, {key: 1})
            self.assertEqual(cm.exception.names, ["split_compute+split_reader"])
            approx.WAIT_KINDS[key] = 1  # (its context run stalled: one deeper)
            with self.assertRaises(approx.LocalWaits) as cm:
                approx._stall_check(m, {"_stalled": True, "_stuck": {0: {"n": 6}}})
            self.assertEqual(cm.exception.kinds, {key: 2})
            self.assertEqual(approx._stall_check(m, {"_stalled": False, 0: []}), {"_stalled": False, 0: []})
            import os  # noqa: PLC0415
            d = tempfile.mkdtemp()
            old = os.environ.get("ORRERY_CACHE_DIR")
            os.environ["ORRERY_CACHE_DIR"] = d
            try:
                approx.save_local_waits({key: 1}, ["split"])
                approx.save_local_waits({key: 2})
                approx.save_local_waits({key: 1})
                approx.WAIT_KINDS.clear()
                self.assertEqual(approx.load_local_waits(), {key: 2})
                self.assertEqual(approx.WAIT_KINDS, {key: 2})
            finally:
                if old is None:
                    os.environ.pop("ORRERY_CACHE_DIR", None)
                else:
                    os.environ["ORRERY_CACHE_DIR"] = old
        finally:
            approx.prog_facts = orig
            approx.WAIT_KINDS.clear()
            approx.WAIT_KINDS.update(keep)


class Traits(unittest.TestCase):
    def mk(self, targets, kernels):
        d = Path(tempfile.mkdtemp())
        (d / "dump").mkdir()
        (d / "dump" / "seq.jsonl").write_text("".join(json.dumps({"n": i, "ranges": [{"pid": p, "devices": [0]}]}) + "\n"
                                                      for i, p in enumerate(targets)))
        for p, t in targets.items():
            (d / "dump" / f"program_{p}.json").write_text(json.dumps({"target": t, "kernels": [{"name": k} for k in
                                                                                                 kernels.get(p, [])]}))
        return d

    def test_traits(self):
        sm = _load("orrery_screen")
        self.assertEqual(sm.capture_traits(self.mk({1: "mock", 2: "mock"}, {2: ["shard_cand"]})),
                         {"mock": True, "picks": True})
        self.assertEqual(sm.capture_traits(self.mk({1: "mock", 2: "silicon"}, {1: ["scores_reader"]})),
                         {"mock": False, "picks": False})
        self.assertEqual(sm.capture_traits(Path(tempfile.mkdtemp())), {"mock": False, "picks": False})


class PairExacts(unittest.TestCase):
    def test_exact_lists(self):
        pm = _load("orrery_pair")
        d = Path(tempfile.mkdtemp())
        for nm, v in (("a1", 47.5), ("a2", 47.6), ("b1", 45.7), ("b2", 45.9)):
            (d / f"{nm}.json").write_text(json.dumps({"steps_us": {"0": v * 1e3}}))
        self.assertAlmostEqual(pm._exact_step(str(d / "a2.json")), 47.6)


if __name__ == "__main__":
    unittest.main()
