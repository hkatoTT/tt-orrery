"""The approximate mode's snapshot catch-up: a no-device capture records a buffer once, at its
first reader, so a run that starts after that reader (a round of samples, a local run) first writes, on each chip at its
first enqueue, the DRAM records of the earlier enqueues its system has not written (approx.snap_catchup), without the
places that enqueue records itself, and without the records of programs the capture cannot run (orrery_step leaves those
out); approx._seq passes them as the run's extra before its own extra records; the runs cache's mode marks it. No engine
run."""
import struct
import tempfile
import unittest
from pathlib import Path

from orrery import approx


def _rec(kind, dev, x, y, addr, data):
    return struct.pack("<BBHHHQI", ord(kind), 0, dev, x, y, addr, len(data)) + data


class _Chip:
    def __init__(self, i):
        self.id = i


class _Spec:
    def __init__(self, ids):
        self.chips = [_Chip(i) for i in ids]


class _Prog:
    def __init__(self, dfb=0):
        self.d = {"program_config": {"dfb_size": dfb}}


class _Cap:
    def __init__(self, root, seq, progs):
        self.root = root
        self.seq = seq
        self.spec = _Spec([0, 1])
        self._progs = progs

    def program(self, pid):
        return self._progs[pid]


class Catchup(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        root = Path(self.td.name)
        (root / "dump").mkdir()
        seq = [{"n": n, "ranges": [{"pid": pid, "devices": [0, 1]}]} for n, pid in
               ((10, 1), (11, 2), (12, 3), (13, 1), (14, 1))]
        snaps = {
            10: [_rec("D", 0, 0, 0, 0x1000, b"\x02" * 16), _rec("D", 1, 0, 0, 0x1000, b"\x03" * 16),
                 _rec("L", 0, 1, 1, 0x200, b"\x01" * 16)],
            11: [_rec("D", 0, 2, 0, 0x2000, b"\x05" * 8)],  # (program 2 cannot run: left out)
            12: [_rec("D", 0, 1, 0, 0x3000, bytes(32))],
            13: [_rec("D", 0, 0, 0, 0x1000, b"\x07" * 16), _rec("D", 0, 3, 0, 0x4000, b"\x09" * 4)],
        }
        for n, recs in snaps.items():
            (root / "dump" / f"snap_{n}.bin").write_bytes(b"".join(recs))
        self.cap = _Cap(root, seq, {1: _Prog(), 2: _Prog(dfb=64), 3: _Prog()})

    def tearDown(self):
        self.td.cleanup()

    def test_index(self):
        idx = approx.snap_catchup_index(self.cap)
        self.assertEqual(idx["pos"], {10: 0, 11: 1, 12: 2, 13: 3, 14: 4})
        d0 = idx["dev"][0]
        self.assertEqual(d0[("D", 0, 0, 0x1000)], ([0, 3], [b"\x02" * 16, b"\x07" * 16]))
        self.assertNotIn(("D", 2, 0, 0x2000), d0)  # (an unsupported program's record)
        self.assertNotIn(("L", 1, 1, 0x200), d0)  # (DRAM records only)
        self.assertIs(approx.snap_catchup_index(self.cap), idx)

    def test_catchup(self):
        state = {}
        es = [e for e in self.cap.seq if e["n"] in (13, 14)]
        cu = approx.snap_catchup(self.cap, es, state)
        # chip 0 at enqueue 13 (position 3): 0x1000 is its own record there, so only 0x3000 (enqueue 12); chip 1: 0x1000
        self.assertEqual(cu[(13, 0)], [("D", 1, 0, 0x3000, bytes(32))])
        self.assertEqual(cu[(13, 1)], [("D", 0, 0, 0x1000, b"\x03" * 16)])
        self.assertEqual(state[(1, "D", 0, 0, 0x1000)], b"\x03" * 16)
        self.assertEqual(approx.snap_catchup(self.cap, es, state), {})  # (written once)
        es14 = [e for e in self.cap.seq if e["n"] == 14]
        cu14 = approx.snap_catchup(self.cap, es14, {})
        self.assertIn(("D", 0, 0, 0x1000, b"\x07" * 16), cu14[(14, 0)])  # (the latest record before it)
        self.assertIn(("D", 3, 0, 0x4000, b"\x09" * 4), cu14[(14, 0)])

    def test_extra_for_one_run(self):
        """orrery_step --first's form (snap_catchup_extra): the same records as snap_catchup, each taken when the chip
        reaches its first enqueue of the range (after a prelude's records on that chip), then inner's records; an
        enqueue that is not a chip's first of the range gets inner's only."""
        es = [e for e in self.cap.seq if e["n"] in (13, 14)]
        state = {(0, "D", 1, 0, 0x3000): bytes(32)}  # (a prelude on chip 0 recorded enqueue 12's buffer already)
        ex = approx.snap_catchup_extra(self.cap, es, state, inner=lambda e, d: [("D", 9, 9, 9, b"f")])
        self.assertEqual(ex(self.cap.seq[2], 0), [("D", 9, 9, 9, b"f")])  # (a prelude enqueue: no catch-up)
        self.assertEqual(ex(es[0], 0), [("D", 9, 9, 9, b"f")])  # (chip 0: 0x1000 is its own, 0x3000 written)
        self.assertEqual(ex(es[0], 1), [("D", 0, 0, 0x1000, b"\x03" * 16), ("D", 9, 9, 9, b"f")])
        self.assertEqual(ex(es[0], 1), [("D", 9, 9, 9, b"f")])  # (once a chip)
        self.assertEqual(ex(es[1], 0), [("D", 9, 9, 9, b"f")])
        self.assertEqual(ex.records, 1)
        self.assertEqual(state[(1, "D", 0, 0, 0x1000)], b"\x03" * 16)
        es14 = [e for e in self.cap.seq if e["n"] == 14]
        ex14 = approx.snap_catchup_extra(self.cap, es14, {})
        self.assertEqual(sorted(ex14(es14[0], 0)), sorted(approx.snap_catchup(self.cap, es14, {})[(14, 0)]))

    def test_seq_extra_and_marker(self):
        calls = []

        def fake(m, es, snap_changed=False, snap_state=None, extra=None, **kw):
            calls.append({e["n"]: extra(e, 1) if extra else None for e in es})
            return {1: [(es[-1]["n"], 1, 2)], "_wall": {"engine_s": 0.0}}
        orig = approx._run_sequence
        approx._run_sequence = fake
        try:
            class _Sys:
                pass
            m = _Sys()
            m.cap = self.cap
            approx.snapc_setup(m, (), "", catchup=True)
            approx._seq(m, [e for e in self.cap.seq if e["n"] == 13], extra=lambda e, d: [("D", 9, 9, 9, b"f")])
            self.assertEqual(calls[-1][13], [("D", 0, 0, 0x1000, b"\x03" * 16), ("D", 9, 9, 9, b"f")])
            self.assertEqual(m.__dict__["_snapc"]["catchup_records"], 2)
        finally:
            approx._run_sequence = orig
        self.assertEqual(approx.snapc_marker("all", (10,), True), ("changed", (10,), "catchup"))
        self.assertEqual(approx.snapc_marker("all", (10,)), ("changed", (10,)))


if __name__ == "__main__":
    unittest.main()
