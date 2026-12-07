"""orrery.fill.layout (orrery_step.py --layout-carry): a tilize's tiles made from the row-major data in its own
snapshot (pages interleaved over the banks) and written with the next enqueue's snapshots on each chip; a tilize whose
input the snapshot does not hold is left as before; the tile layout is tt-metal's (faces of 16 x 16, row-major)."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from orrery import fill


def _untile(pages: bytes, rows: int, cols: int, dt) -> np.ndarray:
    a = np.frombuffer(pages, dtype=dt)
    out = np.zeros((rows * 32, cols * 32), dtype=dt)
    k = 0
    for tr in range(rows):
        for tc in range(cols):
            for fr in range(2):
                for fc in range(2):
                    for i in range(16):
                        for j in range(16):
                            out[tr * 32 + fr * 16 + i, tc * 32 + fc * 16 + j] = a[k]
                            k += 1
    return out


class _Prog:
    def __init__(self, d):
        self.d = d
        self.kernel_names = [k["name"] for k in d["kernels"]]


class _Cap:
    def __init__(self, root, progs, seq):
        self.root = Path(root)
        self._p = progs
        self.seq = seq

    def program(self, pid):
        return self._p[pid]


def _snap(path: Path, recs):
    with open(path, "wb") as f:
        for kind, dev, x, y, addr, data in recs:
            f.write(struct.pack("<BBHHHQI", ord(kind), 0, dev, x, y, addr, len(data)) + data)


class FillLayout(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        (Path(self.tmp.name) / "dump").mkdir()

    def _case(self, esize, rows, cols, src=0x2000, dst=0x80000, banks=8):
        dt = np.uint32 if esize == 4 else np.uint16
        stick, tpage = cols * esize, 1024 * esize
        rng = np.random.default_rng(esize)
        data = {d: rng.integers(1, 1 << (8 * esize - 1), size=(rows, cols)).astype(dt) for d in (0, 1)}
        recs = []
        for d in (0, 1):
            for b in range(banks):
                mine = [data[d][r].tobytes() for r in range(rows) if r % banks == b]
                recs.append(("D", d, b, 0, src, b"".join(mine)))
                recs.append(("D", d, b, 0, dst, bytes(tpage * (rows * cols // 1024 // banks + 1))))
        _snap(Path(self.tmp.name) / "dump" / "snap_3.bin", recs)
        wt = cols // 32
        tilize = _Prog({"kernels": [
            {"name": "tilize_wh", "runtime_args": {}, "compile_time_args": [], "common_runtime_args": []},
            {"name": "writer_unary_interleaved_start_id_wh", "compile_time_args": [2, tpage], "common_runtime_args": [dst],
             "runtime_args": {"0,0": [0, wt, rows // 64], "1,0": [(rows // 64) * wt, wt, rows // 32 - rows // 64]}},
            {"name": "reader_unary_pad_multicore_both_dims", "compile_time_args": [2, stick],
             "common_runtime_args": [src, 0], "runtime_args": {"0,0": [0]}}]})
        scan = _Prog({"kernels": [{"name": "top16", "runtime_args": {}, "compile_time_args": []}]})
        seq = [{"n": 3, "ranges": [{"pid": 1, "devices": [0, 1]}]}, {"n": 4, "ranges": [{"pid": 2, "devices": [0, 1]}]},
               {"n": 5, "ranges": [{"pid": 2, "devices": [0, 1]}]}]
        cap = _Cap(self.tmp.name, {1: tilize, 2: scan}, seq)
        p = mock.patch.object(fill, "_seq_program", lambda cap, entry, rg: cap.program(rg["pid"]))
        p.start()
        self.addCleanup(p.stop)
        return cap, data, dt, tpage

    def check(self, esize, rows, cols):
        cap, data, dt, tpage = self._case(esize, rows, cols)
        extra = fill.layout(cap)
        self.assertEqual(extra(cap.seq[0], 0), [])  # (the tilize's own enqueue: nothing, its writer runs after)
        for d in (0, 1):
            recs = extra(cap.seq[1], d)  # (the next enqueue on the chip: the tiles)
            n = rows * cols // 1024
            self.assertEqual(len(recs), n)
            self.assertEqual([r[1] for r in recs], [i % 8 for i in range(n)])
            self.assertEqual([r[3] for r in recs], [0x80000 + (i // 8) * tpage for i in range(n)])
            got = _untile(b"".join(r[4] for r in recs), rows // 32, cols // 32, dt)
            self.assertTrue(np.array_equal(got, data[d]), d)
        self.assertEqual(extra(cap.seq[2], 0), [])  # (only right after the tilize)
        self.assertEqual(extra.stats["carried"], 2)

    def test_fp32(self):
        self.check(4, 64, 96)

    def test_bf16(self):
        self.check(2, 96, 64)

    def test_no_input_record(self):
        cap, data, dt, tpage = self._case(4, 64, 64, src=0x2000)
        cap._p[1].d["kernels"][2]["common_runtime_args"] = [0x9999, 0]  # (an input the snapshot does not hold)
        extra = fill.layout(cap)
        self.assertEqual(extra(cap.seq[1], 0), [])
        self.assertEqual(extra.stats["skipped"], 1)
        self.assertEqual(extra.stats["why"], {"no input record": 1})


if __name__ == "__main__":
    unittest.main()
