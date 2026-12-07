"""orrery.fill.logits with a saved logits source (orrery_step.py --logits-from): the tile layout, the vocab's
split over the chips (and --logits-shift), the loaders; without a source the N(0, 1) fill as before."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from orrery import fill


def _untile(pages: bytes, rows: int, cols: int) -> np.ndarray:
    """The inverse of the TILE layout (faces (0, 0), (0, 1), (1, 0), (1, 1) of 16 x 16, row-major), written out
    element by element as tt-metal's tilize does."""
    a = np.frombuffer(pages, dtype=np.float32)
    out = np.zeros((rows * 32, cols * 32), dtype=np.float32)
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
    """Just what fill.logits reads: program(pid).kernel_names (and _seq_program's program, patched)."""

    def __init__(self, prog):
        self._p = prog
        self.seq = []

    def program(self, pid):
        return self._p


class FillLogits(unittest.TestCase):
    def test_tiles_of_face_order(self):
        rng = np.random.default_rng(1)
        block = rng.standard_normal((64, 96)).astype(np.float32)
        pages = fill.tiles_of(block)
        self.assertEqual(len(pages), 2 * 3 * fill.PAGE)
        self.assertTrue(np.array_equal(_untile(pages, 2, 3), block))

    def test_logits_from_source(self):
        # an argmax over 2 tile rows x 3 column tiles a chip, 4 chips, vocab 300 (per chip ceil(300 / 4) = 75 columns
        # of the 96: the rest 0); rows cycled from a 40-row source
        prog = _Prog({"kernels": [{"name": "argmax", "runtime_args": {"0,0": [0x1000, 0, 0, 0],
                                                                      "1,0": [0x1000, 0, 0, 1]},
                                   "compile_time_args": [0, 3]}]})
        patch = mock.patch.object(fill, "_seq_program", lambda cap, entry, rg: prog)
        patch.start()
        self.addCleanup(patch.stop)
        src = np.arange(40 * 300, dtype=np.float32).reshape(40, 300) + 0.5
        extra = fill.logits(_Cap(prog), source=src, chips=4)
        entry = {"n": 7, "ranges": [{"pid": 0, "devices": [0, 1, 2, 3]}]}
        for dev in range(4):
            recs = extra(entry, dev)
            self.assertEqual(len(recs), 6)
            self.assertTrue(all(r[0] == "D" for r in recs))
            self.assertEqual([r[1] for r in recs], [i % fill.BANKS for i in range(6)])
            self.assertEqual([r[3] for r in recs], [0x1000 + (i // fill.BANKS) * fill.PAGE for i in range(6)])
            got = _untile(b"".join(r[4] for r in recs), 2, 3)
            want = np.zeros((64, 96), dtype=np.float32)
            w = min(75, 300 - dev * 75)
            want[:, :w] = src[np.arange(64) % 40][:, dev * 75:dev * 75 + w]
            self.assertTrue(np.array_equal(got, want), dev)
        # shift: chip 0 gets chip 3's slice
        sh = fill.logits(_Cap(prog), source=src, chips=4, shift=3)(entry, 0)
        self.assertEqual([r[4] for r in sh], [r[4] for r in extra(entry, 3)])
        # no source: N(0, 1) as before (the same pages for the same enqueue and chip)
        a = fill.logits(_Cap(prog))(entry, 2)
        self.assertEqual(len(a), 6)
        rng = np.random.default_rng((7 << 8) | 2)
        self.assertEqual(b"".join(r[4] for r in a), rng.standard_normal(6 * 1024, dtype=np.float32).tobytes())

    def test_load_logits_npy(self):
        tmp = Path(tempfile.mkdtemp())
        x = np.linspace(-3, 3, 2 * 5 * 64, dtype=np.float32).reshape(2, 5, 64)
        np.save(tmp / "l.npy", x.astype(np.float16))
        a = fill.load_logits(tmp / "l.npy")
        self.assertEqual(a.shape, (10, 64))
        self.assertTrue(np.allclose(a, x.reshape(10, 64), atol=2e-3))
        bf = (x.view(np.uint32) >> 16).astype(np.uint16)
        np.save(tmp / "l.bf16.npy", bf)
        b = fill.load_logits(str(tmp / "l.bf16.npy"))
        self.assertEqual(b.dtype, np.float32)
        self.assertTrue(np.array_equal(b, (bf.astype(np.uint32) << 16).view(np.float32).reshape(10, 64)))


if __name__ == "__main__":
    unittest.main()
