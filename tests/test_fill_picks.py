"""orrery.fill.picks (orrery_step.py --fill-picks): a top-k's picks put in DRAM (or an L1-interleaved tensor's L1
banks) before the RISC loops that read them, as the listed kernels' tensors say: the pages (a query's k picks a page,
interleaved over the banks), distinct picks in range, the forms skipped (nargs), the seeds, the chained `inner`."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from orrery import fill


class _Prog:
    def __init__(self, d):
        self.d = d
        self.kernel_names = [k["name"] for k in d["kernels"]]


class _Cap:
    def __init__(self, prog):
        self._p = prog
        self.seq = []

    def program(self, pid):
        return self._p


def _patched(test, prog):
    p = mock.patch.object(fill, "_seq_program", lambda cap, entry, rg: prog)
    p.start()
    test.addCleanup(p.stop)
    return _Cap(prog)


def _picks(recs, k):
    """The records' picks a query (page q = the q-th record), checked against the page layout."""
    page = -(-k * 4 // fill.DRAM_ALIGN) * fill.DRAM_ALIGN
    out = []
    for q, r in enumerate(recs):
        assert r[0] == "D" and r[1] == q % fill.BANKS and r[2] == 0, r[:3]
        out.append((r[3], np.frombuffer(r[4], dtype=np.uint32)))
    return page, out


class FillPicks(unittest.TestCase):
    def test_shard_cand_pages_and_range(self):
        # 3 cores with queries 0-2, 3-5, 6-9 (RT 3 / 4 = q0 / q1): 10 queries, k 16 picks of width 40
        rt = {"0,0": [0x100, 0x8000, 0x200, 0, 3], "1,0": [0x100, 0x8000, 0x200, 3, 6], "2,0": [0x100, 0x8000, 0x200, 6, 10]}
        prog = _Prog({"kernels": [{"name": "shard_cand", "runtime_args": rt, "compile_time_args": [40, 16, 0]}]})
        extra = fill.picks(_patched(self, prog))
        entry = {"n": 5, "ranges": [{"pid": 0, "devices": [0, 1]}]}
        recs = extra(entry, 1)
        self.assertEqual(len(recs), 10)
        page, got = _picks(recs, 16)
        self.assertEqual(page, 64)
        for q, (addr, v) in enumerate(got):
            self.assertEqual(addr, 0x8000 + (q // fill.BANKS) * 64)
            self.assertEqual(len(v), 16)
            self.assertEqual(len(set(v.tolist())), 16)
            self.assertTrue((v < 40).all())
        # the same enqueue and chip: the same picks; another chip: others
        self.assertEqual([r[4] for r in extra(entry, 1)], [r[4] for r in recs])
        self.assertNotEqual([r[4] for r in extra(entry, 0)], [r[4] for r in recs])
        self.assertEqual(extra(entry, 2), [])  # (not in the range's devices)

    def test_select_tokens_mapped_only(self):
        # select_tokens' mapped form (8 runtime args) gets picks of the row's 4 k candidates; its plain form (6) none
        mapped = {"0,0": [0x4000, 0x10, 0x20, 0, 2, 0, 0x30, 0], "0,1": [0x4000, 0x10, 0x20, 2, 4, 0, 0x30, 0]}
        prog = _Prog({"kernels": [{"name": "select_tokens", "runtime_args": mapped, "compile_time_args": "[8, 64, 4, 0]"},
                                  {"name": "select_tokens", "runtime_args": mapped, "compile_time_args": "[8, 64, 4, 0]"}]})
        extra = fill.picks(_patched(self, prog))
        recs = extra({"n": 1, "ranges": [{"pid": 3, "devices": [0]}]}, 0)
        self.assertEqual(len(recs), 4)  # (the two RISCs' kernels read the same tensor: once)
        _, got = _picks(recs, 8)
        for _, v in got:
            self.assertTrue((v < 32).all() and len(set(v.tolist())) == 8)
        plain = {"0,0": [0x4000, 0x10, 0x20, 0, 2, 0]}
        prog2 = _Prog({"kernels": [{"name": "select_tokens", "runtime_args": plain, "compile_time_args": [8, 64, 4]}]})
        extra2 = fill.picks(_patched(self, prog2))
        self.assertEqual(extra2({"n": 1, "ranges": [{"pid": 3, "devices": [0]}]}, 0), [])

    def test_fewer_than_k_marked_and_inner(self):
        rt = {"0,0": [0, 0x8000, 0, 0, 1]}
        prog = _Prog({"kernels": [{"name": "shard_cand", "runtime_args": rt, "compile_time_args": [5, 8, 0]},
                                  {"name": "other", "runtime_args": rt, "compile_time_args": [1]}]})
        inner = lambda entry, dev: [("D", 0, 0, 0x99, b"x")]  # noqa: E731
        extra = fill.picks(_patched(self, prog), inner=inner, seed=3)
        recs = extra({"n": 2, "ranges": [{"pid": 0, "devices": [0]}]}, 0)
        self.assertEqual(recs[-1], ("D", 0, 0, 0x99, b"x"))
        v = np.frombuffer(recs[0][4], dtype=np.uint32)
        self.assertEqual(sorted(v[:5].tolist()), [0, 1, 2, 3, 4])
        self.assertTrue((v[5:] == 0xFFFFFFFF).all())
        other = fill.picks(_patched(self, prog), seed=4)({"n": 2, "ranges": [{"pid": 0, "devices": [0]}]}, 0)
        self.assertEqual(sorted(np.frombuffer(other[0][4], dtype=np.uint32)[:5].tolist()), [0, 1, 2, 3, 4])

    def test_no_reader_no_records(self):
        prog = _Prog({"kernels": [{"name": "argmax", "runtime_args": {"0,0": [1, 2, 3]}, "compile_time_args": [1]}]})
        extra = fill.picks(_patched(self, prog))
        self.assertEqual(extra({"n": 0, "ranges": [{"pid": 0, "devices": [0]}]}, 0), [])

    def test_l1_picks(self):
        # shard_cand's picks accessor config (its second TensorAccessorArgs, after the scores' rows' at ct[3];
        # tt-metal's ArgConfig: bit 0 Sharded, bit 1 IsDram): 2 = an interleaved DRAM tensor (filled in DRAM), 0 =
        # L1-interleaved (filled in L1, page q on L1 bank q % n's core at address + (q // n) x the page + the bank's
        # offset: 'A' records, any core at the go), 1 = L1-sharded (not filled, warned). The rows here L1-interleaved
        # (config 0 + its page size: the picks' config at ct[5])
        rt = {"0,0": [0x100, 0x16_0000, 0x200, 0, 7]}
        banks = [(3, 1, 0), (0, 0, 0x40), (5, 9, 0)]  # (logical x, y, offset) of 3 L1 banks
        sharded_picks = [1, 64, 1, 4, 4, 1, 0x0102, 0x0304]  # (config 1, page, rank 1, 4 banks, shape, shard, 2 coords)
        for word, want in ((2, "D"), (0, "A"), (1, None)):
            t_args = [word, 64] if word != 1 else sharded_picks
            prog = _Prog({"kernels": [{"name": "shard_cand", "runtime_args": rt,
                                       "compile_time_args": [40, 16, 0, 0, 4096, *t_args, 2, 4096]}]})
            cap = _patched(self, prog)
            with mock.patch.object(fill, "_l1_banks", lambda cap, prog: banks), mock.patch("sys.stderr"):
                recs = fill.picks(cap)({"n": 100 + word, "ranges": [{"pid": 0, "devices": [0]}]}, 0)
            if want is None:
                self.assertEqual(recs, [])
                continue
            self.assertEqual(len(recs), 7)
            self.assertEqual({r[0] for r in recs}, {want})
            if want == "A":
                page = 64  # (16 picks x 4 bytes, L1-aligned)
                for q, r in enumerate(recs):
                    x, y, off = banks[q % 3]
                    self.assertEqual(r[1:4], (x, y, 0x16_0000 + (q // 3) * page + off))
                    v = np.frombuffer(r[4], dtype=np.uint32)
                    self.assertTrue(len(set(v.tolist())) == 16 and (v < 40).all())
            # the same picks wherever they are put (seeded by the enqueue, the chip and the query only)
            if want == "D":
                dram = [r[4] for r in recs]
        prog = _Prog({"kernels": [{"name": "shard_cand", "runtime_args": rt,
                                   "compile_time_args": [40, 16, 0, 0, 4096, 0, 64, 2, 4096]}]})
        with mock.patch.object(fill, "_l1_banks", lambda cap, prog: banks):
            l1 = fill.picks(_patched(self, prog))({"n": 102, "ranges": [{"pid": 0, "devices": [0]}]}, 0)
        self.assertEqual([r[4] for r in l1], dram)

    def test_rows_sharded_picks_dram(self):
        # GLM-5.3-Flash's 1M-context form: shard_cand's scores' rows L1 height-sharded (config 1: page 131,072,
        # rank 1, 64 banks, shape 64, shard 1, 32 words of bank coordinates), then the picks DRAM-interleaved (config
        # 2, page 2,048), the output (2, 4,096): the picks filled in DRAM (reading the rows' config as the picks'
        # would leave them unfilled), as a real capture's CT list
        ct = [65536, 512, 0, 1, 131072, 1, 64, 64, 1, *range(32), 2, 2048, 2, 4096, 64, 64, 1, 0, 2, 4096]
        self.assertEqual(fill._accessor_len(ct, 3), 2 + 1 + 1 + 1 + 1 + 32)
        self.assertEqual(fill._accessor_at(ct, 3, 1), 41)
        self.assertEqual(ct[41], 2)
        self.assertEqual(fill._accessor_at(ct, 3, 2), 43)
        self.assertIsNone(fill._accessor_at([40, 16, 0], 3, 1))  # (too short: taken as DRAM, as before)
        self.assertEqual(fill._accessor_len([0x80], 0), 1)  # (interleaved with a runtime page size: the config alone)
        self.assertEqual(fill._accessor_len([1 | 0x7C, 0], 0), 2)  # (sharded, everything else runtime)
        rt = {"0,0": [0x100, 0x8000, 0x200, 0, 5]}
        prog = _Prog({"kernels": [{"name": "shard_cand", "runtime_args": rt, "compile_time_args": ct}]})
        recs = fill.picks(_patched(self, prog))({"n": 7, "ranges": [{"pid": 0, "devices": [0]}]}, 0)
        self.assertEqual(len(recs), 5)
        _, got = _picks(recs, 512)
        for _, v in got:
            self.assertTrue(len(set(v.tolist())) == 512 and (v < 65536).all())

    def test_l1_banks_table(self):
        # _l1_banks reads the boot image's bank table: the DRAM banks' NoC 0 / NoC 1 coordinates, the L1 banks' NoC 0 /
        # NoC 1 coordinates, the DRAM banks' offsets, the L1 banks' offsets; a core by its virtual coordinates
        import struct  # noqa: PLC0415
        nd, lo = 8, 0x40
        l1xy = [(3, 4), (1, 2), (6, 11), (10, 5)]  # (virtual x, y; the last a core the program does not list)
        nl = 4
        img = bytearray(0x200)
        enc = [x | (y << 6) for x, y in l1xy]
        struct.pack_into(f"<{nl}H", img, lo + 4 * nd, *enc)
        struct.pack_into(f"<{nl}i", img, lo + 4 * nd + 4 * nl + 4 * nd, 0, 16, 32, 48)

        class P:
            d = {"virtual_cores": {"2,2": [3, 4], "0,0": [1, 2], "5,9": [6, 11]}}

            def hal(self, name):
                assert name == "BANK_TO_NOC_SCRATCH"
                return (lo,)

        spec = {"dram_columns": [0, 9], "dram_channel_rows": [[0], [1], [2], [3]], "firmware_l1_banks": nl,
                "tensix_columns": [1, 2, 3, 4, 5, 6, 7, 10, 11], "tensix_rows": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]}
        with mock.patch("orrery.launch._chip_json", lambda: spec), \
                mock.patch("orrery.launch.boot_image", lambda bundle, prog: (bytes(img), (0, 0), "t")):
            got = fill._l1_banks(type("C", (), {"bundle": None})(), P())
        self.assertEqual(got, [(2, 2, 0), (0, 0, 16), (5, 9, 32), (7, 3, 48)])
        # a program core off the translated grid: refused
        P.d = {"virtual_cores": {"1,0": [1, 2]}}
        with mock.patch("orrery.launch._chip_json", lambda: spec), \
                mock.patch("orrery.launch.boot_image", lambda bundle, prog: (bytes(img), (0, 0), "t")), \
                self.assertRaises(ValueError):
            fill._l1_banks(type("C", (), {"bundle": None})(), P())

if __name__ == "__main__":
    unittest.main()
