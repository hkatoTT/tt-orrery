"""Many readers on few DRAM banks (orrery's DRAM model):
the DSA indexer's pool scores read a K block as 4 tile pages to 4 banks then a barrier, on 112 cores at once; on
the device the op takes the same time with its compute between the blocks or without it (relu on / off), in
orrery the reads landing together stretch a read 2.7 times. Here the reads alone, by readers, page size, banks, the gap
between a core's blocks, the address pattern and the NoC.

The kernel (kernels/dram_many_bench.cpp): core k reads `count` blocks, block j = `nb` reads of pages first + j jstep +
c cstep (c < nb) back to back, one read barrier, then `gap` cycles of spin. Records (t0, t1, the blocks' barrier waits)
in an L1 tensor's shard of each core, slot = the arm's index.

Write arms (the scores_writer's side): after each block the core writes 64 B to each of 4 pages of a DRAM row-major
tensor (2 KB pages: its user's 4 query rows, k // 7 + 16 q, at the block's 64-byte slot), each write followed by
noc_async_writes_flushed (wmode 1, as scores_writer.cpp) or the 4 back to back and one flush (wmode 2, batched);
nb 0: the writes alone.

Size and bank arms: the writes' sent time (each
write's issue to its flush) by the write's size (64 B to 2 KB) and the writers' number (1, 12, 108), alone and beside
the reads; the writes beside the reads to the read banks (0-3) or the others (4-7); 1,088 B pages by readers.

Read size arms: row-major uint32 tensors whose
page is the read ("r576" .. "r4096": 576, 1,088, 2,048, 2,176 and 4,096 B), by the endpoint's load: "p*" 120 cores reading
bank 0 only (one DRAM endpoint: its read time per size), "a*" 120 cores over all 8 banks (8 pages a block, as mHC's
2 KB bursts), "e*" one read at a time over the banks (mHC's later reads), "m*" the decode matmuls' DRAM-sharded shape
(64 cores, 8 a bank, each reading its own bank: first "bank"); a suffix n1: NoC 1; d ("dual"): a second kernel on the
same cores (RISCV_0 on NoC 1, its own CB, its records at slot + the number of arms) reading the same bank's next pages
beside the first (RISCV_1 on NoC 0), as the decode matmuls' two readers.

DRAM address and depth arms: one bank (bank 0, NoC 0,
120 cores) read with every core's pages s bank pages apart ("q<s>": s 1 .. 32, a 2 GiB row-major tensor "rb2048" so
that the strides fit), the cores interleaved over a contiguous or a 2-apart sweep ("i1" / "i2": core k first bank page
k or 2 k, its next reads 120 / 240 pages on), every core the same pages ("hot2048"), and one endpoint's reads 1, 4 or 8 at
a time by 120 cores ("p2048x1" / p2048 / "p2048x8") or by g4w's 30 bank-0 cores alone ("g4w1_b0" / g4w_b0 / "g4w8_b0").
Bank position arms: two banks at a time ("g2_<b><b>": 2 + 3, 4 + 5, 6 + 7, 2 + 6, 3 + 7, 0 + 5, 1 + 4) and each
bank by its own 30 cores alone ("g4w_b1" .. "g4w_b3", "g4e_b4" .. "g4e_b7").
Few readers of one bank: bank 0 read by the
first n cores of grid column 0 (the decode matmuls' bank-0 readers' place), each 256 reads of 2 KB, k at a time
("u<n>x<k>": n 1, 2, 4, 8, k 1, 2, 4, 8; first "own@<k list>": only the listed cores read, each its own run): how many
readers and reads in flight fill a bank's endpoint.
Readers' spacing: u8x1's 8 readers (and u8x2's) with their runs D bank pages apart
("v<D>x<k>", first "sp<D>@<k list>"; D 256 is u8x1): where the readers' interleaving in the bank costs.
Readers sharing a bank: n readers k at a time D bank pages apart ("c<n>d<D>x<k>"): two readers' blocks costing each
other with or without sharing a bank.

An arm: (dtype, rectangle of logical cores (x0, y0, x1, y1), nb, cstep, jstep, count, gap, first, noc[, nw, wmode[,
wbytes, wbank]]); wbytes 64 by default; wbank "all" (core k's writes to page k // 7 + 16 q: bank (k // 7) mod 8), "lo"
(page k mod 4 + 32 (k // 4) + 8 q: banks 0-3, the reads'), "hi" (the same + 4: banks 4-7);
first: "own"
(core k at k count jstep: its own pages in order; a dual arm's partner at ncores count jstep further), "bank" (core k
reads bank k mod 8 only: pages k mod 8 + count jstep 2 (k // 8), the partner the next count jstep), "hot" (every core page 0: the same pages), "user" (the scores op's:
a user's 7 cores share its blocks, core k = user k // 7's part k % 7 of 256 blocks: first (k // 7) 4096 + (k % 7) 37
jstep).

    DRAM_MANY_JSON   every chip's records (gzip JSON: orrery's tools/orrery_dramread.py --device)
    DRAM_MANY_ARMS   the arms (default all)

Run (a device test): ORRERY_DEVICE_TEST=1 pytest test_dram_many_bench.py -s
"""

from __future__ import annotations

import gzip
import json
import os
import statistics
import traceback

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib.calib_common import DEVICE_PARAMS_TRACE, MESH_SHAPE  # noqa: E402

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "dram_many_bench.cpp")
ROWS, DIM = 16384, 8192  # (131,072 tile pages)
RROWS = 65536  # (the row-major tensors' pages: one row a page)
RBROWS = 1048576  # (the "rb" tensors: 1,048,576 pages, 2 GiB of 2 KB pages, 131,072 a bank)
WROWS, WCOLS = 2048, 512  # (the writes' tensor: uint32 row-major, 2 KB pages)
CB = 0
NBMAX = 8
M32 = 0xFFFFFFFF
MAGIC = 0xD5A0
CLK_MHZ = 1350.0
DT = {"bfp4": ttnn.bfloat4_b, "bfp8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}
PAGE = {"bfp4": 576, "bfp8": 1088, "bf16": 2048}
for _b in (576, 1088, 2048, 2176, 4096):  # (the read size arms: row-major uint32, one row of _b bytes a page)
    DT[f"r{_b}"] = ttnn.uint32
    PAGE[f"r{_b}"] = _b
DT["rb2048"], PAGE["rb2048"] = ttnn.uint32, 2048  # (the address arms: the same, RBROWS pages)


def npages(dt: str) -> int:
    return RBROWS if dt.startswith("rb") else RROWS if dt.startswith("r") else ROWS * DIM // 1024


def _arms() -> dict:
    R108, R27, R54, R12, R1 = (0, 0, 11, 8), (0, 0, 8, 2), (0, 0, 8, 5), (0, 0, 11, 0), (0, 0, 0, 0)
    a = {}
    #                      dtype   rect  nb cstep jstep count gap  first  noc
    a["s4"] = ("bfp4", R108, 4, 1, 16, 32, 0, "own", 0)  # the scores' K blocks: 4 banks, 576 B, own streams
    a["s4u"] = ("bfp4", R108, 4, 1, 16, 37, 0, "user", 0)  # the scores op's very pages
    a["s4g1k"] = ("bfp4", R108, 4, 1, 16, 32, 1000, "own", 0)
    a["s4g2k"] = ("bfp4", R108, 4, 1, 16, 32, 2500, "own", 0)
    a["s4g5k"] = ("bfp4", R108, 4, 1, 16, 32, 5000, "own", 0)
    a["s4b8"] = ("bfp8", R108, 4, 1, 16, 32, 0, "own", 0)
    a["s4bf"] = ("bf16", R108, 4, 1, 16, 32, 0, "own", 0)
    a["s1"] = ("bfp4", R108, 4, 8, 32, 32, 0, "own", 0)  # one bank: bank 0's pages
    a["s8"] = ("bfp4", R108, 8, 1, 16, 32, 0, "own", 0)  # all 8 banks
    a["s4hot"] = ("bfp4", R108, 4, 1, 16, 32, 0, "hot", 0)  # every core the same pages
    a["s4far"] = ("bfp4", R108, 4, 1, 1024, 32, 0, "own16", 0)  # each core's blocks 128 bank pages apart
    a["s4n27"] = ("bfp4", R27, 4, 1, 16, 32, 0, "own", 0)
    a["s4n54"] = ("bfp4", R54, 4, 1, 16, 32, 0, "own", 0)
    a["s4n1"] = ("bfp4", R1, 4, 1, 16, 32, 0, "own", 0)
    a["d1n1"] = ("bfp4", R1, 1, 8, 8, 32, 0, "own", 0)  # one read at a time, bank 0
    a["d1n12"] = ("bfp4", R12, 1, 8, 8, 32, 0, "own", 0)
    a["d1"] = ("bfp4", R108, 1, 8, 8, 32, 0, "own", 0)
    a["s4noc1"] = ("bfp4", R108, 4, 1, 16, 32, 0, "own", 1)
    a["w4"] = ("bfp4", R108, 4, 1, 16, 32, 0, "own", 0, 4, 1)  # the scores op's reads and 64-byte row writes + flush
    a["w4b"] = ("bfp4", R108, 4, 1, 16, 32, 0, "own", 0, 4, 2)  # the 4 writes, one flush
    a["w4o"] = ("bfp4", R108, 0, 1, 16, 32, 0, "own", 0, 4, 1)  # the writes alone
    a["w4on1"] = ("bfp4", R1, 0, 1, 16, 32, 0, "own", 0, 4, 1)  # one core's writes alone
    a["w4on12"] = ("bfp4", R12, 0, 1, 16, 32, 0, "own", 0, 4, 1)
    # the writes' sent time by size and writers (alone), the writes beside the reads by bank, 1,088 B pages
    for nm, rect in (("z1", R1), ("z12", R12), ("z108", R108)):
        for wb in (64, 256, 1024, 2048):
            if nm == "z1" or wb in (256, 2048):
                a[f"{nm}_{wb}"] = ("bfp4", rect, 0, 1, 16, 32, 0, "own", 0, 4, 1, wb, "all")
    a["z1b_2048"] = ("bfp4", R1, 0, 1, 16, 32, 0, "own", 0, 4, 2, 2048, "all")  # 4 back to back, one flush
    a["z108lo"] = ("bfp4", R108, 0, 1, 16, 32, 0, "own", 0, 4, 1, 64, "lo")
    a["w4_2048"] = ("bfp4", R108, 4, 1, 16, 32, 0, "own", 0, 4, 1, 2048, "all")
    a["w4lo"] = ("bfp4", R108, 4, 1, 16, 32, 0, "own", 0, 4, 1, 64, "lo")
    a["w4hi"] = ("bfp4", R108, 4, 1, 16, 32, 0, "own", 0, 4, 1, 64, "hi")
    a["w4lo2k"] = ("bfp4", R108, 4, 1, 16, 32, 0, "own", 0, 4, 1, 2048, "lo")
    a["w4hi2k"] = ("bfp4", R108, 4, 1, 16, 32, 0, "own", 0, 4, 1, 2048, "hi")
    a["s4b8n1"] = ("bfp8", R1, 4, 1, 16, 32, 0, "own", 0)
    a["s4b8n27"] = ("bfp8", R27, 4, 1, 16, 32, 0, "own", 0)
    a["s4b8n54"] = ("bfp8", R54, 4, 1, 16, 32, 0, "own", 0)
    a["d1b8"] = ("bfp8", R108, 1, 8, 8, 32, 0, "own", 0)  # one 1,088 B read at a time, bank 0
    # the read time by size. noc: 0, 1 or "d" (dual: RISCV_1 on NoC 0 and RISCV_0 on NoC 1, same cores)
    R120, R64 = (0, 0, 11, 9), (0, 0, 7, 7)
    for b in (576, 1088, 2048, 2176, 4096):  # one endpoint (bank 0, NoC 0), 120 readers, 4 reads a block
        a[f"p{b}"] = (f"r{b}", R120, 4, 8, 32, 8, 0, "own", 0)
    for b in (1088, 2048):
        a[f"p{b}n1"] = (f"r{b}", R120, 4, 8, 32, 8, 0, "own", 1)  # bank 0's NoC 1 endpoint
        a[f"p{b}d"] = (f"r{b}", R120, 4, 8, 32, 8, 0, "own", "d")  # both endpoints of bank 0
    for b in (1088, 2048, 2176, 4096):  # all 8 banks, a block = 8 pages (one a bank), as mHC's 2 KB bursts
        a[f"a{b}"] = (f"r{b}", R120, 8, 1, 8, 16, 0, "own", 0)
    a["a2048n1"] = ("r2048", R120, 8, 1, 8, 16, 0, "own", 1)
    a["a2048d"] = ("r2048", R120, 8, 1, 8, 16, 0, "own", "d")
    for b in (1088, 2048):  # one read at a time over the banks (mHC's reads after the burst)
        a[f"e{b}"] = (f"r{b}", R120, 1, 1, 1, 32, 0, "own", 0)
    for b, n in ((2176, "d"), (2176, 0), (1088, "d"), (2048, "d")):  # the decode matmuls' DRAM-sharded reads
        a[f"m{b}" + ("d" if n == "d" else "n0")] = (f"r{b}", R64, 4, 8, 32, 32, 0, "bank", n)
    # a bank's share by the banks read at once (NoC 0). g<banks>: core k reads bank banks[k mod n] only (4 reads of
    # that bank a block: no core waits on two banks), 120 cores; s<n>w / s4e: each core's block one read in each of n
    # banks (the west banks 0.., the east 4..7: a core waits on all of them, as s4bf / a2048), the same bytes a bank
    for nm, bk in (("g4w", "0123"), ("g4e", "4567"), ("g2w", "01"), ("g2x", "15"), ("g2r", "04"), ("g8", "01234567")):
        a[nm] = ("r2048", R120, 4, 8, 32, 8, 0, "g" + bk, 0)
    a["g4w1088"] = ("r1088", R120, 4, 8, 32, 8, 0, "g0123", 0)
    a["g2w1088"] = ("r1088", R120, 4, 8, 32, 8, 0, "g01", 0)
    a["s4w"] = ("r2048", R120, 4, 1, 8, 8, 0, "own", 0)
    a["s4e"] = ("r2048", R120, 4, 1, 8, 8, 0, "own+4", 0)
    a["s2w"] = ("r2048", R120, 2, 1, 8, 16, 0, "own", 0)
    a["s4w1088"] = ("r1088", R120, 4, 1, 8, 8, 0, "own", 0)
    # what makes s4bf (4 west banks, every core each bank) slower than s4w; g4w's single-bank control and its
    # outstanding reads; g4w on NoC 1 and on both NoCs. g<banks>/<on>: only the cores whose bank is in <on> read
    a["s4wj16"] = ("r2048", R120, 4, 1, 16, 32, 0, "own", 0)  # s4bf's pages (blocks 2 bank pages apart), 120 cores
    a["s4wc32"] = ("r2048", R120, 4, 1, 8, 32, 0, "own", 0)  # contiguous, 32 blocks
    a["s4bfj8"] = ("bf16", R108, 4, 1, 8, 32, 0, "own", 0)  # s4bf with contiguous blocks
    a["s4w108"] = ("r2048", R108, 4, 1, 16, 32, 0, "own", 0)  # s4bf's cores and pages, row-major pages
    a["g4w_b0"] = ("r2048", R120, 4, 8, 32, 8, 0, "g0123/0", 0)  # g4w's bank-0 cores alone
    a["g4w_b02"] = ("r2048", R120, 4, 8, 32, 8, 0, "g0123/02", 0)
    a["g4w1"] = ("r2048", R120, 1, 8, 8, 32, 0, "g0123", 0)  # one read at a time
    a["g4w8"] = ("r2048", R120, 8, 8, 64, 4, 0, "g0123", 0)  # 8 at a time
    a["g4wn1"] = ("r2048", R120, 4, 8, 32, 8, 0, "g0123", 1)
    a["g4wd"] = ("r2048", R120, 4, 8, 32, 8, 0, "g0123", "d")
    # bank 0's address order and an endpoint's reads in flight. q<s>: each core's 4-read blocks of bank pages s
    # apart (cstep 8 s tensor pages), its 8 blocks on (the cores' runs 32 s bank pages apart); i1 / i2: the cores
    # interleaved, core k at bank page k (2 k), its reads 120 (240) pages on; hot2048: every core the same pages
    for st in (1, 2, 4, 8, 16, 32):
        a[f"q{st}"] = ("rb2048", R120, 4, 8 * st, 32 * st, 8, 0, "own", 0)
    a["i1"] = ("r2048", R120, 4, 960, 3840, 8, 0, "il8", 0)
    a["i2"] = ("r2048", R120, 4, 1920, 7680, 8, 0, "il16", 0)
    a["hot2048"] = ("r2048", R120, 4, 8, 32, 8, 0, "hot", 0)
    a["p2048x1"] = ("r2048", R120, 1, 8, 8, 32, 0, "own", 0)  # 120 cores on bank 0, 1 read at a time
    a["p2048x8"] = ("r2048", R120, 8, 8, 64, 4, 0, "own", 0)  # 8 at a time
    a["g4w1_b0"] = ("r2048", R120, 1, 8, 8, 32, 0, "g0123/0", 0)  # g4w's 30 bank-0 cores alone, 1 at a time
    a["g4w8_b0"] = ("r2048", R120, 8, 8, 64, 4, 0, "g0123/0", 0)  # 8 at a time
    # a bank's share by its NoC 0 endpoint, banks two at a time (the g2w 0 + 1, g2x 1 + 5, g2r 0 + 4 arms above beside
    # these) and one at a time by g4w's / g4e's own 30 cores (mHC's write cores reading banks 0 / 1 are ~2.4 K cycles
    # slower on the device)
    for bk in ("23", "45", "67", "26", "37", "05", "14"):
        a[f"g2_{bk}"] = ("r2048", R120, 4, 8, 32, 8, 0, "g" + bk, 0)
    for bk in "123":
        a[f"g4w_b{bk}"] = ("r2048", R120, 4, 8, 32, 8, 0, f"g0123/{bk}", 0)
    for bk in "4567":
        a[f"g4e_b{bk}"] = ("r2048", R120, 4, 8, 32, 8, 0, f"g4567/{bk}", 0)
    # bank 0 by the first n cores of column 0 (k = 12 y), k reads of 2 KB at a time, 256 reads a core
    for n in (1, 2, 4, 8):
        for nb in (1, 2, 4, 8):
            a[f"u{n}x{nb}"] = ("r2048", R120, nb, 8, 8 * nb, 256 // nb, 0, "own@" + ".".join(str(12 * y) for y in range(n)), 0)
    # u8x1's 8 readers with their runs D bank pages apart (v<D>x<k>; D 256 is u8x1): where a reader's interleaving
    # in the bank costs (the bank's stripe and row by the spacing)
    own8 = ".".join(str(12 * y) for y in range(8))
    for d, nb in ((0, 1), (1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (32, 1), (33, 1), (34, 1), (64, 1), (128, 1),
                  (1, 2), (32, 2)):
        a[f"v{d}x{nb}"] = ("r2048", R120, nb, 8, 8 * nb, 256 // nb, 0, f"sp{d}@" + own8, 0)
    # n readers k at a time with their runs D bank pages apart (c<n>d<D>x<k>; D 256 is u<n>x<k>): whether two
    # readers' blocks cost each other only when their runs share a bank (128 KB apart) or whenever they interleave
    for n, d, nb in ((2, 1, 2), (2, 32, 2), (2, 64, 2), (2, 1, 4), (2, 32, 4), (2, 1, 8), (4, 1, 2), (4, 32, 2),
                     (8, 1, 8), (8, 32, 8)):
        own = ".".join(str(12 * y) for y in range(n))
        a[f"c{n}d{d}x{nb}"] = ("r2048", R120, nb, 8, 8 * nb, 256 // nb, 0, f"sp{d}@" + own, 0)
    return a


ARMS = _arms()


def first_of(mode: str, k: int, count: int, jstep: int, ncores: int = 0, partner: bool = False) -> int:
    if mode.startswith("own@"):  # (only the listed cores read, the i-th listed its own run i; active() below)
        ks = [int(v) for v in mode[4:].split(".")]
        return (ks.index(k) if k in ks else 0) * count * jstep
    if mode.startswith("sp"):  # (only the listed cores read, the i-th listed from bank page i x D on)
        d, ks = mode[2:].split("@")
        ks = [int(v) for v in ks.split(".")]
        return (ks.index(k) if k in ks else 0) * int(d) * 8
    if mode in ("own", "own+4"):  # (own+4: the same 4 pages on, the east banks 4..7 for a block of 4 from bank 0)
        return (k + (ncores if partner else 0)) * count * jstep + (4 if mode == "own+4" else 0)
    if mode.startswith("g"):  # (core k bank banks[k mod n] only, its own run of count x 4 of that bank's pages;
        # a dual arm's partner 64 runs on; /on: the active banks, active() below)
        banks = [int(c) for c in mode[1:].split("/")[0]]
        return banks[k % len(banks)] + 8 * 32 * (k // len(banks) + (64 if partner else 0))
    if mode == "bank":  # (core k: bank k mod 8 only, its own run of that bank's pages; the partner the next run)
        return k % 8 + count * jstep * (2 * (k // 8) + (1 if partner else 0))
    if mode == "own16":  # (each core 16 pages on: the same banks, blocks far apart)
        return k * 16
    if mode == "hot":
        return 0
    if mode.startswith("il"):  # (core k at page k x the unit, the cores interleaved)
        return k * int(mode[2:])
    assert mode == "user"
    return (k // 7) * 4096 + (k % 7) * 37 * jstep


def active(mode: str, k: int) -> bool:
    """g<banks>/<on>: core k reads only if its bank is in <on> (else count 0: a record and no reads);
    own@<list>: only the listed cores"""
    if mode.startswith("own@"):
        return k in [int(v) for v in mode[4:].split(".")]
    if mode.startswith("sp"):
        return k in [int(v) for v in mode.split("@")[1].split(".")]
    if not mode.startswith("g") or "/" not in mode:
        return True
    banks, on = mode[1:].split("/")
    return banks[k % len(banks)] in on


def program(mesh, tensors, wt, rec: int, arm: str, slot: int):
    dt, (x0, y0, x1, y1), nb, cstep, jstep, count, gap, fmode, noc = ARMS[arm][:9]
    nw, wmode = ARMS[arm][9:11] if len(ARMS[arm]) > 9 else (0, 0)
    wbytes, wbank = ARMS[arm][11:13] if len(ARMS[arm]) > 11 else (64, "all")
    w = tensors[dt]
    acc = ttnn.TensorAccessorArgs(w).get_compile_time_args() + ttnn.TensorAccessorArgs(wt).get_compile_time_args()
    cores = [ttnn.CoreCoord(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    dual = noc == "d"
    parts = [(False, slot)] + ([(True, slot + len(ARMS))] if dual else [])
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    kernels, cbs = [], []
    for partner, sl in parts:
        rt = ttnn.RuntimeArgs()
        for k, c in enumerate(cores):
            first = first_of(fmode, k, count, jstep, len(cores), partner)
            last = first + (count - 1) * jstep + max(nb - 1, 0) * cstep
            assert last < npages(dt), (arm, k, last)
            if wbank == "all":
                wpage, wstride = k // 7, 16
            else:  # (banks 0-3 or 4-7: page bank + 8 (4 (k // 4) + q), each core its own 4 pages)
                wpage, wstride = (k % 4) + (4 if wbank == "hi" else 0) + 32 * (k // 4), 8
            assert wpage + 3 * wstride < WROWS * WCOLS * 4 // 2048, (arm, k, wpage)
            rt[c.x][c.y] = [w.buffer_address(), first, count if active(fmode, k) else 0, nb, cstep, jstep, gap, rec, sl,
                            wt.buffer_address(), wpage, nw, wstride, wbytes, wmode, (k % 7) * 37]  # fmt: skip
        cb = CB + (1 if partner else 0)
        if partner:
            proc, nocv = ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1
        else:
            proc = ttnn.DataMovementProcessor.RISCV_1
            nocv = ttnn.NOC.NOC_1 if noc == 1 else ttnn.NOC.NOC_0
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=crs, compile_time_args=[cb, sl] + acc, runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=nocv),
        ))  # fmt: skip
        cbs.append(ttnn.CBDescriptor(
            total_size=NBMAX * PAGE[dt], core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb, data_format=DT[dt], page_size=PAGE[dt])],
        ))  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dram_many_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    assert gx >= 12 and gy >= 10, (gx, gy)
    assert mesh.dram_grid_size().x == 8
    arms = os.environ.get("DRAM_MANY_ARMS", ",".join(ARMS)).split(",")
    assert all(a in ARMS for a in arms), arms
    nrec = 2 * len(ARMS)  # (an arm's records at its index, a dual arm's partner's at index + the number of arms)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    spec = ttnn.ShardSpec(crs, [nrec, 16], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * nrec, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    tensors = {}
    for d in sorted({ARMS[a][0] for a in arms}):
        if d.startswith("r"):  # (row-major uint32: one row of PAGE[d] bytes a page)
            tensors[d] = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, npages(d), PAGE[d] // 4]), ttnn.uint32,
                                                        ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        else:
            tensors[d] = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, ROWS, DIM]), DT[d], ttnn.TILE_LAYOUT, mesh,
                                                        ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    wt = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, WROWS, WCOLS]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                        ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"DRAM_MANY order {','.join(arms)}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at L1 {rec:#x}",
          flush=True)  # fmt: skip
    for arm in arms:
        ttnn.generic_op([tensors[ARMS[arm][0]], res], program(mesh, tensors, wt, rec, arm, list(ARMS).index(arm)))
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, nrec, 16) for c in ttnn.get_device_tensors(res)]
    path = os.environ.get("DRAM_MANY_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump({"arms": arms, "all_arms": list(ARMS), "grid": [gx, gy], "clk_mhz": CLK_MHZ,
                       "partners": {a: list(ARMS).index(a) + len(ARMS) for a in arms if ARMS[a][8] == "d"},
                       "kernels": {a: [ARMS[a][0], list(ARMS[a][1])] + list(ARMS[a][2:]) for a in arms},
                       "recs": torch.stack(chips).tolist()}, f)  # fmt: skip
    bad = 0
    for arm in arms:
        slots = [list(ARMS).index(arm)] + ([list(ARMS).index(arm) + len(ARMS)] if ARMS[arm][8] == "d" else [])
        x0, y0, x1, y1 = ARMS[arm][1]
        count = ARMS[arm][5]
        spans, waits, xw = [], [], []
        for recs in chips:
            rs = []
            for slot in slots:
                for y in range(y0, y1 + 1):
                    for x in range(x0, x1 + 1):
                        r = recs[y * gx + x][slot].tolist()
                        if r[0] != ((MAGIC << 16) | slot):
                            bad += 1
                            continue
                        rs.append(r)
            if rs:
                t0 = min(r[4] for r in rs)
                spans.append(max((r[5] - t0) & M32 for r in rs) / CLK_MHZ)
                waits.extend(r[6] / count for r in rs)
                xw.extend(r[12] / count for r in rs)
        med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
        print(f"DRAM_MANY {arm:8s}: span {med(spans):8.2f} us (median over chips), block wait {med(waits):7.1f} "
              f"cycles, writes' flush wait a block {med(xw):7.1f} (medians over cores and chips)", flush=True)  # fmt: skip
    print(f"RESULT dram_many: {len(arms)} arms on {len(chips)} chips; records missing {bad}", flush=True)
    for t in list(tensors.values()) + [res, wt]:
        ttnn.deallocate(t)
