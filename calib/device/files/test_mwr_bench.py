"""mwr: mHC's write stage alone.
The decode's mhc_stream_write_read begins with 32 cores (logical x 1 .. 8, y 0 .. 3) each writing 16 KB + 8 KB + 8 KB
to each of the 3 other cores of its column on rows 0 .. 3, on NoC 0: the writes to a row above wrap around the torus
(9 .. 11 hops, across the dateline), those to a row below do not (1 .. 3 hops). orrery runs the op 5 % slower than the
device and the physical write VC buffer (16 flits) slows this stage +0.4 us more.
This bench runs that stage alone: the real pattern (16 + 8 + 8 KB a peer), the same bytes as 2 x 16 KB / 4 x 8 KB /
16 x 2 KB packets, only the wrapping (up) or the short (down) flows, NoC 1 (where up is short and down wraps), one
column alone, and one writer alone on a wrapping / short path. Kernel mwr_bench.cpp (rwov_bench.cpp + a fixed target a
phase and the doubled first write); one kernel a grid row so the record gives each row's medians; record as matrix3's
(tools/orrery_nreq2.py reads it).
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_mwr_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/mwr_bench.cpp"
CB_SRC, CB_RING, CB_DRAM, CB_SINK = 0, 1, 2, 3
SRC_BYTES = 64 * 1024  # the L1 writes' sink on every core
RING_BYTES = 32 * 1024  # the writes' source
DCB_BYTES = 296 * 1024  # the reads' landing
DPAGE = 8192  # the DRAM tensor's page (a row of 2,048 uint32)
RSTRIDE, WSTRIDE = 132, 40  # read / write pages a core
SH_R, SH_W = 128, 64  # the shared page sets' spans (reads from page 0, writes from the shared write pages)
NREC = 32
M32 = 0xFFFFFFFF
MAGIC = 0xD3A4
CLK_MHZ = 1350.0
DR, LR, DW, LW, AT, RW = 0, 1, 2, 3, 4, 5
RB, WB, AB, PB = 1, 2, 4, 8


def P(kind, count, nbytes, bar=0, vc=None, stride=1, shared=False, posted=False, corebank=False, bset=None, flush=False,
      gap=0, tgt=None, dbl=False):
    # bset: None (every bank) or the first of the 4 banks the phase cycles; flush: noc_async_writes_flushed() after each
    # write; gap: 16 x gap cycles after each transaction (rwov_bench.cpp's aux bits 23 / 24 .. 31); tgt: the phase's
    # fixed target (the index into the core's own target list, mwr_bench.cpp's aux bits 4 .. 6); dbl: the first
    # transaction twice nbytes (aux bit 7)
    bs = 0 if bset is None else 4 | (bset << 3)
    assert 0 <= gap < 256 and (tgt is None or 0 <= tgt < 7)
    vcf = (0 if vc is None else vc + 1) | ((0 if tgt is None else tgt + 1) << 4) | (int(dbl) << 7)
    return (kind, count, nbytes, bar, vcf - 1, stride, int(shared),
            int(posted) | 2 * int(corebank) | bs | (int(flush) << 6) | (gap << 7))


def K(risc, noc, cores, phases, to="all"):
    # cores: "rowN" = logical (1 .. 8, N) (mHC's write cores of grid row N), "colN" style lists below, or "cXY" one core
    # (X, Y); to: each core's own target list: "colall" / "colup" / "coldn" (the other cores of its column on rows
    # 0 .. 3, all / above it / below it, ascending rows) or "cXY" one core
    return (risc, noc, cores, phases, to)


# (label, [(risc, noc, cores, [phases], targets)]); the reader: "one" = logical (5, 4) (geometry A) or "r2" = (2, 4)
# (B), RISCV_1 / NoC 0, 4 chunks of 16 x 2 KB DRAM reads + a read barrier; the light writer "wN" = (N, 4) RISCV_0 /
# NoC 0, 96 packets of the arm's size with a flush after each ("f": back to back) to "tN" = (N, 4); the heavy
# writer "nN" = (N, 1) of T's column, 128 x 8 KB back to back to T (NoC 0 enters T's router from the north)
ARMS = [
    ("mx", [K(0, 0, "row0", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colall"), K(0, 0, "row1", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colall"), K(0, 0, "row2", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colall"), K(0, 0, "row3", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colall")]),  # fmt: skip
    ("m16", [K(0, 0, "row0", [P(LW, 2, 16384, bar=0, tgt=0), P(LW, 2, 16384, bar=0, tgt=1), P(LW, 2, 16384, bar=WB, tgt=2)], "colall"), K(0, 0, "row1", [P(LW, 2, 16384, bar=0, tgt=0), P(LW, 2, 16384, bar=0, tgt=1), P(LW, 2, 16384, bar=WB, tgt=2)], "colall"), K(0, 0, "row2", [P(LW, 2, 16384, bar=0, tgt=0), P(LW, 2, 16384, bar=0, tgt=1), P(LW, 2, 16384, bar=WB, tgt=2)], "colall"), K(0, 0, "row3", [P(LW, 2, 16384, bar=0, tgt=0), P(LW, 2, 16384, bar=0, tgt=1), P(LW, 2, 16384, bar=WB, tgt=2)], "colall")]),  # fmt: skip
    ("m8", [K(0, 0, "row0", [P(LW, 4, 8192, bar=0, tgt=0), P(LW, 4, 8192, bar=0, tgt=1), P(LW, 4, 8192, bar=WB, tgt=2)], "colall"), K(0, 0, "row1", [P(LW, 4, 8192, bar=0, tgt=0), P(LW, 4, 8192, bar=0, tgt=1), P(LW, 4, 8192, bar=WB, tgt=2)], "colall"), K(0, 0, "row2", [P(LW, 4, 8192, bar=0, tgt=0), P(LW, 4, 8192, bar=0, tgt=1), P(LW, 4, 8192, bar=WB, tgt=2)], "colall"), K(0, 0, "row3", [P(LW, 4, 8192, bar=0, tgt=0), P(LW, 4, 8192, bar=0, tgt=1), P(LW, 4, 8192, bar=WB, tgt=2)], "colall")]),  # fmt: skip
    ("m2", [K(0, 0, "row0", [P(LW, 16, 2048, bar=0, tgt=0), P(LW, 16, 2048, bar=0, tgt=1), P(LW, 16, 2048, bar=WB, tgt=2)], "colall"), K(0, 0, "row1", [P(LW, 16, 2048, bar=0, tgt=0), P(LW, 16, 2048, bar=0, tgt=1), P(LW, 16, 2048, bar=WB, tgt=2)], "colall"), K(0, 0, "row2", [P(LW, 16, 2048, bar=0, tgt=0), P(LW, 16, 2048, bar=0, tgt=1), P(LW, 16, 2048, bar=WB, tgt=2)], "colall"), K(0, 0, "row3", [P(LW, 16, 2048, bar=0, tgt=0), P(LW, 16, 2048, bar=0, tgt=1), P(LW, 16, 2048, bar=WB, tgt=2)], "colall")]),  # fmt: skip
    ("mxn1", [K(1, 1, "row0", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colall"), K(1, 1, "row1", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colall"), K(1, 1, "row2", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colall"), K(1, 1, "row3", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colall")]),  # fmt: skip
    ("upx", [K(0, 0, "row1", [P(LW, 3, 8192, bar=WB, tgt=0, dbl=True)], "colup"), K(0, 0, "row2", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=WB, tgt=1, dbl=True)], "colup"), K(0, 0, "row3", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colup")]),  # fmt: skip
    ("dnx", [K(0, 0, "row0", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "coldn"), K(0, 0, "row1", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=WB, tgt=1, dbl=True)], "coldn"), K(0, 0, "row2", [P(LW, 3, 8192, bar=WB, tgt=0, dbl=True)], "coldn")]),  # fmt: skip
    ("upxn1", [K(1, 1, "row1", [P(LW, 3, 8192, bar=WB, tgt=0, dbl=True)], "colup"), K(1, 1, "row2", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=WB, tgt=1, dbl=True)], "colup"), K(1, 1, "row3", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colup")]),  # fmt: skip
    ("dnxn1", [K(1, 1, "row0", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "coldn"), K(1, 1, "row1", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=WB, tgt=1, dbl=True)], "coldn"), K(1, 1, "row2", [P(LW, 3, 8192, bar=WB, tgt=0, dbl=True)], "coldn")]),  # fmt: skip
    ("up2", [K(0, 0, "row1", [P(LW, 16, 2048, bar=WB, tgt=0)], "colup"), K(0, 0, "row2", [P(LW, 16, 2048, bar=0, tgt=0), P(LW, 16, 2048, bar=WB, tgt=1)], "colup"), K(0, 0, "row3", [P(LW, 16, 2048, bar=0, tgt=0), P(LW, 16, 2048, bar=0, tgt=1), P(LW, 16, 2048, bar=WB, tgt=2)], "colup")]),  # fmt: skip
    ("dn2", [K(0, 0, "row0", [P(LW, 16, 2048, bar=0, tgt=0), P(LW, 16, 2048, bar=0, tgt=1), P(LW, 16, 2048, bar=WB, tgt=2)], "coldn"), K(0, 0, "row1", [P(LW, 16, 2048, bar=0, tgt=0), P(LW, 16, 2048, bar=WB, tgt=1)], "coldn"), K(0, 0, "row2", [P(LW, 16, 2048, bar=WB, tgt=0)], "coldn")]),  # fmt: skip
    ("colx", [K(0, 0, "c60", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colall"), K(0, 0, "c61", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colall"), K(0, 0, "c62", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colall"), K(0, 0, "c63", [P(LW, 3, 8192, bar=0, tgt=0, dbl=True), P(LW, 3, 8192, bar=0, tgt=1, dbl=True), P(LW, 3, 8192, bar=WB, tgt=2, dbl=True)], "colall")]),  # fmt: skip
    ("o16w", [K(0, 0, "c63", [P(LW, 6, 16384, bar=WB, tgt=0)], "c60")]),  # fmt: skip
    ("o16s", [K(0, 0, "c60", [P(LW, 6, 16384, bar=WB, tgt=0)], "c63")]),  # fmt: skip
    ("o8w", [K(0, 0, "c63", [P(LW, 12, 8192, bar=WB, tgt=0)], "c60")]),  # fmt: skip
    ("o8s", [K(0, 0, "c60", [P(LW, 12, 8192, bar=WB, tgt=0)], "c63")]),  # fmt: skip
    ("o2w", [K(0, 0, "c63", [P(LW, 48, 2048, bar=WB, tgt=0)], "c60")]),  # fmt: skip
    ("o2s", [K(0, 0, "c60", [P(LW, 48, 2048, bar=WB, tgt=0)], "c63")]),  # fmt: skip
    ("o16wn1", [K(1, 1, "c60", [P(LW, 6, 16384, bar=WB, tgt=0)], "c63")]),  # fmt: skip
    ("o16sn1", [K(1, 1, "c63", [P(LW, 6, 16384, bar=WB, tgt=0)], "c60")]),  # fmt: skip
]


VX = {}  # logical core -> its virtual NoC x (filled in bench())
WRITERS = {"wa": [(2, 4)], "wx": [(7, 4)], "ww": [(0, 4)], "n1": [(6, 1)], "n3": [(8, 1)], "n4": [(7, 1)],
           "n5": [(10, 1)], "nw": [(2, 1)]}


def cores_of(gx, gy, which: str) -> list:
    if which.startswith("row"):
        return [(x, int(which[3:])) for x in range(1, 9)]
    assert which[0] == "c" and len(which) == 3, which
    return [(int(which[1]), int(which[2]))]


def targets_of(core, to: str) -> list:
    x, y = core
    if to.startswith("col"):
        rows = [r for r in range(4) if r != y and (to == "colall" or (r < y if to == "colup" else r > y))]
        return [(x, r) for r in rows]
    assert to[0] == "c" and len(to) == 3, to
    return [(int(to[1]), int(to[2]))]


def arm_program(mesh, gx, gy, rec: int, dram, arm: int, slot: int):
    label, kerns = ARMS[arm]
    dacc = ttnn.TensorAccessorArgs(dram).get_compile_time_args()
    daddr = dram.buffer_address()
    wshared = gx * gy * (RSTRIDE + WSTRIDE)

    def xy(c):
        v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        return v.x | (v.y << 8)

    one = lambda c: ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))  # noqa: E731
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    fmt = lambda i, ps: [ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=ps)]  # noqa: E731
    cbs = [
        ttnn.CBDescriptor(total_size=SRC_BYTES, core_ranges=grid, format_descriptors=fmt(CB_SRC, 2048)),
        ttnn.CBDescriptor(total_size=RING_BYTES, core_ranges=grid, format_descriptors=fmt(CB_RING, 2048)),
        ttnn.CBDescriptor(total_size=DCB_BYTES, core_ranges=grid, format_descriptors=fmt(CB_DRAM, 2048)),
        ttnn.CBDescriptor(total_size=SRC_BYTES, core_ranges=grid, format_descriptors=fmt(CB_SINK, 2048)),
    ]
    kernels, used = [], set()
    for kidx, (risc, noc, which, phases, to) in enumerate(kerns):
        readers = cores_of(gx, gy, which)
        assert not any((risc, c) in used for c in readers), (label, risc)
        used |= {(risc, c) for c in readers}
        rt = ttnn.RuntimeArgs()
        for x, y in readers:
            t_xy = [xy(c) for c in targets_of((x, y), to)]
            k = x + y * gx  # the core's index over the whole grid (its DRAM pages and its L1 targets)
            ph = []
            for kind, count, nbytes, bar, vc, stride, shared, posted in phases:
                assert (nbytes <= DPAGE or (kind == LW and nbytes <= 16384)) and (kind not in (LR, LW) or SRC_BYTES % nbytes == 0) and 1 <= stride < 256
                ph += [kind | (bar << 8), count, nbytes, (vc + 1) | (stride << 8) | (shared << 16) | (posted << 17)]  # posted | corebank << 1 | bset << 2 | off << 3 | flush << 6 | gap << 7
            rt[x][y] = [rec, slot, k, len(t_xy), daddr, k * RSTRIDE, gx * gy * RSTRIDE + k * WSTRIDE, len(phases),
                        wshared, SH_R, SH_W] + ph + t_xy  # fmt: skip
        dm = ttnn.DataMovementProcessor.RISCV_1 if risc else ttnn.DataMovementProcessor.RISCV_0
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL,
            core_ranges=ttnn.CoreRangeSet([one(c) for c in readers]),
            compile_time_args=[CB_SRC, CB_RING, CB_DRAM, CB_SINK, arm, risc, SRC_BYTES, DCB_BYTES, kidx] + dacc,
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=dm, noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0),
        ))  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_mwr_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    assert gy >= 10 and gx >= 11, (gx, gy)
    runs = int(os.environ.get("NREQ_RUNS", "3"))
    for i in range(gx * gy):
        c = (i % gx, i // gx)
        VX[c] = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c)).x
    print(f"NREQ virtual x of the logical columns: {[VX[(x, 0)] for x in range(gx)]}", flush=True)
    labels = [a[0] for a in ARMS]
    arms = os.environ.get("NREQ_ARMS", ",".join(labels)).split(",")
    nrec = 4 * len(ARMS)
    assert all(a in labels for a in arms) and runs <= 4, (arms, runs)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    spec = ttnn.ShardSpec(crs, [nrec, 32], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * nrec, 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    pages = gx * gy * (RSTRIDE + WSTRIDE) + 2 * SH_W
    dram = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, pages, DPAGE // 4]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                          mesh, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"NREQ order {','.join(arms)} runs {runs}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at "
          f"L1 {rec:#x}; DRAM {pages} pages of {DPAGE} B at {dram.buffer_address():#x}", flush=True)  # fmt: skip
    slots, info = {}, {}
    for arm in arms:
        a = labels.index(arm)
        for r in range(runs):
            slots[(arm, r)] = 4 * a + r
            prog = arm_program(mesh, gx, gy, rec, dram, a, 4 * a + r)
            ttnn.generic_op([dram, res], prog)
        info[arm] = [len(cores_of(gx, gy, k[2])) for k in ARMS[a][1]]
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, nrec, 32) for c in ttnn.get_device_tensors(res)]
    bad, store = 0, {"arms": arms, "runs": runs, "grid": [gx, gy], "clk_mhz": CLK_MHZ, "rows": []}
    try:
        store["device_ids"] = [int(i) for i in mesh.get_device_ids()]
    except Exception:  # noqa: BLE001
        store["device_ids"] = None
    med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
    for arm in arms:
        a = labels.index(arm)
        kerns = ARMS[a][1]
        per = {"arm": arm, "chips": []}
        whole = {k: [] for k in range(len(kerns))}
        phs = {k: [[[], []] for _ in kerns[k][3]] for k in range(len(kerns))}
        for t in chips:
            recs = []
            for r in range(runs):
                sl = slots[(arm, r)]
                for core in range(gx * gy):
                    for risc in (0, 1):
                        x = t[core, sl, 16 * risc:16 * risc + 16].tolist()
                        if x[0] != ((MAGIC << 16) | sl) or not 0 <= x[14] < len(kerns) or kerns[x[14]][0] != risc:
                            continue
                        k = x[14]
                        phases = kerns[k][3]
                        rel = lambda v: ((v - x[2]) & M32) if v else -1  # noqa: E731
                        pp = [[rel(x[4 + 2 * i]), rel(x[5 + 2 * i])] for i in range(len(phases))]
                        recs.append([r, k, core % gx, core // gx, (x[3] - x[2]) & M32, pp])
                        whole[k].append(((x[3] - x[2]) & M32) / CLK_MHZ)
                        prev = 0
                        for i, (ti, tb) in enumerate(pp):
                            phs[k][i][0].append((ti - prev) / CLK_MHZ)
                            if tb >= 0:
                                phs[k][i][1].append((tb - ti) / CLK_MHZ)
                            prev = tb if tb >= 0 else ti
            bad += len(recs) != runs * sum(info[arm])
            per["chips"].append(recs)
        store["rows"].append(per)
        for k, (risc, noc, which, phases, _to) in enumerate(kerns):
            desc = " ".join(f"{'DR LR DW LW AT RW'.split()[kd]}{c}x{b}{'+b' if bar else ''}{f'v{vc}' if vc >= 0 else ''}"
                            f"{f's{st}' if st > 1 else ''}{'S' if sh else ''}{'p' if po & 1 else ''}{f'B{po >> 3}' if po & 4 else ''}"
                            for kd, c, b, bar, vc, st, sh, po in phases)  # fmt: skip
            cells = " | ".join(f"issue {med(p[0]):.3f}" + (f" bar {med(p[1]):.3f}" if p[1] else "") for p in phs[k])
            print(f"NREQ {arm:16s} k{k} r{risc}n{noc} {which} {desc}: {info[arm][k]} cores; us whole "
                  f"{med(whole[k]):.3f} (max {max(whole[k]) if whole[k] else float('nan'):.3f}); {cells}",
                  flush=True)  # fmt: skip
    path = os.environ.get("NREQ_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT mwr: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}",
          flush=True)  # fmt: skip
    for x in (res, dram):
        ttnn.deallocate(x)
