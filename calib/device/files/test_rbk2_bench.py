"""rbk2: which flows a write packet waiting at a busy eject blocks.
test_rback_bench.py found: a reader (logical (5, 4)) reading DRAM on NoC 0 while a light
writer (2, 4) (8 KB, flush after each) writes east past its exit to a target T whose eject a heavy writer (T's column,
logical y 1) fills: the reader's issue goes to 2.83 us a chunk (as with the light writer back to back) when T is 5 or 7
hops east of the reader, 1.12 when T is 1 hop east. This bench splits the shape: the reader's DRAM channels (all / 0-3
on the west column / 3-6 / 4-7 on the east column: channel 7's NoC 0 endpoint (9, 6) is on the reader's row, so its
responses run east along that row through T's router when T is east of the DRAM column or west of the reader), T 4
hops on (logical (7, 4), the light writer's path 7 hops), the light writer back to back to T 1 hop on, a light writer
off the reader's path ((7, 4) -> (10, 4)) and one west of the reader ((0, 4) -> (2, 4)). Kernel rwov_bench.cpp as
test_rthru_bench.py / test_rback_bench.py (matrix3 + flush / gap / bank set bits); its record matrix3's (tools/orrery_nreq2.py reads it).
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_rbk2_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/rwov_bench.cpp"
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
      gap=0):
    # bset: None (every bank) or the first of the 4 banks the phase cycles; flush: noc_async_writes_flushed() after each
    # write; gap: 16 x gap cycles after each transaction (rwov_bench.cpp's aux bits 23 / 24 .. 31)
    bs = 0 if bset is None else 4 | (bset << 3)
    assert 0 <= gap < 256
    return (kind, count, nbytes, bar, -1 if vc is None else vc, stride, int(shared),
            int(posted) | 2 * int(corebank) | bs | (int(flush) << 6) | (gap << 7))


def K(risc, noc, cores, phases, to="all"):
    # to: the L1 target of the writers' writes: "t1" / "t3" / "t4" / "t5" / "tw" (logical (6, 4) / (8, 4) / (7, 4) /
    # (10, 4) / (2, 4))
    return (risc, noc, cores, phases, to)


# (label, [(risc, noc, cores, [phases], targets)]); the reader: logical (5, 4), RISCV_1 / NoC 0, 4 chunks of 16 reads +
# a read barrier; the light writer wa = (2, 4) RISCV_0 / NoC 0, 8 KB with a flush after each (or "f": back to back) to
# T1 (6, 4) / T3 (8, 4) / T5 (10, 4); the heavy writer nN = (c, 1) of T's column, 8 KB back to back to T (NoC 0 enters
# T's router from the north; NoC 1 from the south: another input, the same eject)
ARMS = [
    ("r0", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB)])]),  # fmt: skip
    ("r0b0", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB, bset=0), P(DR, 16, 2048, bar=RB, bset=0), P(DR, 16, 2048, bar=RB, bset=0), P(DR, 16, 2048, bar=RB, bset=0)])]),  # fmt: skip
    ("r0b4", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4)])]),  # fmt: skip
    ("l3", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB)]), K(0, 0, "wa", [P(LW, 64, 8192, bar=WB, flush=True)], "t3")]),  # fmt: skip
    ("lh1", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB)]), K(0, 0, "wa", [P(LW, 64, 8192, bar=WB, flush=True)], "t1"), K(0, 0, "n1", [P(LW, 96, 8192, bar=WB, flush=False)], "t1")]),  # fmt: skip
    ("lh3", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB)]), K(0, 0, "wa", [P(LW, 64, 8192, bar=WB, flush=True)], "t3"), K(0, 0, "n3", [P(LW, 96, 8192, bar=WB, flush=False)], "t3")]),  # fmt: skip
    ("lh3b0", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB, bset=0), P(DR, 16, 2048, bar=RB, bset=0), P(DR, 16, 2048, bar=RB, bset=0), P(DR, 16, 2048, bar=RB, bset=0)]), K(0, 0, "wa", [P(LW, 64, 8192, bar=WB, flush=True)], "t3"), K(0, 0, "n3", [P(LW, 96, 8192, bar=WB, flush=False)], "t3")]),  # fmt: skip
    ("lh3b3", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB, bset=3), P(DR, 16, 2048, bar=RB, bset=3), P(DR, 16, 2048, bar=RB, bset=3), P(DR, 16, 2048, bar=RB, bset=3)]), K(0, 0, "wa", [P(LW, 64, 8192, bar=WB, flush=True)], "t3"), K(0, 0, "n3", [P(LW, 96, 8192, bar=WB, flush=False)], "t3")]),  # fmt: skip
    ("lh3b4", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4)]), K(0, 0, "wa", [P(LW, 64, 8192, bar=WB, flush=True)], "t3"), K(0, 0, "n3", [P(LW, 96, 8192, bar=WB, flush=False)], "t3")]),  # fmt: skip
    ("lh1b0", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB, bset=0), P(DR, 16, 2048, bar=RB, bset=0), P(DR, 16, 2048, bar=RB, bset=0), P(DR, 16, 2048, bar=RB, bset=0)]), K(0, 0, "wa", [P(LW, 64, 8192, bar=WB, flush=True)], "t1"), K(0, 0, "n1", [P(LW, 96, 8192, bar=WB, flush=False)], "t1")]),  # fmt: skip
    ("lh1b4", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4)]), K(0, 0, "wa", [P(LW, 64, 8192, bar=WB, flush=True)], "t1"), K(0, 0, "n1", [P(LW, 96, 8192, bar=WB, flush=False)], "t1")]),  # fmt: skip
    ("lh4", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB)]), K(0, 0, "wa", [P(LW, 64, 8192, bar=WB, flush=True)], "t4"), K(0, 0, "n4", [P(LW, 96, 8192, bar=WB, flush=False)], "t4")]),  # fmt: skip
    ("lh4b3", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB, bset=3), P(DR, 16, 2048, bar=RB, bset=3), P(DR, 16, 2048, bar=RB, bset=3), P(DR, 16, 2048, bar=RB, bset=3)]), K(0, 0, "wa", [P(LW, 64, 8192, bar=WB, flush=True)], "t4"), K(0, 0, "n4", [P(LW, 96, 8192, bar=WB, flush=False)], "t4")]),  # fmt: skip
    ("fh1", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB)]), K(0, 0, "wa", [P(LW, 64, 8192, bar=WB, flush=False)], "t1"), K(0, 0, "n1", [P(LW, 96, 8192, bar=WB, flush=False)], "t1")]),  # fmt: skip
    ("fh3", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB)]), K(0, 0, "wa", [P(LW, 64, 8192, bar=WB, flush=False)], "t3"), K(0, 0, "n3", [P(LW, 96, 8192, bar=WB, flush=False)], "t3")]),  # fmt: skip
    ("xh", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB)]), K(0, 0, "wx", [P(LW, 64, 8192, bar=WB, flush=True)], "t5"), K(0, 0, "n5", [P(LW, 96, 8192, bar=WB, flush=False)], "t5")]),  # fmt: skip
    ("xhb3", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB, bset=3), P(DR, 16, 2048, bar=RB, bset=3), P(DR, 16, 2048, bar=RB, bset=3), P(DR, 16, 2048, bar=RB, bset=3)]), K(0, 0, "wx", [P(LW, 64, 8192, bar=WB, flush=True)], "t5"), K(0, 0, "n5", [P(LW, 96, 8192, bar=WB, flush=False)], "t5")]),  # fmt: skip
    ("xhb4", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4)]), K(0, 0, "wx", [P(LW, 64, 8192, bar=WB, flush=True)], "t5"), K(0, 0, "n5", [P(LW, 96, 8192, bar=WB, flush=False)], "t5")]),  # fmt: skip
    ("wh", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB), P(DR, 16, 2048, bar=RB)]), K(0, 0, "ww", [P(LW, 64, 8192, bar=WB, flush=True)], "tw"), K(0, 0, "nw", [P(LW, 96, 8192, bar=WB, flush=False)], "tw")]),  # fmt: skip
    ("whb3", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB, bset=3), P(DR, 16, 2048, bar=RB, bset=3), P(DR, 16, 2048, bar=RB, bset=3), P(DR, 16, 2048, bar=RB, bset=3)]), K(0, 0, "ww", [P(LW, 64, 8192, bar=WB, flush=True)], "tw"), K(0, 0, "nw", [P(LW, 96, 8192, bar=WB, flush=False)], "tw")]),  # fmt: skip
    ("whb4", [K(1, 0, "one", [P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4), P(DR, 16, 2048, bar=RB, bset=4)]), K(0, 0, "ww", [P(LW, 64, 8192, bar=WB, flush=True)], "tw"), K(0, 0, "nw", [P(LW, 96, 8192, bar=WB, flush=False)], "tw")]),  # fmt: skip
]


VX = {}  # logical core -> its virtual NoC x (filled in bench())
WRITERS = {"wa": [(2, 4)], "wx": [(7, 4)], "ww": [(0, 4)], "n1": [(6, 1)], "n3": [(8, 1)], "n4": [(7, 1)],
           "n5": [(10, 1)], "nw": [(2, 1)]}


def cores_of(gx, gy, which: str) -> list:
    allc = [(i % gx, i // gx) for i in range(gx * gy)]
    if which == "all":
        return allc
    if which in ("vl", "vr"):  # the cores left / right of the east DRAM column (virtual NoC x < 9 / > 9; VX, bench())
        return [c for c in allc if (VX[c] < 9) == (which == "vl")]
    if which.startswith("q"):  # the cores whose (x + y) mod 4 is one of the digits (30 cores a digit on 12 x 10)
        return [c for c in allc if str((c[0] + c[1]) % 4) in which[1:]]
    if which == "even":
        return allc[0::2]
    if which == "odd":
        return allc[1::2]
    if which in WRITERS:
        return WRITERS[which]
    assert which == "one", which
    return [(min(5, gx - 1), min(4, gy - 1))]


def arm_program(mesh, gx, gy, rec: int, dram, arm: int, slot: int):
    label, kerns = ARMS[arm]
    targets = cores_of(gx, gy, "all")
    dacc = ttnn.TensorAccessorArgs(dram).get_compile_time_args()
    daddr = dram.buffer_address()
    wshared = gx * gy * (RSTRIDE + WSTRIDE)

    def xy(c):
        v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        return v.x | (v.y << 8)

    t_all = [xy(c) for c in targets]
    t_of = {"all": t_all, "t1": [xy((6, 4))], "t3": [xy((8, 4))], "t4": [xy((7, 4))], "t5": [xy((10, 4))],
            "tw": [xy((2, 4))]}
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
        t_xy = t_of[to]
        readers = cores_of(gx, gy, which)
        assert not any((risc, c) in used for c in readers), (label, risc)
        used |= {(risc, c) for c in readers}
        rt = ttnn.RuntimeArgs()
        for x, y in readers:
            k = x + y * gx  # the core's index over the whole grid (its DRAM pages and its L1 targets)
            ph = []
            for kind, count, nbytes, bar, vc, stride, shared, posted in phases:
                assert nbytes <= DPAGE and (kind not in (LR, LW) or SRC_BYTES % nbytes == 0) and 1 <= stride < 256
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
def test_rbk2_bench(mesh_device):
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
    print(f"RESULT rbk2: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}",
          flush=True)  # fmt: skip
    for x in (res, dram):
        ttnn.deallocate(x)
