"""rawr: does a core's read of pages another core has just written wait for those writes? The ring reduce-scatter's
worker reads each intermediate chunk right after the fabric's receiver wrote it (the last packet's fused increment,
after a flush): on the device its 16 reads take 1,475 cycles to issue (849 when it reads long-written data, w8) and 850
to land (630); test_rwov_bench.py showed the core's own NoC 0 writes do not slow its NoC 1 reads. Here one writer core
(logical (0, 4), RISCV_0 / NoC 0) and one
reader core (logical (5, 4), RISCV_1 / NoC 1) in the ring's rhythm: the writer writes chunk c + 1 while the reader
reads chunk c (kernels/rawr_bench.cpp): 16 x 2 KB DRAM pages (or the L1 of 16 cores), the writer's wait before its
increment none / a flush / a write barrier (acks); the reader reads the pages just written (fresh), a set nobody writes
(old) or the pages written two chunks before. 4 chunks a run (the first: start-up), 3 runs an arm.
The record is matrix3's (tools/orrery_nreq2.py reads it): the reader's per chunk issue (from the writer's increment's
arrival) and barrier; the writer's per chunk writes (from its previous increment, its wait for the reader included) and
its wait + increment.
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_rawr_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/rawr_bench.cpp"
CB_SINK, CB_LAND, CB_SRC = 0, 1, 2
SINK_BYTES, LAND_BYTES, SRC_BYTES = 64 * 1024, 64 * 1024, 32 * 1024
PAGE = 2048  # the DRAM tensor's page
NREC = 32
M32 = 0xFFFFFFFF
MAGIC = 0xD3A4
CLK_MHZ = 1350.0
WRITER, READER = (0, 4), (5, 4)
CHUNKS = 4
DR, LR, DW, LW = 0, 1, 2, 3  # (only for the record's print and orrery_nreq2's arms parser)
RB, WB = 1, 2


def P(kind, count, nbytes, bar=0, **kw):
    return (kind, count, nbytes, bar)


def K(risc, noc, cores, phases, to=None):
    return (risc, noc, cores, phases)


# (label, n written, n read, bytes, writer wait (0 none, 1 flush, 2 acks), reader mode (0 fresh, 1 old, 2 two back),
#  L1 (0 DRAM, 1 the L1 of 16 cores)); the ARMS list below is the same arms in matrix3's form (orrery_nreq2.py)
SPECS = [
    ("nowr", 0, 16, 2048, 1, 1, 0),
    ("d_f0", 16, 16, 2048, 0, 0, 0),
    ("d_f1", 16, 16, 2048, 1, 0, 0),
    ("d_f2", 16, 16, 2048, 2, 0, 0),
    ("d_o1", 16, 16, 2048, 1, 1, 0),
    ("d_p1", 16, 16, 2048, 1, 2, 0),
    ("d_f1_1k", 16, 16, 1024, 1, 0, 0),
    ("d_o1_1k", 16, 16, 1024, 1, 1, 0),
    ("l_f1", 16, 16, 2048, 1, 0, 1),
    ("l_o1", 16, 16, 2048, 1, 1, 1),
    ("l_f2", 16, 16, 2048, 2, 0, 1),
]
ARMS = [
    ("nowr", [K(0, 0, "w", [P(DW, 0, 2048, WB)] * 4), K(1, 1, "r", [P(DR, 16, 2048, RB)] * 4)]),
    ("d_f0", [K(0, 0, "w", [P(DW, 16, 2048, WB)] * 4), K(1, 1, "r", [P(DR, 16, 2048, RB)] * 4)]),
    ("d_f1", [K(0, 0, "w", [P(DW, 16, 2048, WB)] * 4), K(1, 1, "r", [P(DR, 16, 2048, RB)] * 4)]),
    ("d_f2", [K(0, 0, "w", [P(DW, 16, 2048, WB)] * 4), K(1, 1, "r", [P(DR, 16, 2048, RB)] * 4)]),
    ("d_o1", [K(0, 0, "w", [P(DW, 16, 2048, WB)] * 4), K(1, 1, "r", [P(DR, 16, 2048, RB)] * 4)]),
    ("d_p1", [K(0, 0, "w", [P(DW, 16, 2048, WB)] * 4), K(1, 1, "r", [P(DR, 16, 2048, RB)] * 4)]),
    ("d_f1_1k", [K(0, 0, "w", [P(DW, 16, 1024, WB)] * 4), K(1, 1, "r", [P(DR, 16, 1024, RB)] * 4)]),
    ("d_o1_1k", [K(0, 0, "w", [P(DW, 16, 1024, WB)] * 4), K(1, 1, "r", [P(DR, 16, 1024, RB)] * 4)]),
    ("l_f1", [K(0, 0, "w", [P(LW, 16, 2048, WB)] * 4), K(1, 1, "r", [P(LR, 16, 2048, RB)] * 4)]),
    ("l_o1", [K(0, 0, "w", [P(LW, 16, 2048, WB)] * 4), K(1, 1, "r", [P(LR, 16, 2048, RB)] * 4)]),
    ("l_f2", [K(0, 0, "w", [P(LW, 16, 2048, WB)] * 4), K(1, 1, "r", [P(LR, 16, 2048, RB)] * 4)]),
]
assert [a[0] for a in ARMS] == [s[0] for s in SPECS]


def arm_program(mesh, gx, gy, rec: int, dram, arm: int, slot: int):
    label, nw, nr, nbytes, wwait, mode, l1 = SPECS[arm]
    dacc = ttnn.TensorAccessorArgs(dram).get_compile_time_args()

    def xy(c):
        v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        return v.x | (v.y << 8)

    targets = [(x, 8) for x in range(gx)] + [(x, 9) for x in range(16 - gx)]  # the 16 L1 cores (rows 8 / 9)
    t_xy = [xy(c) for c in targets]
    one = lambda c: ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))])  # noqa: E731
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    fmt = lambda i, ps: [ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=ps)]  # noqa: E731
    cbs = [
        ttnn.CBDescriptor(total_size=SINK_BYTES, core_ranges=grid, format_descriptors=fmt(CB_SINK, 2048)),
        ttnn.CBDescriptor(total_size=LAND_BYTES, core_ranges=grid, format_descriptors=fmt(CB_LAND, 2048)),
        ttnn.CBDescriptor(total_size=SRC_BYTES, core_ranges=grid, format_descriptors=fmt(CB_SRC, 2048)),
    ]
    pbase = 256 * arm  # (this arm's pages: 4 chunks x 16; the old set at 64 + 256 arm, nobody writes it)
    kernels = []
    for kidx, (role, core, partner, n) in enumerate(((0, WRITER, READER, nw), (1, READER, WRITER, nr))):
        rt = ttnn.RuntimeArgs()
        rt[core[0]][core[1]] = [rec, slot, dram.buffer_address(), CHUNKS, n, nbytes, mode, wwait, l1, xy(partner),
                                pbase, pbase + 8 if l1 else pbase + 64] + t_xy  # fmt: skip  (L1: the old slots 8 / 24 past the fresh ones)
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL,
            core_ranges=one(core),
            compile_time_args=[role, CB_SINK, CB_LAND, CB_SRC, arm, role, SINK_BYTES, LAND_BYTES, kidx] + dacc,
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1 if role else
                                                     ttnn.DataMovementProcessor.RISCV_0,
                                                     noc=ttnn.NOC.NOC_1 if role else ttnn.NOC.NOC_0),
        ))  # fmt: skip
    sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=grid, initial_value=0)]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_rawr_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    assert gy >= 10 and gx >= 12, (gx, gy)
    runs = int(os.environ.get("NREQ_RUNS", "3"))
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
    pages = 256 * len(ARMS) + 256
    dram = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, pages, PAGE // 4]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                          mesh, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"NREQ order {','.join(arms)} runs {runs}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at "
          f"L1 {rec:#x}; DRAM {pages} pages of {PAGE} B at {dram.buffer_address():#x}", flush=True)  # fmt: skip
    slots = {}
    for arm in arms:
        a = labels.index(arm)
        for r in range(runs):
            slots[(arm, r)] = 4 * a + r
            ttnn.generic_op([dram, res], arm_program(mesh, gx, gy, rec, dram, a, 4 * a + r))
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, nrec, 32) for c in ttnn.get_device_tensors(res)]
    bad, store = 0, {"arms": arms, "runs": runs, "grid": [gx, gy], "clk_mhz": CLK_MHZ, "rows": []}
    med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
    for arm in arms:
        a = labels.index(arm)
        kerns = ARMS[a][1]
        per = {"arm": arm, "chips": []}
        phs = {k: [[[], []] for _ in range(CHUNKS)] for k in range(2)}
        whole = {0: [], 1: []}
        for t in chips:
            recs = []
            for r in range(runs):
                sl = slots[(arm, r)]
                for core in (WRITER, READER):
                    ci = core[0] + core[1] * gx
                    for risc in (0, 1):
                        x = t[ci, sl, 16 * risc:16 * risc + 16].tolist()
                        if x[0] != ((MAGIC << 16) | sl) or not 0 <= x[14] < 2 or kerns[x[14]][0] != risc:
                            continue
                        k = x[14]
                        rel = lambda v: ((v - x[2]) & M32) if v else -1  # noqa: E731
                        pp = [[rel(x[4 + 2 * i]), rel(x[5 + 2 * i])] for i in range(x[1])]
                        recs.append([r, k, core[0], core[1], (x[3] - x[2]) & M32, pp])
                        whole[k].append(((x[3] - x[2]) & M32) / CLK_MHZ)
                        prev = 0
                        for i, (ti, tb) in enumerate(pp):
                            phs[k][i][0].append((ti - prev) / CLK_MHZ)
                            if tb >= 0:
                                phs[k][i][1].append((tb - ti) / CLK_MHZ)
                            prev = tb if tb >= 0 else ti
            bad += len(recs) != runs * 2
            per["chips"].append(recs)
        store["rows"].append(per)
        for k in range(2):
            cells = " | ".join(f"issue {med(p[0]):.3f} bar {med(p[1]):.3f}" for p in phs[k])
            print(f"NREQ {arm:10s} k{k} {'writer' if k == 0 else 'reader'}: us whole {med(whole[k]):.3f}; {cells}",
                  flush=True)  # fmt: skip
    path = os.environ.get("NREQ_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT rawr: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}", flush=True)
    for x in (res, dram):
        ttnn.deallocate(x)
