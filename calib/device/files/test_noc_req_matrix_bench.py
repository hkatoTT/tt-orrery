"""The NoC request path's bench matrix, part 1: the mechanism behind the request path a core's reads share
(test_l1_dram_first_bench.py: a core's remote-L1 read requests wait behind its own DRAM
read requests, and 36 DRAM reads stall their own issue). Factors: what limits a core's outstanding reads (their count
or their bytes: 64 B .. 8 KB reads, 9 .. 128 of them, all 120 cores or one core), reads behind writes (DRAM / L1
writes, then DRAM / L1 reads without a barrier), writes behind reads, and the NoC / RISC (RISCV_0 on NoC 0, RISCV_1 on
NoC 1, RISCV_1 on NoC 0, both RISCs on their own NoCs at once).
Every arm is one program (tests/kernels/noc_req_matrix_bench.cpp through ttnn.generic_op on every chip), run
NREQ_RUNS (3) times; each kernel runs up to 4 phases (kind, count, bytes, barrier after) and times every phase's issue
and barrier on the wall clock (the kernel's header). Prints "NREQ <arm>" lines (us a kernel: median over chips, runs
and cores; the whole, and per phase its issue and its barrier, from the end of the previous phase) and a RESULT line;
NREQ_JSON: every chip's records (gzip JSON: rows[arm].chips[chip] = [run, risc, x, y, t1 - t0, [t_issue - t0,
t_bar - t0 or -1] per phase]).
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_noc_req_matrix_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/noc_req_matrix_bench.cpp"
CB_SRC, CB_RING, CB_DRAM, CB_SINK = 0, 1, 2, 3
SRC_BYTES = 64 * 1024  # the L1 reads' source on every core (and the L1 writes' sink)
RING_BYTES = 32 * 1024  # the writes' source
DCB_BYTES = 296 * 1024  # the reads' landing (36 reads of 8 KB at most)
DPAGE = 8192  # the DRAM tensor's page (a row of 2,048 uint32)
RSTRIDE, WSTRIDE = 132, 40  # read / write pages a core
NREC = 32
M32 = 0xFFFFFFFF
MAGIC = 0xD3A3
CLK_MHZ = 1350.0
DR, LR, DW, LW = 0, 1, 2, 3
RB, WB = 1, 2


def P(kind, count, nbytes, bar=0):
    return (kind, count, nbytes, bar)


# (label, readers, [(risc, noc, [phases])]); readers "all" = 120 cores, "one" = logical (5, 4)
ARMS = [
    # A: what limits a core's outstanding DRAM reads (all cores, RISCV_0 / NoC 0)
    ("a_dr64x36", "all", [(0, 0, [P(DR, 36, 64)])]),
    ("a_dr64x128", "all", [(0, 0, [P(DR, 128, 64)])]),
    ("a_dr256x64", "all", [(0, 0, [P(DR, 64, 256)])]),
    ("a_dr2kx18", "all", [(0, 0, [P(DR, 18, 2048)])]),
    ("a_dr2kx27", "all", [(0, 0, [P(DR, 27, 2048)])]),
    ("a_dr2kx36", "all", [(0, 0, [P(DR, 36, 2048)])]),
    ("a_dr4kx18", "all", [(0, 0, [P(DR, 18, 4096)])]),
    ("a_dr8kx9", "all", [(0, 0, [P(DR, 9, 8192)])]),
    ("a_dr8kx18", "all", [(0, 0, [P(DR, 18, 8192)])]),
    # B: one core alone (the DRAM unloaded: its own limit and its own read speed)
    ("b_dr64x128", "one", [(0, 0, [P(DR, 128, 64)])]),
    ("b_dr2kx36", "one", [(0, 0, [P(DR, 36, 2048)])]),
    ("b_dr2kx64", "one", [(0, 0, [P(DR, 64, 2048)])]),
    ("b_dr8kx18", "one", [(0, 0, [P(DR, 18, 8192)])]),
    ("b_dr8kx36", "one", [(0, 0, [P(DR, 36, 8192)])]),
    ("b_lr64x128", "one", [(0, 0, [P(LR, 128, 64)])]),
    ("b_lr2kx36", "one", [(0, 0, [P(LR, 36, 2048)])]),
    # C: reads behind writes and writes behind reads (all cores, RISCV_0 / NoC 0)
    ("c_lr64x128", "all", [(0, 0, [P(LR, 128, 64)])]),
    ("c_dr2kx18_lr", "all", [(0, 0, [P(DR, 18, 2048), P(LR, 128, 64)])]),
    ("c_dw2kx16", "all", [(0, 0, [P(DW, 16, 2048)])]),
    ("c_dw_dr", "all", [(0, 0, [P(DW, 16, 2048), P(DR, 18, 2048)])]),
    ("c_dw_lr", "all", [(0, 0, [P(DW, 16, 2048), P(LR, 128, 64)])]),
    ("c_dwb_lr", "all", [(0, 0, [P(DW, 16, 2048, WB), P(LR, 128, 64)])]),
    ("c_lw256x32", "all", [(0, 0, [P(LW, 32, 256)])]),
    ("c_lw_lr", "all", [(0, 0, [P(LW, 32, 256), P(LR, 128, 64)])]),
    ("c_dr_dw", "all", [(0, 0, [P(DR, 18, 2048), P(DW, 16, 2048)])]),
    # D: the NoC and the RISC (all cores)
    ("d_n1_dr_lr", "all", [(1, 1, [P(DR, 18, 2048), P(LR, 128, 64)])]),
    ("d_r1n0_dr_lr", "all", [(1, 0, [P(DR, 18, 2048), P(LR, 128, 64)])]),
    ("d_split_dr0_lr1", "all", [(0, 0, [P(DR, 18, 2048)]), (1, 1, [P(LR, 128, 64)])]),
    ("d_split_lr0_dr1", "all", [(0, 0, [P(LR, 128, 64)]), (1, 1, [P(DR, 18, 2048)])]),
    ("d_both_dr2kx36", "all", [(0, 0, [P(DR, 36, 2048)]), (1, 1, [P(DR, 36, 2048)])]),
    ("d_n1_dr2kx36", "all", [(1, 1, [P(DR, 36, 2048)])]),
]


def cores_of(gx, gy, which: str) -> list:
    allc = [(i % gx, i // gx) for i in range(gx * gy)]
    if which == "all":
        return allc
    assert which == "one", which
    return [(min(5, gx - 1), min(4, gy - 1))]


def arm_program(mesh, gx, gy, rec: int, dram, arm: int, slot: int):
    label, rd, kerns = ARMS[arm]
    readers, targets = cores_of(gx, gy, rd), cores_of(gx, gy, "all")
    dacc = ttnn.TensorAccessorArgs(dram).get_compile_time_args()
    daddr = dram.buffer_address()

    def xy(c):
        v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        return v.x | (v.y << 8)

    t_xy = [xy(c) for c in targets]
    one = lambda c: ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))  # noqa: E731
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    fmt = lambda i, ps: [ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=ps)]  # noqa: E731
    cbs = [
        ttnn.CBDescriptor(total_size=SRC_BYTES, core_ranges=grid, format_descriptors=fmt(CB_SRC, 2048)),
        ttnn.CBDescriptor(total_size=RING_BYTES, core_ranges=grid, format_descriptors=fmt(CB_RING, 2048)),
        ttnn.CBDescriptor(total_size=DCB_BYTES, core_ranges=grid, format_descriptors=fmt(CB_DRAM, 2048)),
        ttnn.CBDescriptor(total_size=SRC_BYTES, core_ranges=grid, format_descriptors=fmt(CB_SINK, 2048)),
    ]
    kernels = []
    for risc, noc, phases in kerns:
        rt = ttnn.RuntimeArgs()
        for j, (x, y) in enumerate(readers):
            k = x + y * gx  # the core's index over the whole grid (its DRAM pages and its L1 targets)
            ph = []
            for kind, count, nbytes, bar in phases:
                assert nbytes <= DPAGE and (kind not in (LR, LW) or SRC_BYTES % nbytes == 0)
                assert count <= (RSTRIDE if kind == DR else WSTRIDE if kind == DW else 1 << 16)
                ph += [kind | (bar << 8), count, nbytes, 0]
            rt[x][y] = [rec, slot, k, len(t_xy), daddr, k * RSTRIDE, gx * gy * RSTRIDE + k * WSTRIDE, len(phases)] + \
                ph + t_xy  # fmt: skip
        dm = ttnn.DataMovementProcessor.RISCV_1 if risc else ttnn.DataMovementProcessor.RISCV_0
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL,
            core_ranges=ttnn.CoreRangeSet([one(c) for c in readers]),
            compile_time_args=[CB_SRC, CB_RING, CB_DRAM, CB_SINK, arm, risc, SRC_BYTES, DCB_BYTES] + dacc,
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=dm, noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0),
        ))  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs), readers


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_noc_req_matrix_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    assert gy >= 10, (gx, gy)
    runs = int(os.environ.get("NREQ_RUNS", "3"))
    labels = [a[0] for a in ARMS]
    arms = os.environ.get("NREQ_ARMS", ",".join(labels)).split(",")
    assert all(a in labels for a in arms) and runs <= 4 and len(ARMS) * 4 <= NREC * 4, (arms, runs)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    nrec = 4 * len(ARMS)
    spec = ttnn.ShardSpec(crs, [nrec, 32], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * nrec, 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    pages = gx * gy * (RSTRIDE + WSTRIDE) + 64
    dram = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, pages, DPAGE // 4]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                          mesh, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"NREQ order {','.join(arms)} runs {runs}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at "
          f"L1 {rec:#x}; DRAM {pages} pages of {DPAGE} B at {dram.buffer_address():#x}", flush=True)  # fmt: skip
    slots, info = {}, {}
    for arm in arms:
        a = labels.index(arm)
        for r in range(runs):
            slots[(arm, r)] = 4 * a + r
            prog, readers = arm_program(mesh, gx, gy, rec, dram, a, 4 * a + r)
            ttnn.generic_op([dram, res], prog)
        info[arm] = len(readers)
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, nrec, 32) for c in ttnn.get_device_tensors(res)]
    bad, store = 0, {"arms": arms, "runs": runs, "grid": [gx, gy], "clk_mhz": CLK_MHZ, "rows": []}
    med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
    for arm in arms:
        a = labels.index(arm)
        kerns = ARMS[a][2]
        per = {"arm": arm, "chips": []}
        whole = {k: [] for k in range(len(kerns))}
        phs = {k: [[[], []] for _ in kerns[k][2]] for k in range(len(kerns))}
        for t in chips:
            recs = []
            for r in range(runs):
                sl = slots[(arm, r)]
                for core in range(gx * gy):
                    for k, (risc, _noc, phases) in enumerate(kerns):
                        x = t[core, sl, 16 * risc:16 * risc + 16].tolist()
                        if x[0] != ((MAGIC << 16) | sl):
                            continue
                        rel = lambda v: ((v - x[2]) & M32) if v else -1  # noqa: E731
                        pp = [[rel(x[4 + 2 * i]), rel(x[5 + 2 * i])] for i in range(len(phases))]
                        recs.append([r, risc, core % gx, core // gx, (x[3] - x[2]) & M32, pp])
                        whole[k].append(((x[3] - x[2]) & M32) / CLK_MHZ)
                        prev = 0
                        for i, (ti, tb) in enumerate(pp):
                            phs[k][i][0].append((ti - prev) / CLK_MHZ)
                            if tb >= 0:
                                phs[k][i][1].append((tb - ti) / CLK_MHZ)
                            prev = tb if tb >= 0 else ti
            bad += len(recs) != runs * info[arm] * len(kerns)
            per["chips"].append(recs)
        store["rows"].append(per)
        for k, (risc, noc, phases) in enumerate(kerns):
            desc = " ".join(f"{'DR LR DW LW'.split()[kd]}{c}x{b}{'+b' if bar else ''}" for kd, c, b, bar in phases)
            cells = " | ".join(f"issue {med(p[0]):.3f}" + (f" bar {med(p[1]):.3f}" if p[1] else "") for p in phs[k])
            print(f"NREQ {arm:16s} r{risc}n{noc} {desc}: {info[arm]} cores; us whole {med(whole[k]):.3f} (max "
                  f"{max(whole[k]) if whole[k] else float('nan'):.3f}); {cells}", flush=True)  # fmt: skip
    path = os.environ.get("NREQ_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT noc_req_matrix: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}",
          flush=True)  # fmt: skip
    for x in (res, dram):
        ttnn.deallocate(x)
