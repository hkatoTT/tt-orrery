"""The NoC request path's bench matrix, part 2: the write side.
Part 1 (test_noc_req_matrix_bench.py) pinned the reads: one request path for DRAM and L1 reads and
the NIU's limit on a core's reads in flight (a count, ~24). This part asks the same of writes and atomics: what limits a
core's writes in flight (count or bytes, non-posted / posted; all 120 cores or one), whether writes and reads share
that count (writes then reads and reads then writes on one RISC without a barrier), how writes and reads of two RISCs
on one NoC meet (the same static VC 1, the other class (VC 3), the other NoC, the same bank or spread), atomics, L1
writes, and NoC 1 writes.
Every arm is one program (tests/kernels/noc_req_matrix2_bench.cpp through ttnn.generic_op on every chip), run
NREQ_RUNS (3) times; each kernel runs up to 4 phases (kind, count, bytes, barrier after, VC, page stride, shared
pages, posted) and times every phase's issue and barrier on the wall clock (the kernel's header). Prints "NREQ <arm>"
lines (us a kernel: median over chips, runs and cores; the whole, and per phase its issue and its barrier, from the
end of the previous phase) and a RESULT line; NREQ_JSON: every chip's records (gzip JSON: rows[arm].chips[chip] =
[run, kernel, x, y, t1 - t0, [t_issue - t0, t_bar - t0 or -1] per phase]).
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_noc_req_matrix2_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/noc_req_matrix2_bench.cpp"
CB_SRC, CB_RING, CB_DRAM, CB_SINK = 0, 1, 2, 3
SRC_BYTES = 64 * 1024  # the L1 reads' source on every core (and the L1 writes' / atomics' sink)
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


def P(kind, count, nbytes, bar=0, vc=None, stride=1, shared=False, posted=False, corebank=False):
    return (kind, count, nbytes, bar, -1 if vc is None else vc, stride, int(shared), int(posted) | 2 * int(corebank))


def K(risc, noc, cores, phases):
    return (risc, noc, cores, phases)


# (label, [(risc, noc, cores, [phases])]); cores "all" = 120 cores, "one" = logical (5, 4), "even" / "odd" by index
ARMS = [
    # A: what limits a core's writes in flight (all cores, RISCV_0 / NoC 0, non-posted)
    ("a_dw64x36", [K(0, 0, "all", [P(DW, 36, 64)])]),
    ("a_dw64x128", [K(0, 0, "all", [P(DW, 128, 64)])]),
    ("a_dw256x64", [K(0, 0, "all", [P(DW, 64, 256)])]),
    ("a_dw2kx8", [K(0, 0, "all", [P(DW, 8, 2048)])]),
    ("a_dw2kx16", [K(0, 0, "all", [P(DW, 16, 2048)])]),
    ("a_dw2kx27", [K(0, 0, "all", [P(DW, 27, 2048)])]),
    ("a_dw2kx40", [K(0, 0, "all", [P(DW, 40, 2048)])]),
    ("a_dw8kx4", [K(0, 0, "all", [P(DW, 4, 8192)])]),
    ("a_dw8kx9", [K(0, 0, "all", [P(DW, 9, 8192)])]),
    ("a_dw8kx18", [K(0, 0, "all", [P(DW, 18, 8192)])]),
    ("a_lw2kx16", [K(0, 0, "all", [P(LW, 16, 2048)])]),
    ("a_lw64x128", [K(0, 0, "all", [P(LW, 128, 64)])]),
    # B: one core alone (an unloaded NoC and DRAM: its own limits)
    ("b_dw64x128", [K(0, 0, "one", [P(DW, 128, 64)])]),
    ("b_dw2kx40", [K(0, 0, "one", [P(DW, 40, 2048)])]),
    ("b_dw8kx36", [K(0, 0, "one", [P(DW, 36, 8192)])]),
    ("b_dwp64x128", [K(0, 0, "one", [P(DW, 128, 64, posted=True)])]),
    ("b_at128", [K(0, 0, "one", [P(AT, 128, 4)])]),
    # P: posted writes (all cores)
    ("p_dwp2kx16", [K(0, 0, "all", [P(DW, 16, 2048, posted=True)])]),
    ("p_dwp64x128", [K(0, 0, "all", [P(DW, 128, 64, posted=True)])]),
    # T: atomics (all cores, increments of words in other cores' L1)
    ("t_at32", [K(0, 0, "all", [P(AT, 32, 4)])]),
    ("t_at128", [K(0, 0, "all", [P(AT, 128, 4)])]),
    ("t_dw_at", [K(0, 0, "all", [P(DW, 16, 2048), P(AT, 32, 4)])]),
    # S: one RISC, reads and writes in sequence without a barrier (do they share the count?)
    ("s_dr_dw64", [K(0, 0, "all", [P(DR, 18, 2048), P(DW, 32, 64)])]),
    ("s_dw64_dr", [K(0, 0, "all", [P(DW, 32, 64), P(DR, 27, 2048)])]),
    ("s_dwp64_dr", [K(0, 0, "all", [P(DW, 32, 64, posted=True), P(DR, 27, 2048)])]),
    ("s1_dr_dw64", [K(0, 0, "one", [P(DR, 36, 8192), P(DW, 32, 64)])]),
    ("s1_dw64_dr", [K(0, 0, "one", [P(DW, 64, 64), P(DR, 36, 2048)])]),
    ("s_alt2kx16", [K(0, 0, "all", [P(RW, 16, 2048)])]),
    # M: two RISCs at once (all cores): reads on RISCV_0 / NoC 0 and writes on RISCV_1
    ("m_ref_dr36", [K(0, 0, "all", [P(DR, 36, 2048)])]),
    ("m_ref_dw16", [K(1, 0, "all", [P(DW, 16, 2048)])]),
    ("m_dr_dw", [K(0, 0, "all", [P(DR, 36, 2048)]), K(1, 0, "all", [P(DW, 16, 2048)])]),
    ("m_dr_dwv3", [K(0, 0, "all", [P(DR, 36, 2048)]), K(1, 0, "all", [P(DW, 16, 2048, vc=3)])]),
    ("m_drv3_dw", [K(0, 0, "all", [P(DR, 36, 2048, vc=3)]), K(1, 0, "all", [P(DW, 16, 2048)])]),
    ("m_dr_dwn1", [K(0, 0, "all", [P(DR, 36, 2048)]), K(1, 1, "all", [P(DW, 16, 2048)])]),
    ("m_lr_dw", [K(0, 0, "all", [P(LR, 128, 64)]), K(1, 0, "all", [P(DW, 16, 2048)])]),
    ("m_dr_lw", [K(0, 0, "all", [P(DR, 36, 2048)]), K(1, 0, "all", [P(LW, 16, 2048)])]),
    ("m_dr_at", [K(0, 0, "all", [P(DR, 36, 2048)]), K(1, 0, "all", [P(AT, 64, 4)])]),
    # K: one bank (shared pages, stride 8: every core's transactions on bank 0; own8: each core on one bank, the cores
    # spread over the banks) and readers / writers of bank 0
    ("k_dw_b0", [K(0, 0, "all", [P(DW, 16, 2048, stride=8, shared=True)])]),
    ("k_dw_own8", [K(0, 0, "all", [P(DW, 16, 2048, stride=8, corebank=True)])]),
    ("k_dr_b0", [K(0, 0, "all", [P(DR, 16, 2048, stride=8, shared=True)])]),
    ("k_rw_b0", [K(0, 0, "even", [P(DR, 36, 2048, stride=8, shared=True)]),
                 K(0, 0, "odd", [P(DW, 16, 2048, stride=8, shared=True)])]),
    ("k_rw_b0v3", [K(0, 0, "even", [P(DR, 36, 2048, stride=8, shared=True)]),
                   K(0, 0, "odd", [P(DW, 16, 2048, vc=3, stride=8, shared=True)])]),
    ("k_rw_b0n1", [K(0, 0, "even", [P(DR, 36, 2048, stride=8, shared=True)]),
                   K(1, 1, "odd", [P(DW, 16, 2048, stride=8, shared=True)])]),
    # N: NoC 1 writes
    ("n_dw2kx16", [K(1, 1, "all", [P(DW, 16, 2048)])]),
    ("n_dw8kx9", [K(1, 1, "all", [P(DW, 9, 8192)])]),
    ("n_both_dw2kx16", [K(0, 0, "all", [P(DW, 16, 2048)]), K(1, 1, "all", [P(DW, 16, 2048)])]),
]


def cores_of(gx, gy, which: str) -> list:
    allc = [(i % gx, i // gx) for i in range(gx * gy)]
    if which == "all":
        return allc
    if which == "even":
        return allc[0::2]
    if which == "odd":
        return allc[1::2]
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
    kernels, used = [], set()
    for kidx, (risc, noc, which, phases) in enumerate(kerns):
        readers = cores_of(gx, gy, which)
        assert not any((risc, c) in used for c in readers), (label, risc)
        used |= {(risc, c) for c in readers}
        rt = ttnn.RuntimeArgs()
        for x, y in readers:
            k = x + y * gx  # the core's index over the whole grid (its DRAM pages and its L1 targets)
            ph = []
            for kind, count, nbytes, bar, vc, stride, shared, posted in phases:
                assert nbytes <= DPAGE and (kind not in (LR, LW) or SRC_BYTES % nbytes == 0) and 1 <= stride < 256
                ph += [kind | (bar << 8), count, nbytes, (vc + 1) | (stride << 8) | (shared << 16) | (posted << 17)]  # posted: | corebank << 1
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
def test_noc_req_matrix2_bench(mesh_device):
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
        for k, (risc, noc, which, phases) in enumerate(kerns):
            desc = " ".join(f"{'DR LR DW LW AT RW'.split()[kd]}{c}x{b}{'+b' if bar else ''}{f'v{vc}' if vc >= 0 else ''}"
                            f"{f's{st}' if st > 1 else ''}{'S' if sh else ''}{'p' if po else ''}"
                            for kd, c, b, bar, vc, st, sh, po in phases)  # fmt: skip
            cells = " | ".join(f"issue {med(p[0]):.3f}" + (f" bar {med(p[1]):.3f}" if p[1] else "") for p in phs[k])
            print(f"NREQ {arm:16s} k{k} r{risc}n{noc} {which} {desc}: {info[arm][k]} cores; us whole "
                  f"{med(whole[k]):.3f} (max {max(whole[k]) if whole[k] else float('nan'):.3f}); {cells}",
                  flush=True)  # fmt: skip
    path = os.environ.get("NREQ_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT noc_req_matrix2: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}",
          flush=True)  # fmt: skip
    for x in (res, dram):
        ttnn.deallocate(x)
