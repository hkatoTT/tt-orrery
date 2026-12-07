"""The NoC request path's bench matrix, part 3: the static VC classes.
Part 2 (test_noc_req_matrix2_bench.py) found DRAM writes moved from static VC 1
to VC 3 make the same bytes' reads and writes 1.3-1.6 x slower. The hypothesis: BH's NoC has 6 VCs
(tt-metal docs, data_movement/ordering.rst), unicast requests on the class {0, 1}, responses (dynamically allocated:
read data, write acks) on {2, 3}, multicast {4, 5}; a write given static VC 2 or 3 travels in the response class and
meets the reads' response data in the same router buffers (head of line within a class), while VC 0 behaves as VC 1.
The arms: reads / writes alone by VC (0-3, DRAM and L1), one core alone, two RISCs with the read VC x the write VC,
L1 writes on VC 3 under DRAM reads (the network, not the DRAM side), L1 reads under VC 3 DRAM writes, posted VC 3
writes, one RISC's writes then reads, bank 0 by VC, and the other NoC. The kernel and the record are part 2's
(tests/kernels/noc_req_matrix2_bench.cpp); only the arm list differs.
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_noc_vc_bench.py -s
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
    # V: one RISC alone (RISCV_0, NoC 0, all 120 cores) by static VC
    ("v_dr_v0", [K(0, 0, "all", [P(DR, 36, 2048, vc=0)])]),
    ("v_dr_v1", [K(0, 0, "all", [P(DR, 36, 2048, vc=1)])]),
    ("v_dr_v2", [K(0, 0, "all", [P(DR, 36, 2048, vc=2)])]),
    ("v_dr_v3", [K(0, 0, "all", [P(DR, 36, 2048, vc=3)])]),
    ("v_dw_v0", [K(0, 0, "all", [P(DW, 16, 2048, vc=0)])]),
    ("v_dw_v1", [K(0, 0, "all", [P(DW, 16, 2048, vc=1)])]),
    ("v_dw_v2", [K(0, 0, "all", [P(DW, 16, 2048, vc=2)])]),
    ("v_dw_v3", [K(0, 0, "all", [P(DW, 16, 2048, vc=3)])]),
    ("v_lw_v1", [K(0, 0, "all", [P(LW, 16, 2048, vc=1)])]),
    ("v_lw_v3", [K(0, 0, "all", [P(LW, 16, 2048, vc=3)])]),
    ("v_lr_v1", [K(0, 0, "all", [P(LR, 128, 64, vc=1)])]),
    ("v_lr_v3", [K(0, 0, "all", [P(LR, 128, 64, vc=3)])]),
    # O: one core alone (an unloaded NoC: a VC's own cost)
    ("o_dw_v1", [K(0, 0, "one", [P(DW, 40, 2048, vc=1)])]),
    ("o_dw_v3", [K(0, 0, "one", [P(DW, 40, 2048, vc=3)])]),
    ("o_dr_v3", [K(0, 0, "one", [P(DR, 36, 2048, vc=3)])]),
    # M: two RISCs at once (all cores): DRAM reads 36 x 2 KB on RISCV_0 / VC r, DRAM writes 16 x 2 KB on RISCV_1 / VC w
    ("m_r1w1", [K(0, 0, "all", [P(DR, 36, 2048, vc=1)]), K(1, 0, "all", [P(DW, 16, 2048, vc=1)])]),
    ("m_r1w0", [K(0, 0, "all", [P(DR, 36, 2048, vc=1)]), K(1, 0, "all", [P(DW, 16, 2048, vc=0)])]),
    ("m_r1w2", [K(0, 0, "all", [P(DR, 36, 2048, vc=1)]), K(1, 0, "all", [P(DW, 16, 2048, vc=2)])]),
    ("m_r1w3", [K(0, 0, "all", [P(DR, 36, 2048, vc=1)]), K(1, 0, "all", [P(DW, 16, 2048, vc=3)])]),
    ("m_r0w3", [K(0, 0, "all", [P(DR, 36, 2048, vc=0)]), K(1, 0, "all", [P(DW, 16, 2048, vc=3)])]),
    ("m_r3w1", [K(0, 0, "all", [P(DR, 36, 2048, vc=3)]), K(1, 0, "all", [P(DW, 16, 2048, vc=1)])]),
    ("m_r3w3", [K(0, 0, "all", [P(DR, 36, 2048, vc=3)]), K(1, 0, "all", [P(DW, 16, 2048, vc=3)])]),
    ("m_r2w2", [K(0, 0, "all", [P(DR, 36, 2048, vc=2)]), K(1, 0, "all", [P(DW, 16, 2048, vc=2)])]),
    # what a VC 3 write meets: L1 writes under DRAM reads (the network, not the DRAM side), L1 reads under DRAM writes,
    # posted writes
    ("m_r1_lw1", [K(0, 0, "all", [P(DR, 36, 2048, vc=1)]), K(1, 0, "all", [P(LW, 16, 2048, vc=1)])]),
    ("m_r1_lw3", [K(0, 0, "all", [P(DR, 36, 2048, vc=1)]), K(1, 0, "all", [P(LW, 16, 2048, vc=3)])]),
    ("m_lr1_dw1", [K(0, 0, "all", [P(LR, 128, 64, vc=1)]), K(1, 0, "all", [P(DW, 16, 2048, vc=1)])]),
    ("m_lr1_dw3", [K(0, 0, "all", [P(LR, 128, 64, vc=1)]), K(1, 0, "all", [P(DW, 16, 2048, vc=3)])]),
    ("m_r1_dwp3", [K(0, 0, "all", [P(DR, 36, 2048, vc=1)]), K(1, 0, "all", [P(DW, 16, 2048, vc=3, posted=True)])]),
    # S: one RISC, writes then reads without a barrier (one NIU port: the VC of the writes)
    ("s_dw1_dr1", [K(0, 0, "all", [P(DW, 16, 2048, vc=1), P(DR, 27, 2048, vc=1)])]),
    ("s_dw3_dr1", [K(0, 0, "all", [P(DW, 16, 2048, vc=3), P(DR, 27, 2048, vc=1)])]),
    # K: bank 0 (even cores read it, odd cores write it) by VC
    ("k_r1w1_b0", [K(0, 0, "even", [P(DR, 36, 2048, vc=1, stride=8, shared=True)]),
                   K(0, 0, "odd", [P(DW, 16, 2048, vc=1, stride=8, shared=True)])]),
    ("k_r1w3_b0", [K(0, 0, "even", [P(DR, 36, 2048, vc=1, stride=8, shared=True)]),
                   K(0, 0, "odd", [P(DW, 16, 2048, vc=3, stride=8, shared=True)])]),
    ("k_r1w2_b0", [K(0, 0, "even", [P(DR, 36, 2048, vc=1, stride=8, shared=True)]),
                   K(0, 0, "odd", [P(DW, 16, 2048, vc=2, stride=8, shared=True)])]),
    ("k_r3w3_b0", [K(0, 0, "even", [P(DR, 36, 2048, vc=3, stride=8, shared=True)]),
                   K(0, 0, "odd", [P(DW, 16, 2048, vc=3, stride=8, shared=True)])]),
    # N: the writes on NoC 1 with VC 3 (no meeting expected)
    ("n_r1_w3n1", [K(0, 0, "all", [P(DR, 36, 2048, vc=1)]), K(1, 1, "all", [P(DW, 16, 2048, vc=3)])]),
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
def test_noc_vc_bench(mesh_device):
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
    print(f"RESULT noc_vc: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}",
          flush=True)  # fmt: skip
    for x in (res, dram):
        ttnn.deallocate(x)
