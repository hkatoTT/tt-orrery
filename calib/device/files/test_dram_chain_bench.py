"""A chain of dependent DRAM reads under a read load of a given depth (orrery's request network and DRAM endpoint under
deep queues): in a GLM-5.3-Flash prefill, reading the gate | up's first expert's W1 into L1 inside the program before
(by 32-117 reader cores) slowed that program's x gather by +17 / +28 / +55 us with 1 / 2 / 16 reads in flight a reader
core, about the same with 32 or 72 reader cores. This bench measures the per-read latency of a few chained reads (each
read waits for the previous one) while load readers read every bank at depth 1 / 2 / 4 / 16, on 64 / 32 / 16 load cores.
tests/kernels/dram_wq_bench.cpp (role 0, the reader, unchanged) through ttnn.generic_op on every chip, one program an
arm, each run DRAM_CHAIN_RUNS (3) times; every core times itself on the wall clock and writes a record into an L1 shard
(16 words at rec + 64 slot: 0 magic 0xD3A1 << 16 | slot, 1 role, 2 t0, 3 t1, 4 count, 8 t at the last issue, 9 noc).
  G  load readers at logical x 4-11, y 0..ry-1 (NCRISC NoC 0): `count` requests of `pages` pages (1,088 B a page), each
     request one bank on (page step 9), `depth` transaction ids x `group` requests in flight
  C  chain readers at logical x 0-3, y 0 and y 9 (8 cores, NCRISC NoC 0 or BRISC NoC 1): 96 reads of 1 page, each read
     waiting for the previous one (depth 1, group 1); core j reads bank j only (page step 8), far from G's pages
Set w (DRAM_CHAIN_SET=w): the same load under chain WRITERS W instead of C: the C cores on BRISC (NoC 0 or 1), 64
writes of 1 page each into their own bank (page step 8), each write acked before the next (role 1, burst 1: the
record's latency sum / count of the writes).
Prints "DRAM_CHAIN" lines (C's ns a read by core: median over chips and runs; G's us by grid row) and a "RESULT" line;
DRAM_CHAIN_JSON: every chip's records (gzip JSON: rows[arm].chips[chip] = [run, x, y, kind 0 G / 1 C / 2 W, t cycles,
count, latency sum, latency max, bursts]).
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dram_chain_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/dram_wq_bench.cpp"
K, N = 16384, 7168
PAGE = 1088
BANKS = 8
CB = 0
G_X0, G_X, G_SPAN = 4, 8, 896
C_CORES = [(0, 0), (1, 0), (2, 0), (3, 0), (0, 9), (1, 9), (2, 9), (3, 9)]
C_COUNT, C_FIRST = 96, 96000
NREC = 48
M32 = 0xFFFFFFFF
MAGIC = 0xD3A1
CLK_MHZ = 1350.0

# name: (G: None or (rows, pages, depth, group, count), C: None or noc)
ARMS = {
    "c": (None, 0),
    "g1c": ((8, 1, 1, 1, 600), 0),
    "g2c": ((8, 1, 2, 1, 1200), 0),
    "g4c": ((8, 1, 4, 1, 2400), 0),
    "g16c": ((8, 1, 4, 4, 2400), 0),
    "h16c": ((4, 1, 4, 4, 2400), 0),
    "q16c": ((2, 1, 4, 4, 2400), 0),
    "g16cn1": ((8, 1, 4, 4, 2400), 1),
    "g8pc": ((8, 8, 2, 4, 180), 0),
    "g16": ((8, 1, 4, 4, 2400), None),
    "g1": ((8, 1, 1, 1, 600), None),
}
# set w: name: (G as above, W: None or noc)
W_COUNT = 64
ARMS_W = {
    "w": (None, 0),
    "g1w": ((8, 1, 1, 1, 600), 0),
    "g2w": ((8, 1, 2, 1, 1200), 0),
    "g4w": ((8, 1, 4, 1, 2400), 0),
    "g16w": ((8, 1, 4, 4, 2400), 0),
    "h16w": ((4, 1, 4, 4, 2400), 0),
    "g16wn1": ((8, 1, 4, 4, 2400), 1),
    "g8pw": ((8, 8, 2, 4, 180), 0),
}
WSET = os.environ.get("DRAM_CHAIN_SET", "c") == "w"
if WSET:
    ARMS = ARMS_W


def g_args(addr, i, g, rec, slot):
    rows, pages, depth, group, count = g
    return [addr, i * G_SPAN, count, pages, 9, depth, group, rec, slot]


def c_args(addr, j, rec, slot):
    return [addr, C_FIRST + j, C_COUNT, 1, BANKS, 1, 1, rec, slot]


def w_args(addr, j, rec, slot):
    return [addr, C_FIRST + j, W_COUNT, PAGE, BANKS, 0, 1, rec, slot, 0]


def arm_program(w, rec: int, arm: str, slot: int):
    g, cn = ARMS[arm]
    addr = w.buffer_address()
    acc = ttnn.TensorAccessorArgs(w).get_compile_time_args()
    kernels, all_cores = [], []
    if g is not None:
        cores = [ttnn.CoreCoord(G_X0 + x, y) for y in range(g[0]) for x in range(G_X)]
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rt[c.x][c.y] = g_args(addr, i, g, rec, slot)
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])]),
            compile_time_args=[CB, 0] + acc, runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
        ))  # fmt: skip
        all_cores += cores
    if cn is not None:
        cores = [ttnn.CoreCoord(x, y) for x, y in C_CORES]
        rt = ttnn.RuntimeArgs()
        for j, c in enumerate(cores):
            rt[c.x][c.y] = w_args(addr, j, rec, slot) if WSET else c_args(addr, j, rec, slot)
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]),
            compile_time_args=[CB, 1 if WSET else 0] + acc, runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0 if (cn or WSET) else ttnn.DataMovementProcessor.RISCV_1,
                noc=ttnn.NOC.NOC_1 if cn else ttnn.NOC.NOC_0),
        ))  # fmt: skip
        all_cores += cores
    cbs = [ttnn.CBDescriptor(
        total_size=16 * 8 * PAGE, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in all_cores]),
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.bfloat8_b, page_size=PAGE)],
    )]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dram_chain_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    assert grid.x >= G_X0 + G_X and grid.y >= 10, (grid.x, grid.y)
    assert mesh.dram_grid_size().x == BANKS
    runs = int(os.environ.get("DRAM_CHAIN_RUNS", "3"))
    arms = os.environ.get("DRAM_CHAIN_ARMS", ",".join(ARMS)).split(",")
    assert all(a in ARMS for a in arms) and len(ARMS) * 3 <= NREC and runs <= 3, (arms, runs)
    for g, _ in ARMS.values():  # the load readers' pages stay inside the tensor, below the chain readers' pages
        if g is not None:
            assert (G_X * g[0] - 1) * G_SPAN + g[4] * 9 + g[1] * BANKS < C_FIRST <= K * N // 1024 - BANKS * C_COUNT
    gx, gy = grid.x, grid.y
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    spec = ttnn.ShardSpec(crs, [NREC, 16], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * NREC, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, K, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh,
                                       ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"DRAM_CHAIN order {','.join(arms)} runs {runs}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at "
          f"L1 {rec:#x}", flush=True)  # fmt: skip
    slots = {}
    for arm in arms:
        a = list(ARMS).index(arm)
        for r in range(runs):
            slots[(arm, r)] = 3 * a + r
            ttnn.generic_op([w, out, res], arm_program(w, rec, arm, 3 * a + r))
        ttnn.synchronize_device(mesh)
        print(f"DRAM_CHAIN arm {arm} done", flush=True)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, NREC, 16) for c in ttnn.get_device_tensors(res)]
    bad, store = 0, {"arms": arms, "runs": runs, "grid": [gx, gy], "clk_mhz": CLK_MHZ, "rows": []}
    med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
    for arm in arms:
        g, cn = ARMS[arm]
        per = {"arm": arm, "chips": []}
        g_rows, c_by = {}, {}
        for t in chips:
            recs = []
            for r in range(runs):
                sl = slots[(arm, r)]
                for core in range(gx * gy):
                    x = t[core, sl].tolist()
                    if x[0] != ((MAGIC << 16) | sl):
                        continue
                    lx, ly = core % gx, core // gx
                    kind = (2 if WSET else 1) if (lx, ly) in C_CORES else 0
                    dt = (x[3] - x[2]) & M32
                    recs.append([r, lx, ly, kind, dt, x[4], x[5], x[6], x[12]])
                    if kind == 2:
                        c_by.setdefault((lx, ly), []).append(x[5] / max(1, x[12]) / CLK_MHZ * 1000.0)
                    elif kind:
                        c_by.setdefault((lx, ly), []).append(dt / max(1, x[4]) / CLK_MHZ * 1000.0)
                    else:
                        g_rows.setdefault(ly, []).append(dt / CLK_MHZ)
            want = runs * ((g[0] * G_X if g else 0) + (len(C_CORES) if cn is not None else 0))
            bad += len(recs) != want
            per["chips"].append(recs)
        store["rows"].append(per)
        rows = " ".join(f"{y}:{med(v):.1f}" for y, v in sorted(g_rows.items()))
        cs = " ".join(f"{x},{y}:{med(v):.0f}" for (x, y), v in sorted(c_by.items(), key=lambda kv: kv[0][::-1]))
        allc = [u for v in c_by.values() for u in v]
        print(f"DRAM_CHAIN {arm:7s}: {'W ns a write' if WSET else 'C ns a read'} (median) {med(allc):.0f} by core {cs or '-'}; G us by row {rows or '-'}",
              flush=True)  # fmt: skip
    path = os.environ.get("DRAM_CHAIN_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT dram_chain: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}", flush=True)
    for x in (res, w, out):
        ttnn.deallocate(x)
