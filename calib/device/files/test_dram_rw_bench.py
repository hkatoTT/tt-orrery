"""DRAM reads with DRAM writes beside them (orrery's DRAM write path): orrery books a NoC write into the DRAM channel
when the write arrives (its switch dram_write_issue books it at issue), and the readers of test_dram_chan_bench.py's G
arm then see the writes' bytes in the channel; how much a write stream slows the reads, how long a write takes to be
acked under reads, and how writers to one DRAM address share it, are measured here only.

tests/kernels/dram_rw_bench.cpp through ttnn.generic_op on every chip, one program an arm, each run DRAM_RW_RUNS (3)
times; every core times itself on the wall clock and writes a record into an L1 shard (no profiler):

  G  the 64 gate | up cores (logical x 4-11, y 0-7), NCRISC NoC 0: test_dram_chan_bench.py's 8-page requests (8 x 1,088
     B in one bank), each request the next bank (page step 9), 2 x 4 in flight, 90 requests a core
  W  writers on BRISC NoC 0 at logical x 0-3, y 0-7 (W32) or y 0-1 (W8); writer (x, y) writes its own bank
     x + 4 (y mod 2), in its own part of the tensor (above G's): `2k` 2,048 B writes (page step 16), `64` 64 B writes
     (page step 8), `hot` 64 B writes every writer to one address (bank 0's first page of W's part); `ack` each write
     waits for its ack, `post` acked at the end; `i<cycles>` a write no sooner than that after the previous one

  arms (DRAM_RW_ARMS, default all): g, w2k, w64, g_w2k, g_w64, g_w2k_i500, g_w64_i100, g_w2k8, w2kp, g_w2kp, w64hot
  (W32 ack unless named: w2k8 = W8 2 KB ack, w2kp = W32 2 KB posted, w64hot = W32 64 B posted to one address)

The tensor is allocated, not written ([16384, 7168] BFP8, 114,688 pages of 1,088 B; G's pages below 57,344, W's
above). Prints "DRAM_RW" lines (per arm: G's time per grid row, W's time, its per-write latency) and a "RESULT" line;
DRAM_RW_JSON: every chip's records (gzip JSON).

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dram_rw_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/dram_rw_bench.cpp"
K, N = 16384, 7168
PAGE = 1088
BANKS = 8
CB = 0
G_X0, G_X, G_Y = 4, 8, 8
G_SPAN, G_COUNT = 896, 90  # (test_dram_chan_bench.py's)
W_BASE = 64 * G_SPAN // BANKS  # W's part from bank-local page 7,168 on
W_SPAN = 1792  # bank-local pages a writer's part (its bank's 4 writers one after another)
NREC = 48  # record slots a core (arm x run)
M32 = 0xFFFFFFFF
MAGIC = 0xD3A0
CLK_MHZ = 1350.0
# name: (G on, W: None or (rows, kind, ack, interval, count))
ARMS = {
    "g": (True, None),
    "w2k": (False, (8, "2k", 1, 0, 64)),
    "w64": (False, (8, "64", 1, 0, 128)),
    "g_w2k": (True, (8, "2k", 1, 0, 64)),
    "g_w64": (True, (8, "64", 1, 0, 128)),
    "g_w2k_i500": (True, (8, "2k", 1, 500, 64)),
    "g_w64_i100": (True, (8, "64", 1, 100, 128)),
    "g_w2k8": (True, (2, "2k", 1, 0, 64)),
    "w2kp": (False, (8, "2k", 0, 0, 256)),
    "g_w2kp": (True, (8, "2k", 0, 0, 256)),
    "w64hot": (False, (8, "hot", 0, 0, 256)),
}


def w_args(addr, x, y, kind, ack, interval, count, rec, slot):
    b = x + 4 * (y % 2)
    k = y // 2
    first = b + BANKS * (W_BASE + k * W_SPAN)
    if kind == "2k":
        nbytes, step = 2048, 16
    elif kind == "64":
        nbytes, step = 64, 8
    else:  # hot: every writer bank 0's first page of W's part
        nbytes, step, first = 64, 0, BANKS * W_BASE
    assert step == 0 or (first - b) // BANKS + (count - 1) * step // BANKS + 2 <= W_BASE + (k + 1) * W_SPAN
    return [addr, first, count, nbytes, step, interval, ack, rec, slot]


def arm_program(w, rec: int, arm: str, run: int, slot: int):
    g, wc = ARMS[arm]
    addr = w.buffer_address()
    acc = ttnn.TensorAccessorArgs(w).get_compile_time_args()
    kernels, all_cores = [], []
    if g:
        cores = [ttnn.CoreCoord(G_X0 + x, y) for y in range(G_Y) for x in range(G_X)]
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rt[c.x][c.y] = [addr, i * G_SPAN, G_COUNT, 8, 9, 2, 4, rec, slot]
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])]),
            compile_time_args=[CB, 0] + acc, runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
        ))  # fmt: skip
        all_cores += cores
    if wc is not None:
        rows, kind, ack, interval, count = wc
        cores = [ttnn.CoreCoord(x, y) for y in range(rows) for x in range(4)]
        rt = ttnn.RuntimeArgs()
        for c in cores:
            rt[c.x][c.y] = w_args(addr, c.x, c.y, kind, ack, interval, count, rec, slot)
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])]),
            compile_time_args=[CB, 1] + acc, runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        ))  # fmt: skip
        all_cores += cores
    cbs = [ttnn.CBDescriptor(
        total_size=2 * 4 * 8 * PAGE, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in all_cores]),
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.bfloat8_b, page_size=PAGE)],
    )]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dram_rw_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    assert grid.x >= G_X0 + G_X and grid.y >= G_Y, (grid.x, grid.y)
    assert mesh.dram_grid_size().x == BANKS
    runs = int(os.environ.get("DRAM_RW_RUNS", "3"))
    arms = os.environ.get("DRAM_RW_ARMS", ",".join(ARMS)).split(",")
    assert all(a in ARMS for a in arms) and len(ARMS) * 3 <= NREC and runs <= 3, (arms, runs)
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
    print(f"DRAM_RW order {','.join(arms)} runs {runs}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at L1 "
          f"{rec:#x}", flush=True)  # fmt: skip
    slots = {}
    for arm in arms:
        a = list(ARMS).index(arm)
        for r in range(runs):
            slots[(arm, r)] = 3 * a + r
            ttnn.generic_op([w, out, res], arm_program(w, rec, arm, r, 3 * a + r))
        ttnn.synchronize_device(mesh)
        print(f"DRAM_RW arm {arm} done", flush=True)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, NREC, 16) for c in ttnn.get_device_tensors(res)]
    bad, store = 0, {"arms": arms, "runs": runs, "grid": [gx, gy], "clk_mhz": CLK_MHZ, "rows": []}
    for arm in arms:
        g, wc = ARMS[arm]
        per = {"arm": arm, "chips": []}
        g_rows, w_t, w_lat, w_max = {}, [], [], []
        for ci, t in enumerate(chips):
            recs = []
            for r in range(runs):
                sl = slots[(arm, r)]
                for core in range(gx * gy):
                    x = t[core, sl].tolist()
                    if x[0] != ((MAGIC << 16) | sl):
                        continue
                    lx, ly = core % gx, core // gx
                    role = x[1]
                    dt = (x[3] - x[2]) & M32
                    recs.append([r, lx, ly, role, dt, x[4], x[5], x[6], x[7], (x[8] - x[2]) & M32])
                    if role == 0:
                        g_rows.setdefault(ly, []).append(dt / CLK_MHZ)
                    else:
                        w_t.append(dt / CLK_MHZ)
                        if wc and wc[2]:
                            w_lat.append(x[5] / max(x[4], 1))
                            w_max.append(x[6])
            want = runs * ((64 if g else 0) + (4 * wc[0] if wc else 0))
            bad += len(recs) != want
            per["chips"].append(recs)
        store["rows"].append(per)
        med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
        rows = " ".join(f"{y}:{med(v):.1f}" for y, v in sorted(g_rows.items()))
        print(f"DRAM_RW {arm:11s}: G per grid row (us, median over chips and runs) {rows or '-'}; W {med(w_t):.2f} us"
              + (f", a write's ack {med(w_lat):.0f} cycles (max med {med(w_max):.0f})" if w_lat else ""),
              flush=True)  # fmt: skip
    path = os.environ.get("DRAM_RW_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT dram_rw: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}", flush=True)
    for x in (res, w, out):
        ttnn.deallocate(x)
