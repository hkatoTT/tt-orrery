"""One DRAM bank's write rate (orrery's DRAM write model): the bench of test_dram_wq_bench.py (kernel and records
unchanged) with arms whose writers all write 2 KB into bank 0, each its
own 128 bank-local pages: 8 or 32 writers, a barrier every 16 writes / one at the end (posted) / every write. The
channel's write rate is the bytes over the slowest writer's time.
test_dram_wq_bench.py's docstring follows.

DRAM writes under a fixed read load, write by write (orrery's DRAM channel write queue):
test_dram_rw_bench.py found that a channel full of reads holds the writes back (a 2 KB write's
ack 2,380 cycles against 423 alone, up to 22,000) while orrery serves them alongside the reads. Here the read load is
test_dram_chan_bench.py's G arm throughout, and the writers vary: how many per bank, the write's size, how many writes
before a barrier, one address for all. Every burst's latency and ack time is logged (the first 64), so the queue's
policy (a watermark that drains in bursts, a share of the channel, reads first until idle) shows in the distribution.

tests/kernels/dram_wq_bench.cpp through ttnn.generic_op on every chip, one program an arm, each run DRAM_WQ_RUNS (3)
times; every core times itself on the wall clock and writes a record (and the writers their log) into an L1 shard:

  G  as in test_dram_rw_bench.py: the 64 gate | up cores (logical x 4-11, y 0-7), NCRISC NoC 0, 8-page requests (8 x
     1,088 B in one bank), each request the next bank, 2 x 4 in flight, 90 requests a core
  W  writers on BRISC NoC 0 at logical x 0..cols-1, y 0..rows-1; writer (x, y) writes its own bank x + 4 (y mod 2) in
     its own part of the tensor: `64` / `512` / `2k` / `8k` bytes a write (each in its own bank-local pages), `hot`
     64 B every writer to one address; `b<k>` a barrier every k writes (b1: each write acked), `post` one at the end

  arms (DRAM_WQ_ARMS, default all): w8_2k (8 writers, one a bank, no G), g, g_w8_64, g_w8_512, g_w8_2k, g_w8_8k,
  g_w8_2k_b4, g_w8_2k_b16, g_w32_2k (4 writers a bank), g_w1_2k (one writer, bank 0), w32hot_b1, w32hot_post

Prints "DRAM_WQ" lines (per arm: G's time per grid row, W's time, its bursts' latency median / p90 / max) and a
"RESULT" line; DRAM_WQ_JSON: every chip's records and logs (gzip JSON).

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dram_wbw_bench.py -s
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
G_X0, G_X, G_Y = 4, 8, 8
G_SPAN, G_COUNT = 896, 90  # (test_dram_chan_bench.py's)
W_BASE = 64 * G_SPAN // BANKS  # W's part from bank-local page 7,168 on
W_SPAN = 1792  # bank-local pages a writer's part (its bank's 4 writers one after another)
NREC = 48  # record slots a core (arm x run)
M32 = 0xFFFFFFFF
MAGIC = 0xD3A1
LOG_WORDS = 128  # a writer's log a slot (64 latencies, 64 ack times)
CLK_MHZ = 1350.0
# name: (G on, W: None or (rows, cols, kind, burst, interval, count))
ARMS = {
    "w8_2k": (False, (2, 4, "2k", 1, 0, 64)),
    "g": (True, None),
    "g_w8_64": (True, (2, 4, "64", 1, 0, 128)),
    "g_w8_512": (True, (2, 4, "512", 1, 0, 128)),
    "g_w8_2k": (True, (2, 4, "2k", 1, 0, 64)),
    "g_w8_8k": (True, (2, 4, "8k", 1, 0, 32)),
    "g_w8_2k_b4": (True, (2, 4, "2k", 4, 0, 64)),
    "g_w8_2k_b16": (True, (2, 4, "2k", 16, 0, 64)),
    "g_w32_2k": (True, (8, 4, "2k", 1, 0, 64)),
    "g_w1_2k": (True, (1, 1, "2k", 1, 0, 64)),
    "w32hot_b1": (False, (8, 4, "hot", 1, 0, 64)),
    "w32hot_post": (False, (8, 4, "hot", 0, 0, 256)),
    "w8b0_b16": (False, (2, 4, "2k0", 16, 0, 64)),
    "w32b0_b16": (False, (8, 4, "2k0", 16, 0, 64)),
    "w32b0_post": (False, (8, 4, "2k0", 0, 0, 64)),
    "w32b0_b1": (False, (8, 4, "2k0", 1, 0, 64)),
}
P6_ARMS = "w8_2k,w8b0_b16,w32b0_b16,w32b0_post,w32b0_b1"


def w_args(addr, x, y, kind, burst, interval, count, rec, slot, log):
    b = x + 4 * (y % 2)
    k = y // 2
    first = b + BANKS * (W_BASE + k * W_SPAN)
    sizes = {"64": (64, 8), "512": (512, 8), "2k": (2048, 16), "8k": (8192, 64)}
    if kind == "hot":  # every writer bank 0's first page of W's part
        nbytes, step, first = 64, 0, BANKS * W_BASE
    elif kind == "2k0":  # bank 0, writer y * 4 + x's own 128 bank-local pages from W's part
        return [addr, BANKS * (W_BASE + (4 * y + x) * 128), count, 2048, 16, interval, burst, rec, slot, log]
    else:
        nbytes, step = sizes[kind]
    assert step == 0 or (first - b) // BANKS + (count - 1) * step // BANKS + nbytes // PAGE + 2 <= W_BASE + (k + 1) * W_SPAN
    return [addr, first, count, nbytes, step, interval, burst, rec, slot, log]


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
        rows, cols, kind, burst, interval, count = wc
        cores = [ttnn.CoreCoord(x, y) for y in range(rows) for x in range(cols)]
        rt = ttnn.RuntimeArgs()
        for c in cores:
            rt[c.x][c.y] = w_args(addr, c.x, c.y, kind, burst, interval, count, rec, slot,
                                  rec + 64 * NREC + 4 * LOG_WORDS * slot)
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
def test_dram_wbw_bench(mesh_device):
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
    runs = int(os.environ.get("DRAM_WQ_RUNS", "3"))
    arms = os.environ.get("DRAM_WQ_ARMS", P6_ARMS).split(",")
    assert all(a in ARMS for a in arms) and len(ARMS) * 3 <= NREC and runs <= 3, (arms, runs)
    gx, gy = grid.x, grid.y
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    nrow = NREC + NREC * LOG_WORDS // 16
    spec = ttnn.ShardSpec(crs, [nrow, 16], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * nrow, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, K, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh,
                                       ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"DRAM_WQ order {','.join(arms)} runs {runs}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at L1 "
          f"{rec:#x}", flush=True)  # fmt: skip
    slots = {}
    for arm in arms:
        a = list(ARMS).index(arm)
        for r in range(runs):
            slots[(arm, r)] = 3 * a + r
            ttnn.generic_op([w, out, res], arm_program(w, rec, arm, r, 3 * a + r))
        ttnn.synchronize_device(mesh)
        print(f"DRAM_WQ arm {arm} done", flush=True)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, nrow, 16) for c in ttnn.get_device_tensors(res)]
    bad, store = 0, {"arms": arms, "runs": runs, "grid": [gx, gy], "clk_mhz": CLK_MHZ, "rows": []}
    for arm in arms:
        g, wc = ARMS[arm]
        per = {"arm": arm, "chips": []}
        g_rows, w_t, w_lat, w_max, w_log = {}, [], [], [], []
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
                    row = [r, lx, ly, role, dt, x[4], x[5], x[6], x[7], (x[8] - x[2]) & M32, x[12]]
                    if role == 0:
                        g_rows.setdefault(ly, []).append(dt / CLK_MHZ)
                    else:
                        w_t.append(dt / CLK_MHZ)
                        nb = min(x[12], 64)
                        if wc and wc[3] and nb:
                            lg = t[core, NREC + sl * LOG_WORDS // 16:NREC + (sl + 1) * LOG_WORDS // 16].reshape(-1).tolist()
                            row.append(lg[:nb])
                            row.append(lg[64:64 + nb])
                            w_lat += lg[:nb]
                            w_max.append(x[6])
                    recs.append(row)
            want = runs * ((64 if g else 0) + (wc[0] * wc[1] if wc else 0))
            bad += len(recs) != want
            per["chips"].append(recs)
        store["rows"].append(per)
        med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
        pct = lambda v, q: sorted(v)[min(len(v) - 1, int(q * len(v)))] if v else float("nan")  # noqa: E731
        rows = " ".join(f"{y}:{med(v):.1f}" for y, v in sorted(g_rows.items()))
        print(f"DRAM_WQ {arm:11s}: G per grid row (us, median over chips and runs) {rows or '-'}; W {med(w_t):.2f} us"
              + (f", a burst's ack median {med(w_lat):.0f} p10 {pct(w_lat, 0.1):.0f} p90 {pct(w_lat, 0.9):.0f} "
                 f"max {max(w_lat):.0f} cycles ({len(w_lat)})" if w_lat else ""),
              flush=True)  # fmt: skip
    path = os.environ.get("DRAM_WQ_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT dram_wq: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}", flush=True)
    for x in (res, w, out):
        ttnn.deallocate(x)
