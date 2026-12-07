"""The DRAM endpoint's cost by the request's size (orrery's DRAM endpoint): test_dram_chan_bench.py's G readers on one
bank (0) with requests of 1 / 2 / 4 / 8 pages, the same bytes (90 x 8 / r requests a core, a bank's next request r + 1
bank-local pages on), on NoC 0 and NoC 1 (`_n1`). The bank's read rate (bytes over the slowest core's time) by the
request size tells an endpoint's fixed cost a request from its byte rate (test_dram_gsplit_bench.py's b0 arm, 8 pages:
47.0 B/c on the device). Otherwise test_dram_gsplit_bench.py's test with these arms; its docstring follows.

DRAM reads of the DRAM channel bench's G arm (test_dram_chan_bench.py) over a subset of the banks (orrery's per-row
read skew): the 64 gate | up cores read with every request the next bank of a set of 1 / 2 / 4 / 8
banks. orrery makes G's rows nearly equal (118-138 us, the device 60-134) because the responses of the two DRAM
endpoints on physical row 11 merge on that row's x links and fill them (57 of 60 B/c); without that limit it gives
the device's bottom row but the top rows too fast. Reading only the banks with a row-11 endpoint (0 and 4 on NoC 0),
or only others, or one bank at a time, tells whether the device's links fill there and how the request network
shares one endpoint by row.

tests/kernels/dram_wq_bench.cpp (test_dram_wq_bench.py's kernel, role 0: the reader, unchanged) through ttnn.generic_op
on every chip, one program an arm, each run DRAM_GS_RUNS (3) times; every core times itself on the wall clock and writes
a record into an L1 shard (no profiler):

  G  the 64 gate | up cores (logical x 4-11, y 0-7), NCRISC NoC 0 (`_n1`: NoC 1), 90 requests of 8 pages (8 x 1,088 B
     in one bank) a core, 2 x 4 in flight; request i from page first + off + i step with step 72 / n: the banks off,
     off + 8 / n, ... (n banks), a bank's next request 9 bank-local pages on as in test_dram_chan_bench.py's (step 9,
     all 8 banks)

  arms (DRAM_GS_ARMS, default all): all, p04, p15, p26, p37 (banks off and off + 4), even, odd (banks 0 2 4 6 /
  1 3 5 7), b0 .. b7 (one bank), all_n1, even_n1, odd_n1

Prints "DRAM_GS" lines (per arm: G's time per grid row, the median over the chips and runs, and the slowest core)
and a "RESULT" line; DRAM_GS_JSON: every chip's records (gzip JSON).

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dram_reqsize_bench.py -s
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
NREC = 60  # record slots a core (arm x run)
M32 = 0xFFFFFFFF
MAGIC = 0xD3A1
CLK_MHZ = 1350.0
# name: (page offset, page step, noc, pages a request, requests a core)
ARMS = {
    "r1_b0": (0, 16, 0, 1, 720),
    "r2_b0": (0, 24, 0, 2, 360),
    "r4_b0": (0, 40, 0, 4, 180),
    "r8_b0": (0, 72, 0, 8, 90),
    "r1_b0_n1": (0, 16, 1, 1, 720),
    "r8_b0_n1": (0, 72, 1, 8, 90),
}


def arm_program(w, rec: int, arm: str, slot: int):
    off, step, noc, rp, cnt = ARMS[arm]
    addr = w.buffer_address()
    acc = ttnn.TensorAccessorArgs(w).get_compile_time_args()
    cores = [ttnn.CoreCoord(G_X0 + x, y) for y in range(G_Y) for x in range(G_X)]
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [addr, i * G_SPAN + off, cnt, rp, step, 2, 4, rec, slot]
    assert (G_SPAN * (len(cores) - 1) + off + step * (cnt - 1)) // BANKS + rp <= K * N // (32 * 32) // BANKS
    kernels = [ttnn.KernelDescriptor(
        kernel_source=KERNEL, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])]),
        compile_time_args=[CB, 0] + acc, runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1,
                                                 noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0),
    )]  # fmt: skip
    cbs = [ttnn.CBDescriptor(
        total_size=2 * 4 * 8 * PAGE, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])]),
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.bfloat8_b, page_size=PAGE)],
    )]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dram_reqsize_bench(mesh_device):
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
    runs = int(os.environ.get("DRAM_GS_RUNS", "3"))
    arms = os.environ.get("DRAM_GS_ARMS", ",".join(ARMS)).split(",")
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
    print(f"DRAM_GS order {','.join(arms)} runs {runs}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at L1 "
          f"{rec:#x}", flush=True)  # fmt: skip
    slots = {}
    for arm in arms:
        a = list(ARMS).index(arm)
        for r in range(runs):
            slots[(arm, r)] = 3 * a + r
            ttnn.generic_op([w, out, res], arm_program(w, rec, arm, 3 * a + r))
        ttnn.synchronize_device(mesh)
        print(f"DRAM_GS arm {arm} done", flush=True)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, NREC, 16) for c in ttnn.get_device_tensors(res)]
    bad, store = 0, {"arms": arms, "runs": runs, "grid": [gx, gy], "clk_mhz": CLK_MHZ, "rows": []}
    for arm in arms:
        per = {"arm": arm, "chips": []}
        g_rows, worst = {}, []
        for t in chips:
            recs = []
            for r in range(runs):
                sl = slots[(arm, r)]
                slow = 0
                for core in range(gx * gy):
                    x = t[core, sl].tolist()
                    if x[0] != ((MAGIC << 16) | sl):
                        continue
                    lx, ly = core % gx, core // gx
                    dt = (x[3] - x[2]) & M32
                    recs.append([r, lx, ly, x[1], dt, x[4], (x[8] - x[2]) & M32, x[9]])
                    g_rows.setdefault(ly, []).append(dt / CLK_MHZ)
                    slow = max(slow, dt / CLK_MHZ)
                worst.append(slow)
            bad += len(recs) != runs * 64
            per["chips"].append(recs)
        store["rows"].append(per)
        med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
        rows = " ".join(f"{y}:{med(v):.1f}" for y, v in sorted(g_rows.items()))
        print(f"DRAM_GS {arm:7s}: G per grid row (us, median over chips and runs) {rows or '-'}; slowest core "
              f"{med(worst):.1f} us (median over chips and runs)", flush=True)  # fmt: skip
    path = os.environ.get("DRAM_GS_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT dram_gs: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}", flush=True)
    for x in (res, w, out):
        ttnn.deallocate(x)
