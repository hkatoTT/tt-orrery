"""DRAM writes under a read load, II (orrery's DRAM channel write policy): test_dram_wq_bench.py found that under
test_dram_chan_bench.py's G read load a single 2 KB write is acked only after ~16 us (21-26 thousand cycles), while
orrery serves it at once or in a few thousand cycles; and many writers overlapping a read stream slow the reads too.
This bench separates where the writes wait:
  - the read load's size: G on its rows 0..ry-1 only (64 / 32 / 16 readers), one writer;
  - the channel: G on the even banks only (each request two banks on), one writer into a bank G reads (0) or not (1);
  - the network: the writer on NoC 1 (G on NoC 0: they share only the DRAM endpoints and channels);
  - the write pressure: 8 / 32 writers posting 64 writes each (one barrier at the end), on NoC 0 / NoC 1, against G's
    time per grid row (the reads' cost of the writes).
tests/kernels/dram_wq_bench.cpp (unchanged) through ttnn.generic_op on every chip, one program an arm, each run
DRAM_WQ_RUNS (3) times; every core times itself on the wall clock and writes a record (and the writers their log of
bursts) into an L1 shard, as test_dram_wq_bench.py.
  G  the gate | up cores (logical x 4-11, y 0..ry-1), NCRISC NoC 0, 8-page requests (8 x 1,088 B in one bank), each
     request `step` pages on (9: the next bank, 10: two banks on = the even banks only), 2 x 4 in flight, 90 a core
  W  writers on BRISC at logical x x0..x0+cols-1, y 0..rows-1 (NoC 0 or 1); writer (x, y) writes bank x + 4 (y mod 2),
     2 KB writes in its own bank-local pages; `b1` each write acked (its latency and ack time logged), `p` posted
     with one barrier at the end
Prints "DRAM_WQ2" lines and a "RESULT" line; DRAM_WQ_JSON: every chip's records and logs (gzip JSON, the same layout
as test_dram_wq_bench.py's: rows[arm].chips[chip] = [run, x, y, role, t, count, lat sum, max, min, last issue,
bursts, (lat[], ack_t[])]).
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dram_wq2_bench.py -s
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
G_X0, G_X = 4, 8
G_SPAN, G_COUNT = 896, 90
W_BASE = 64 * G_SPAN // BANKS
W_SPAN = 1792
NREC = 48
M32 = 0xFFFFFFFF
MAGIC = 0xD3A1
LOG_WORDS = 128
CLK_MHZ = 1350.0

# name: (G: None or (rows, step), W: None or (x0, rows, cols, burst, count, noc))
ARMS = {
    "g": ((8, 9), None),
    "g_w1": ((8, 9), (0, 1, 1, 1, 64, 0)),
    "g4": ((4, 9), None),
    "g4_w1": ((4, 9), (0, 1, 1, 1, 64, 0)),
    "g2": ((2, 9), None),
    "g2_w1": ((2, 9), (0, 1, 1, 1, 64, 0)),
    "ge": ((8, 10), None),
    "ge_w1b0": ((8, 10), (0, 1, 1, 1, 64, 0)),
    "ge_w1b1": ((8, 10), (1, 1, 1, 1, 64, 0)),
    "g_w1n1": ((8, 9), (0, 1, 1, 1, 64, 1)),
    "g_w8": ((8, 9), (0, 2, 4, 1, 64, 0)),
    "g_w8p": ((8, 9), (0, 2, 4, 0, 64, 0)),
    "g_w32p": ((8, 9), (0, 8, 4, 0, 64, 0)),
    "g_w32pn1": ((8, 9), (0, 8, 4, 0, 64, 1)),
    "w32p": (None, (0, 8, 4, 0, 64, 0)),
    "w1": (None, (0, 1, 1, 1, 64, 0)),
}
# set b (DRAM_WQ2_SET=b): one writer's share of its endpoint under G of 8 / 7 / 6 / 5 rows, its place (row,
# bank), a gap between its writes, two writers into one bank, its 64 writes posted. W: (x0, rows, cols, burst, count,
# noc, y0, interval cycles)
ARMS_B = {
    "gb8": ((8, 9), None),
    "gb7": ((7, 9), None),
    "gb6": ((6, 9), None),
    "gb5": ((5, 9), None),
    "gb8_w00": ((8, 9), (0, 1, 1, 1, 64, 0, 0, 0)),
    "gb7_w00": ((7, 9), (0, 1, 1, 1, 64, 0, 0, 0)),
    "gb6_w00": ((6, 9), (0, 1, 1, 1, 64, 0, 0, 0)),
    "gb5_w00": ((5, 9), (0, 1, 1, 1, 64, 0, 0, 0)),
    "gb8_w07": ((8, 9), (0, 1, 1, 1, 64, 0, 7, 0)),
    "gb8_w30": ((8, 9), (3, 1, 1, 1, 64, 0, 0, 0)),
    "gb8_w20": ((8, 9), (2, 1, 1, 1, 64, 0, 0, 0)),
    "gb8_w01": ((8, 9), (0, 1, 1, 1, 64, 0, 1, 0)),
    "gb8_w00_i10k": ((8, 9), (0, 1, 1, 1, 64, 0, 0, 13500)),
    "gb8_w00_i2k": ((8, 9), (0, 1, 1, 1, 64, 0, 0, 2700)),
    "gb8_w3col": ((8, 9), (0, 3, 1, 1, 64, 0, 0, 0)),
    "gb8_w1p": ((8, 9), (0, 1, 1, 0, 64, 0, 0, 0)),
}
if os.environ.get("DRAM_WQ2_SET", "a") == "b":
    ARMS = ARMS_B


def w_args(addr, x, y, burst, count, rec, slot, log, interval=0):
    b = x + 4 * (y % 2)
    k = y // 2
    first = b + BANKS * (W_BASE + k * W_SPAN)
    nbytes, step = 2048, 16
    assert (first - b) // BANKS + (count - 1) * step // BANKS + nbytes // PAGE + 2 <= W_BASE + (k + 1) * W_SPAN
    return [addr, first, count, nbytes, step, interval, burst, rec, slot, log]


def arm_program(w, rec: int, arm: str, slot: int):
    g, wc = ARMS[arm]
    addr = w.buffer_address()
    acc = ttnn.TensorAccessorArgs(w).get_compile_time_args()
    kernels, all_cores = [], []
    if g is not None:
        ry, step = g
        cores = [ttnn.CoreCoord(G_X0 + x, y) for y in range(ry) for x in range(G_X)]
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rt[c.x][c.y] = [addr, i * G_SPAN, G_COUNT, 8, step, 2, 4, rec, slot]
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])]),
            compile_time_args=[CB, 0] + acc, runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
        ))  # fmt: skip
        all_cores += cores
    if wc is not None:
        x0, rows, cols, burst, count, noc = wc[:6]
        y0, interval = (wc[6], wc[7]) if len(wc) > 6 else (0, 0)
        cores = [ttnn.CoreCoord(x0 + x, y0 + y) for y in range(rows) for x in range(cols)]
        rt = ttnn.RuntimeArgs()
        for c in cores:
            rt[c.x][c.y] = w_args(addr, c.x, c.y, burst, count, rec, slot, rec + 64 * NREC + 4 * LOG_WORDS * slot,
                                  interval)
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])]),
            compile_time_args=[CB, 1] + acc, runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                     noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0),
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
def test_dram_wq2_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    assert grid.x >= G_X0 + G_X and grid.y >= 8, (grid.x, grid.y)
    assert mesh.dram_grid_size().x == BANKS
    runs = int(os.environ.get("DRAM_WQ_RUNS", "3"))
    arms = os.environ.get("DRAM_WQ_ARMS", ",".join(ARMS)).split(",")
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
    print(f"DRAM_WQ2 order {','.join(arms)} runs {runs}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at "
          f"L1 {rec:#x}", flush=True)  # fmt: skip
    slots = {}
    for arm in arms:
        a = list(ARMS).index(arm)
        for r in range(runs):
            slots[(arm, r)] = 3 * a + r
            ttnn.generic_op([w, out, res], arm_program(w, rec, arm, 3 * a + r))
        ttnn.synchronize_device(mesh)
        print(f"DRAM_WQ2 arm {arm} done", flush=True)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, nrow, 16) for c in ttnn.get_device_tensors(res)]
    bad, store = 0, {"arms": arms, "runs": runs, "grid": [gx, gy], "clk_mhz": CLK_MHZ, "rows": []}
    med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
    pct = lambda v, q: sorted(v)[min(len(v) - 1, int(q * len(v)))] if v else float("nan")  # noqa: E731
    for arm in arms:
        g, wc = ARMS[arm]
        per = {"arm": arm, "chips": []}
        g_rows, w_t, w_lat = {}, [], []
        for t in chips:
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
                    recs.append(row)
            want = runs * ((g[0] * G_X if g else 0) + (wc[1] * wc[2] if wc else 0))  # (set b too)
            bad += len(recs) != want
            per["chips"].append(recs)
        store["rows"].append(per)
        rows = " ".join(f"{y}:{med(v):.1f}" for y, v in sorted(g_rows.items()))
        print(f"DRAM_WQ2 {arm:9s}: G per grid row (us, median over chips and runs) {rows or '-'}; W {med(w_t):.2f} us"
              + (f", a burst's ack median {med(w_lat):.0f} p10 {pct(w_lat, 0.1):.0f} p90 {pct(w_lat, 0.9):.0f} "
                 f"max {max(w_lat):.0f} cycles ({len(w_lat)})" if w_lat else ""),
              flush=True)  # fmt: skip
    path = os.environ.get("DRAM_WQ_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT dram_wq2: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}", flush=True)
    for x in (res, w, out):
        ttnn.deallocate(x)
