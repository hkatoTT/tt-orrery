"""One chip's DRAM write rates by NoC, size, writers and banks (orrery's DRAM write model):
the device's counterpart of orrery's capture of the same file.
tests/kernels/dram_wq_bench.cpp (test_dram_wq_bench.py's, unchanged): writers (role 1) of `count` writes of `bytes`, all
issued back to back and one write barrier at the end (each write acked: noc_async_write), or readers (role 0) of 4-page
requests, 2 x 4 in flight. Write / request i of core w at page w * count * step + i * step: step 33 (65 for 8 KB) moves
to the next bank each time, 16 stays on bank 0. Each kernel writes a record (t0, t1, count, t at its last issue, ...) at
rec + 64 slot of its core's L1 shard; slots are the arms' kernels in order.

Arms (DRAM_WALL2_ARMS, default all), each one program (two kernels for the two-RISC arms):
  w{0,1}_120_{512,2k,4k,8k}: NCRISC NoC 0 / BRISC NoC 1, 120 cores, all banks in turn
  w{0,1}_16_2k: 16 cores spread over the grid
  wt_120_2k: both at once on every core (NCRISC NoC 0 and BRISC NoC 1, each as w*_120_2k)
  w{0,1}_120_b0_2k / w{0,1}_row_b0_2k / w{0,1}_1_b0_2k: 120 cores / logical row 0 / core (0, 0) all to bank 0
  r{0,1}_120: readers (NCRISC NoC 0 / BRISC NoC 1)
  mix1: NCRISC reads on NoC 0 with BRISC 2 KB writes on NoC 1 on every core; mix0: the BRISC writes on NoC 0

Prints "DRAM_WALL2" lines (per arm and kernel: the cores' span from the earliest t0 to the last t1, GB/s; median over
chips) and saves every record (DRAM_WALL2_JSON, gzip JSON: orrery's tools/orrery_dramwall.py --device; DRAM_WALL2_OUT,
a .pt) for the per-core analysis.
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dram_wall2_bench.py -s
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
K, N = 32768, 14336  # bfp8: 1,024 x 448 tiles = 458,752 pages of 1,088 B
PAGE = 1088
BANKS = 8
CB = 0
NREC = 24
M32 = 0xFFFFFFFF
MAGIC = 0xD3A1
CLK_MHZ = 1350.0
# a kernel: (role, RISC (0 BRISC / 1 NCRISC), NoC, cores, bytes (writers) / req pages (readers), count, step)
W0, W1, R0, R1 = (1, 1, 0), (1, 0, 1), (0, 1, 0), (0, 0, 1)
ARMS = {
    "w0_120_2k": [(*W0, "120", 2048, 56, 33)],
    "w1_120_2k": [(*W1, "120", 2048, 56, 33)],
    "w0_120_4k": [(*W0, "120", 4096, 28, 33)],
    "w1_120_4k": [(*W1, "120", 4096, 28, 33)],
    "w0_120_8k": [(*W0, "120", 8192, 14, 65)],
    "w1_120_8k": [(*W1, "120", 8192, 14, 65)],
    "w0_120_512": [(*W0, "120", 512, 112, 33)],
    "w1_120_512": [(*W1, "120", 512, 112, 33)],
    "w0_16_2k": [(*W0, "16", 2048, 400, 33)],
    "w1_16_2k": [(*W1, "16", 2048, 400, 33)],
    "wt_120_2k": [(*W0, "120", 2048, 56, 33), (*W1, "120", 2048, 56, 33)],
    "w0_120_b0_2k": [(*W0, "120", 2048, 8, 16)],
    "w1_120_b0_2k": [(*W1, "120", 2048, 8, 16)],
    "w0_row_b0_2k": [(*W0, "row", 2048, 64, 16)],
    "w1_row_b0_2k": [(*W1, "row", 2048, 64, 16)],
    "w0_1_b0_2k": [(*W0, "1", 2048, 256, 16)],
    "w1_1_b0_2k": [(*W1, "1", 2048, 256, 16)],
    "r0_120": [(*R0, "120", 4, 28, 33)],
    "r1_120": [(*R1, "120", 4, 28, 33)],
    "mix1": [(*R0, "120", 4, 28, 33), (*W1, "120", 2048, 56, 33)],
    "mix0": [(*R0, "120", 4, 28, 33), (1, 0, 0, "120", 2048, 56, 33)],
}


def arm_cores(gx, gy, which):
    allc = [ttnn.CoreCoord(x, y) for y in range(gy) for x in range(gx)]
    if which == "120":
        return allc[:120]
    if which == "16":
        return allc[:: len(allc) // 16][:16]
    if which == "row":
        return allc[:gx]
    return allc[:1]


def slots_of(arms):
    out, s = {}, 0
    for a in arms:
        out[a] = list(range(s, s + len(ARMS[a])))
        s += len(ARMS[a])
    return out


def arm_program(w, rec: int, arm: str, slots, gx: int, gy: int):
    addr = w.buffer_address()
    acc = ttnn.TensorAccessorArgs(w).get_compile_time_args()
    kernels, all_cores = [], {}
    pages = (K // 32) * (N // 32)
    for (role, risc, noc, which, size, count, step), slot in zip(ARMS[arm], slots):
        cores = arm_cores(gx, gy, which)
        assert len(cores) * count * step + step < pages, (arm, len(cores))
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            first = i * count * step
            all_cores[(c.x, c.y)] = c
            if role == 1:  # addr, first, count, bytes, page_step, interval, burst, rec, slot, log
                rt[c.x][c.y] = [addr, first, count, size, step, 0, 0, rec, slot, 0]
            else:  # addr, first, count, req_pages, page_step, depth, group, rec, slot
                rt[c.x][c.y] = [addr, first, count, size, step, 2, 4, rec, slot]
        proc = ttnn.DataMovementProcessor.RISCV_1 if risc == 1 else ttnn.DataMovementProcessor.RISCV_0
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=crs, compile_time_args=[CB, role] + acc, runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=ttnn.NOC.NOC_0 if noc == 0 else ttnn.NOC.NOC_1),
        ))  # fmt: skip
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in all_cores.values()])
    cbs = [ttnn.CBDescriptor(
        total_size=2 * 4 * 8 * PAGE, core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.bfloat8_b, page_size=PAGE)],
    )]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dram_wall2_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    assert mesh.dram_grid_size().x == BANKS
    arms = os.environ.get("DRAM_WALL2_ARMS", ",".join(ARMS)).split(",")
    assert all(a in ARMS for a in arms), arms
    slots = slots_of(arms)
    assert sum(len(v) for v in slots.values()) <= NREC, slots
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
    print(f"DRAM_WALL2 order {','.join(arms)}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at L1 {rec:#x};"
          f" tensor at {w.buffer_address():#x}", flush=True)  # fmt: skip
    for arm in arms:
        ttnn.generic_op([w, out, res], arm_program(w, rec, arm, slots[arm], gx, gy))
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, NREC, 16) for c in ttnn.get_device_tensors(res)]
    path = os.environ.get("DRAM_WALL2_OUT")
    if path:
        torch.save({"arms": arms, "slots": slots, "grid": [gx, gy], "clk_mhz": CLK_MHZ,
                    "kernels": {a: ARMS[a] for a in arms}, "recs": torch.stack(chips)}, path)
    path = os.environ.get("DRAM_WALL2_JSON")  # (the same as gzip JSON: orrery's tools/orrery_dramwall.py --device)
    if path:
        with gzip.open(path, "wt") as f:
            json.dump({"arms": arms, "slots": slots, "grid": [gx, gy], "clk_mhz": CLK_MHZ,
                       "kernels": {a: [list(k) for k in ARMS[a]] for a in arms},
                       "recs": torch.stack(chips).tolist()}, f)
    for arm in arms:
        t0s = []
        per = []
        for (role, risc, noc, which, size, count, step), s in zip(ARMS[arm], slots[arm]):
            span, last = [], []
            nb = 0
            for t in chips:
                got = [t[core, s].tolist() for core in range(gx * gy)]
                got = [x for x in got if x[0] == ((MAGIC << 16) | s)]
                if not got:
                    continue
                nb = sum(x[4] for x in got) * (size if role == 1 else size * PAGE)
                t0 = min(x[2] for x in got)
                span.append(max((x[3] - t0) & M32 for x in got) / CLK_MHZ)
                last.append(max((x[8] - t0) & M32 for x in got) / CLK_MHZ)
            sp = statistics.median(span) if span else float("nan")
            per.append(f"[{'w' if role else 'r'} noc{noc} {which} {size} x {count}: {nb / 1e6:.2f} MB, span "
                       f"{sp:.2f} us, {nb / sp / 1e3:.0f} GB/s, last issue {statistics.median(last) if last else 0:.2f}"
                       f" us, chips {len(span)}]")
        print(f"DRAM_WALL2 {arm:12s}: " + " ".join(per), flush=True)
    print(f"RESULT dram_wall2: {len(arms)} arms on {len(chips)} chips", flush=True)
    for x in (res, w, out):
        ttnn.deallocate(x)
