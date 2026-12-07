"""One chip's DRAM read shares by grid row when NoC 0 readers on the top rows share the banks with NoC 1 readers and
NoC 0 writers below them (orrery's read-side per-row shares).
The pattern of the KDA recurrence (decode): logical rows 0-2 read their state with BRISC on NoC 0, rows 3-9 with
NCRISC on NoC 1 and write theirs back with BRISC on NoC 0 (the device's top-row reads end 2.2 us, 17 %, after orrery's).
Each arm separates one candidate: the top rows alone, with the NoC 1 readers, with the NoC 0 writers, both;
the same rows with the other RISC or NoC; all 120 cores on one NoC (the references).

tests/kernels/dram_wq_bench.cpp (test_dram_wq_bench.py's, unchanged), as test_dram_wall2_bench.py: readers (role 0) of
1-page requests (2,048 B pages of a bfloat16 tensor, interleaved: page i in bank i mod 8), 2 x 4 in flight, request i of
core w at page w * count + i (the next bank each time, as the KDA state tiles); writers (role 1) of 2 KB, all issued
back to back and one write barrier at the end. Each kernel writes a record (t0, t1, count, t at its last issue, ...) at
rec + 64 slot of its core's L1 shard; slots are the arms' kernels in order.

Arms (DRAM_ROWS_ARMS, default all), each one program:
  t0     rows 0-2 read, BRISC NoC 0               b1     rows 3-9 read, NCRISC NoC 1
  kda    t0 + b1 (the recurrence's reads)          t0w    t0 + rows 3-9 BRISC NoC 0 writes
  kdaw   t0 + b1 + the writes of t0w (the recurrence's reads and writes)
  t0n    rows 0-2 read, NCRISC NoC 0 (the other RISC)
  t1     rows 0-2 read, BRISC NoC 1 (the other NoC)
  b0     rows 3-9 read, BRISC NoC 0
  a0     all 120 cores read, BRISC NoC 0           a1     all 120 cores read, NCRISC NoC 1

Prints "DRAM_ROWS" lines (per arm and kernel: GB/s over the cores' span and each row's last t1, medians over chips)
and saves every record (DRAM_ROWS_JSON, gzip JSON as test_dram_wall2_bench.py's: orrery's tools/orrery_dramwall.py
--device, with the page size).
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dram_rows_bench.py -s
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
K, N = 16384, 14336  # bfloat16: 512 x 448 tiles = 229,376 pages of 2,048 B
PAGE = 2048
BANKS = 8
CB = 0
NREC = 24
M32 = 0xFFFFFFFF
MAGIC = 0xD3A1
CLK_MHZ = 1350.0
READS, WRITES = 64, 32
# a kernel: (role, RISC (0 BRISC / 1 NCRISC), NoC, cores, bytes (writers) / req pages (readers), count, step)
T0 = (0, 0, 0, "r0-2", 1, READS, 1)
B1 = (0, 1, 1, "r3-9", 1, READS, 1)
BW = (1, 0, 0, "r3-9", 2048, WRITES, 1)
ARMS = {
    "t0": [T0],
    "b1": [B1],
    "kda": [T0, B1],
    "t0w": [T0, BW],
    "kdaw": [T0, B1, BW],
    "t0n": [(0, 1, 0, "r0-2", 1, READS, 1)],
    "t1": [(0, 0, 1, "r0-2", 1, READS, 1)],
    "b0": [(0, 0, 0, "r3-9", 1, READS, 1)],
    "a0": [(0, 0, 0, "all", 1, READS, 1)],
    "a1": [(0, 1, 1, "all", 1, READS, 1)],
}


def arm_cores(gx, gy, which):
    if which == "all":
        rows = range(gy)
    else:
        lo, hi = map(int, which[1:].split("-"))
        rows = range(lo, hi + 1)
    return [ttnn.CoreCoord(x, y) for y in rows for x in range(gx)]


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
        # (each kernel its own pages: readers from the start, writers from the far half)
        base = 0 if role == 0 else pages // 2
        assert base + gx * gy * count * step + step < (pages if role else pages // 2), (arm, len(cores))
        rt = ttnn.RuntimeArgs()
        for c in cores:
            first = base + (c.y * gx + c.x) * count * step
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
        total_size=2 * 4 * 2 * PAGE, core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.bfloat16, page_size=PAGE)],
    )]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dram_rows_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    assert mesh.dram_grid_size().x == BANKS and gy >= 10, (gx, gy)
    arms = os.environ.get("DRAM_ROWS_ARMS", ",".join(ARMS)).split(",")
    assert all(a in ARMS for a in arms), arms
    slots = slots_of(arms)
    assert sum(len(v) for v in slots.values()) <= NREC, slots
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    spec = ttnn.ShardSpec(crs, [NREC, 16], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * NREC, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, K, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                       ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"DRAM_ROWS order {','.join(arms)}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at L1 {rec:#x};"
          f" tensor at {w.buffer_address():#x}", flush=True)  # fmt: skip
    for arm in arms:
        ttnn.generic_op([w, out, res], arm_program(w, rec, arm, slots[arm], gx, gy))
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, NREC, 16) for c in ttnn.get_device_tensors(res)]
    path = os.environ.get("DRAM_ROWS_JSON")  # (as test_dram_wall2_bench.py's: orrery's tools/orrery_dramwall.py --device)
    if path:
        with gzip.open(path, "wt") as f:
            json.dump({"arms": arms, "slots": slots, "grid": [gx, gy], "clk_mhz": CLK_MHZ, "page": PAGE,
                       "kernels": {a: [list(k) for k in ARMS[a]] for a in arms},
                       "recs": torch.stack(chips).tolist()}, f)
    for arm in arms:
        per = []
        for (role, risc, noc, which, size, count, step), s in zip(ARMS[arm], slots[arm]):
            span, rows = [], {}
            nb = 0
            for t in chips:
                got = [(core // gx, t[core, s].tolist()) for core in range(gx * gy)]
                got = [(y, x) for y, x in got if x[0] == ((MAGIC << 16) | s)]
                if not got:
                    continue
                nb = sum(x[4] for _, x in got) * (size if role == 1 else size * PAGE)
                t0 = min(x[2] for _, x in got)
                span.append(max((x[3] - t0) & M32 for _, x in got) / CLK_MHZ)
                last = {}
                for y, x in got:
                    last[y] = max(last.get(y, 0.0), ((x[3] - t0) & M32) / CLK_MHZ)
                for y, v in last.items():
                    rows.setdefault(y, []).append(v)
            sp = statistics.median(span) if span else float("nan")
            rw = " ".join(f"{y}:{statistics.median(v):.1f}" for y, v in sorted(rows.items()))
            per.append(f"[{'w' if role else 'r'}{noc} {'NC' if risc else 'BR'} {which}: {nb / 1e6:.2f} MB, span {sp:.2f} us,"
                       f" {nb / sp / 1e3:.0f} GB/s; rows {rw}]")
        print(f"DRAM_ROWS {arm:5s}: " + " ".join(per), flush=True)
    print(f"RESULT dram_rows: {len(arms)} arms on {len(chips)} chips", flush=True)
    for x in (res, w, out):
        ttnn.deallocate(x)
