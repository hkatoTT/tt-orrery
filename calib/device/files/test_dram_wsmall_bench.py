"""Small DRAM writes into one bank: how the device's DRAM endpoint and channel take writes by their size (32 / 48 / 64 /
128 / 256 / 2,048 B), by how their addresses repeat (one address for every writer, one address a writer, every writer
the same sequence of addresses, each writer its own addresses) and by the number of writers (1 / 12 / 120), on NoC 0
and NoC 1 (orrery's DRAM write path).

What the earlier benches leave open: 12 cores writing 32 B 64 times into bank 0 (every core the same 64
addresses) pass about one write each 8 cycles, while 32 writers posting 64 B to one address (test_dram_wq_bench.py's
hot arms) pass one each 1.6 cycles, and the 48 B writes to one address that captured decode matmul programs repeat are
not slow either: a partial atom
(< 64 B), the repeat of an address, or the number of writers?

tests/kernels/dram_wq_bench.cpp (test_dram_wq_bench.py's, unchanged), as test_dram_rows_bench.py: writers (role 1) of
`count` writes of `bytes` from the CB ring to the start of page first + i * step of a bfloat16 tensor (2,048 B pages,
interleaved: page i in bank i mod 8), all issued back to back and acked once at the end (one write barrier). Each kernel
writes a record (t0, t1, count, t at its last issue, ...) at rec + 64 slot of its core's L1 shard; slots are the arms in
order.

Arms (DRAM_WSMALL_ARMS, default all), one program each, every write into bank 0:
  <pattern><bytes>_<writers>[_n1]: pattern h one address for every writer (page 0, step 0), o one address a writer
  (page 8 w, step 0), c every writer the same sequence (page 8 i), s each writer its own sequence (page 8 (w count + i));
  writers 1 (core (0, 0)), 12 (logical row 0), 120 (every core); _n1 NoC 1 (else NoC 0); the writer is BRISC.

Prints "DRAM_WSMALL" lines (per arm: GB/s and cycles a write over the writers' span, each row's last t1, medians over
chips) and saves every record (DRAM_WSMALL_JSON, gzip JSON as test_dram_rows_bench.py's: orrery's
tools/orrery_dramwall.py --device, with the page size).
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dram_wsmall_bench.py -s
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


def _arms() -> dict:
    """name -> [(role, risc, noc, which, bytes, count, step)] (one writer kernel; `which` names the writers and the
    pattern: '<cores>:<pattern>')."""
    a = {}

    def add(pat, size, writers, count, noc=0):
        a[f"{pat}{size}_{writers}" + ("_n1" if noc else "")] = [(1, 0, noc, f"{writers}:{pat}", size, count,
                                                                  0 if pat in "ho" else BANKS)]

    for size in (32, 48, 64):
        add("h", size, 12, 128)
    for size in (32, 64):
        add("o", size, 12, 128)
        add("c", size, 12, 128)
    for size in (32, 48, 64, 128, 256, 2048):
        add("s", size, 12, 128)
    for pat in ("h", "s"):
        for size in (32, 64):
            add(pat, size, 120, 32)
    for size in (32, 64):
        add("s", size, 1, 128)
    add("h", 32, 1, 128)
    for size in (32, 64):
        add("s", size, 12, 128, noc=1)
    return a


ARMS = _arms()


def arm_cores(gx, gy, writers):
    if writers == "1":
        return [ttnn.CoreCoord(0, 0)]
    rows = range(1) if writers == "12" else range(gy)
    return [ttnn.CoreCoord(x, y) for y in rows for x in range(gx)]


def first_page(pat, w, count):
    """The first page of writer w (its index among the arm's writers) for the pattern (bank 0 throughout)."""
    return {"h": 0, "o": BANKS * w, "c": 0, "s": BANKS * w * count}[pat]


def arm_program(w, rec: int, arm: str, slots, gx: int, gy: int):
    addr = w.buffer_address()
    acc = ttnn.TensorAccessorArgs(w).get_compile_time_args()
    kernels, all_cores = [], {}
    pages = (K // 32) * (N // 32)
    for (role, risc, noc, which, size, count, step), slot in zip(ARMS[arm], slots):
        writers, pat = which.split(":")
        cores = arm_cores(gx, gy, writers)
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            first = first_page(pat, i, count)
            assert first % BANKS == 0 and first + (count - 1) * step < pages, (arm, i)
            all_cores[(c.x, c.y)] = c
            # addr, first, count, bytes, page_step, interval, burst, rec, slot, log
            rt[c.x][c.y] = [addr, first, count, size, step, 0, 0, rec, slot, 0]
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


def slots_of(arms):
    out, s = {}, 0
    for a in arms:
        out[a] = list(range(s, s + len(ARMS[a])))
        s += len(ARMS[a])
    return out


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dram_wsmall_bench(mesh_device):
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
    arms = os.environ.get("DRAM_WSMALL_ARMS", ",".join(ARMS)).split(",")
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
    print(f"DRAM_WSMALL order {','.join(arms)}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at L1 "
          f"{rec:#x}; tensor at {w.buffer_address():#x}", flush=True)  # fmt: skip
    for arm in arms:
        ttnn.generic_op([w, out, res], arm_program(w, rec, arm, slots[arm], gx, gy))
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, NREC, 16) for c in ttnn.get_device_tensors(res)]
    path = os.environ.get("DRAM_WSMALL_JSON")  # (as test_dram_rows_bench.py's: orrery's tools/orrery_dramwall.py)
    if path:
        with gzip.open(path, "wt") as f:
            json.dump({"arms": arms, "slots": slots, "grid": [gx, gy], "clk_mhz": CLK_MHZ, "page": PAGE,
                       "kernels": {a: [list(k) for k in ARMS[a]] for a in arms},
                       "recs": torch.stack(chips).tolist()}, f)
    for arm in arms:
        per = []
        for (role, risc, noc, which, size, count, step), s in zip(ARMS[arm], slots[arm]):
            span, rows, nw = [], {}, 0
            for t in chips:
                got = [(core // gx, t[core, s].tolist()) for core in range(gx * gy)]
                got = [(y, x) for y, x in got if x[0] == ((MAGIC << 16) | s)]
                if not got:
                    continue
                nw = sum(x[4] for _, x in got)
                t0 = min(x[2] for _, x in got)
                span.append(max((x[3] - t0) & M32 for _, x in got))
                last = {}
                for y, x in got:
                    last[y] = max(last.get(y, 0.0), ((x[3] - t0) & M32) / CLK_MHZ)
                for y, v in last.items():
                    rows.setdefault(y, []).append(v)
            sp = statistics.median(span) if span else float("nan")
            rw = " ".join(f"{y}:{statistics.median(v):.1f}" for y, v in sorted(rows.items()))
            per.append(f"[{which} {size} B x {nw}: span {sp / CLK_MHZ:.2f} us, {sp / max(nw, 1):.2f} cycles a write, "
                       f"{nw * size / (sp / CLK_MHZ) / 1e3:.1f} GB/s; rows {rw}]")
        print(f"DRAM_WSMALL {arm:9s}: " + " ".join(per), flush=True)
    print(f"RESULT dram_wsmall: {len(arms)} arms on {len(chips)} chips", flush=True)
    for x in (res, w, out):
        ttnn.deallocate(x)
