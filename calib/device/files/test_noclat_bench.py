"""The NoC and DRAM latencies on Blackhole, measured on our own (for orrery's noc_issue / noc_hop /
dram_latency). tests/kernels/noclat_bench.cpp through ttnn.generic_op on one
core (logical (0, 0)) of every chip, as two programs: BRISC on NoC 0, then NCRISC on NoC 1. Each case: `reps`
transfers one at a time (each waits for its barrier), timed by the kernel on the chip's wall clock (AI clock cycles),
twice (the warm run reported). Cases:
  - 64-byte L1 reads from every core of row 0 and column 0 (the distance in hops; NoC 1 goes the other way round);
  - L1 reads of 16 / 64 / 256 / 2048 bytes from one core (the bytes' cost);
  - 64-byte L1 writes with their acks, and semaphore increments (atomics) with theirs, at a few distances;
  - 64-byte DRAM reads from every bank, back to back and after 2,000 idle cycles (the first word after idle), and
    2048-byte ones from bank 0.
Per case: cycles a transfer (median over the chips of the warm run's mean; the chips' range; the warm min / max).
No profiler, no model. Prints "NOCLAT" lines and a "RESULT" line.

    NOCLAT_REPS   transfers a case (default 64)
    NOCLAT_RISCS  "brisc,ncrisc" (default)
    NOCLAT_JSON   a path for every chip's records (JSON)

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_noclat_bench.py -s
"""

from __future__ import annotations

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

KERNEL = "tests/orrery_calib/kernels/noclat_bench.cpp"
KINDS = ["l1 read", "l1 write", "dram read", "atomic"]
SLOTS = 64
M32 = 0xFFFFFFFF


def cases(grid) -> list:
    """(name, kind, logical core or DRAM (bank, page), size, gap)."""
    out = [(f"read 64 B from ({x}, 0)", 0, (x, 0), 64, 0) for x in range(grid.x)]
    out += [(f"read 64 B from (0, {y})", 0, (0, y), 64, 0) for y in range(1, grid.y)]
    out += [(f"read 64 B from ({grid.x - 1}, {grid.y - 1})", 0, (grid.x - 1, grid.y - 1), 64, 0)]
    out += [(f"read {s} B from (6, 0)", 0, (6, 0), s, 0) for s in (16, 256, 2048)]
    out += [(f"write 64 B to ({x}, {y})", 1, (x, y), 64, 0) for x, y in ((1, 0), (6, 0), (grid.x - 1, 0), (0, 5))]
    out += [(f"atomic at ({x}, {y})", 3, (x, y), 4, 0) for x, y in ((1, 0), (grid.x - 1, 0), (0, grid.y - 1))]
    out += [(f"dram read 64 B bank {b}", 2, (b, 0), 64, 0) for b in range(8)]
    out += [(f"dram read 64 B bank {b} after 2000 idle", 2, (b, 1), 64, 2000) for b in (0, 3, 7)]
    out += [("dram read 2048 B bank 0", 2, (0, 4), 2048, 0)]
    assert len(out) <= SLOTS
    return out


def program(mesh, res, dram, risc: str, reps: int, key: int, grid):
    core = ttnn.CoreCoord(0, 0)
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    base = 0 if risc == "brisc" else SLOTS
    cs = cases(grid)
    args = [res.buffer_address(), base, 0 if risc == "brisc" else 1, dram.buffer_address(), len(cs)]
    for _, kind, where, size, gap in cs:
        if kind == 2:
            x, y = where
        else:
            v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*where))
            x, y = v.x, v.y
        args += [kind, x, y, size, reps, gap]
    rt = ttnn.RuntimeArgs()
    rt[0][0] = args
    config = ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0 if risc == "brisc" else ttnn.DataMovementProcessor.RISCV_1,
        noc=ttnn.NOC.NOC_0 if risc == "brisc" else ttnn.NOC.NOC_1,
    )
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
        compile_time_args=[0, key],  # (a program a RISC: generic_op's cache does not see the runtime args)
        runtime_args=rt,
        config=config,
    )
    cbs = [  # on every core: the area the probe reads and writes is this CB's, at the same address everywhere
        ttnn.CBDescriptor(
            total_size=16384 + 64,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)],
        )
    ]
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs), cs


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_noclat_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():  # (a device timeout fails the test)
            raise


def bench(mesh):
    reps = int(os.environ.get("NOCLAT_REPS", "64"))
    riscs = os.environ.get("NOCLAT_RISCS", "brisc,ncrisc").split(",")
    grid = mesh.compute_with_storage_grid_size()
    assert mesh.dram_grid_size().x == 8
    dram_mc = ttnn.DRAM_MEMORY_CONFIG
    rm = ttnn.ROW_MAJOR_LAYOUT
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 2 * SLOTS, 16]), ttnn.uint32, rm, mesh, dram_mc)
    # DRAM buffer: 8 banks x 256 pages of 64 bytes (16 KB bank-local each: a 2048-byte read from page 4 fits)
    dram = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 8 * 256, 16]), ttnn.uint32, rm, mesh, dram_mc)
    print(f"NOCLAT grid {grid.x}x{grid.y}, {reps} transfers a case, RISCs {riscs}, {mesh.get_num_devices()} chips; "
          f"the probe at logical (0, 0) = virtual {mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))}", flush=True)  # fmt: skip
    out = {"reps": reps, "riscs": {}}
    bad = 0
    for i, risc in enumerate(riscs):
        prog, cs = program(mesh, res, dram, risc, reps, 1 + i, grid)
        ttnn.generic_op([dram, res], prog)
        ttnn.synchronize_device(mesh)
        base = 0 if risc == "brisc" else SLOTS
        chips = []
        for chip in ttnn.get_device_tensors(res):
            rec = (ttnn.to_torch(chip).to(torch.int64)[0, 0] & M32).tolist()
            chips.append(rec[base : base + len(cs)])
        rows = []
        for c, (name, kind, where, size, gap) in enumerate(cs):
            recs = [ch[c] for ch in chips]
            ok = all(r[0] == ((0xC0D2 << 16) | c) for r in recs)
            bad += 0 if ok else 1
            per = [r[8] / reps for r in recs]
            rows.append({"name": name, "kind": KINDS[kind], "where": list(where), "size": size, "gap": gap,
                         "per_transfer": per, "cold": [r[7] / reps for r in recs], "min": [r[9] for r in recs],
                         "max": [r[10] for r in recs], "magic_ok": ok})  # fmt: skip
            med = statistics.median(per)
            print(f"NOCLAT {risc:6s} {name:34s}: {med:8.1f} cycles a transfer ({min(per):.1f}..{max(per):.1f} over "
                  f"chips; warm min {statistics.median(r[9] for r in recs):.0f}, max "
                  f"{statistics.median(r[10] for r in recs):.0f}){'' if ok else '  RECORD MISSING'}", flush=True)  # fmt: skip
        out["riscs"][risc] = rows
    path = os.environ.get("NOCLAT_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    print(f"RESULT noclat: {len(riscs)} RISCs x {len(cs)} cases on {mesh.get_num_devices()} chips; records missing {bad}",
          flush=True)
    for t in (res, dram):
        ttnn.deallocate(t)
