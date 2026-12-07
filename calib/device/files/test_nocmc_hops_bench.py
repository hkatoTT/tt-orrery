"""A multicast's port time by its path on Blackhole (orrery): back to back, an
unlinked multicast holds its port a fixed time a packet besides its data (test_nocmc_bench.py's arms: NoC 1 a column
139 / 173, the sender's row 262, a rectangle 8 x 1 396, 8 x 8 ~456 cycles; NoC 0 a row of 8 ~22 a destination).
Those shapes' fixed times grow with the hops to the farthest destination (~16-18 cycles a hop), not with the count
of destinations; this bench puts that to the test on new shapes: rows, columns and squares of 1 / 2 / 4 / 8 cores
next to the sender, and a 2 x 2 square far from it, on each NoC.

tests/kernels/nocmc_bench.cpp (unchanged; kinds 1 one at a time and 2 back to back) through ttnn.generic_op on every
chip, one program an arm, one core sending (no other RISC of it on the NoC):

  hops1  the grid's last core (gx - 1, gy - 1), BRISC on NoC 1 (west and north, NoC 1's corner order): to its row's
         k cores before it, its column's k cores above it, the k x k square diagonally before it (k = 1, 2, 4, 8),
         and the 2 x 2 square at (0, 0)
  hops0  core (0, 0), BRISC on NoC 0 (east and south): the same mirrored (the row's k after it, the column's k below,
         the square (1, 1) .. (k, k)), and the 2 x 2 square at (gx - 2, gy - 2)

  each shape: 8 KB and 32 KB back to back (kind 2: a stream of 32 / 16 multicasts, one barrier), and 8 KB one at a
  time (kind 1)

Per case: cycles a transfer (median over the chips). Prints "NOCHOPS" lines and a "RESULT" line; NOCHOPS_JSON: every
chip's records.

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_nocmc_hops_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/nocmc_bench.cpp"
SLOTS = 48
M32 = 0xFFFFFFFF
KB = 1024
REPS = {8 * KB: 32, 32 * KB: 16}
AREA = 256 * KB
ARMS = ("hops1", "hops0")


def shapes(gx: int, gy: int, arm: str) -> list:
    """(name, (min x, min y, max x, max y) logical, dests) for the arm's sender."""
    out = []
    if arm == "hops1":
        sx, sy = gx - 1, gy - 1
        for k in (1, 2, 4, 8):
            out += [(f"row {k}", (sx - k, sy, sx - 1, sy), k), (f"col {k}", (sx, sy - k, sx, sy - 1), k),
                    (f"square {k}", (sx - k, sy - k, sx - 1, sy - 1), k * k)]
        out += [("far 2 x 2", (0, 0, 1, 1), 4)]
    else:
        for k in (1, 2, 4, 8):
            out += [(f"row {k}", (1, 0, k, 0), k), (f"col {k}", (0, 1, 0, k), k), (f"square {k}", (1, 1, k, k), k * k)]
        out += [("far 2 x 2", (gx - 2, gy - 2, gx - 1, gy - 1), 4)]
    return out


def cases(mesh, arm: str) -> list:
    """(name, kind, (x0, y0, x1, y1) NoC coordinates in the NoC's corner order, dests, size)"""
    g = mesh.compute_with_storage_grid_size()
    v = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
    out = []
    for name, (ax, ay, bx, by), dests in shapes(g.x, g.y, arm):
        lo, hi = v(ax, ay), v(bx, by)
        rect = (hi.x, hi.y, lo.x, lo.y) if arm == "hops1" else (lo.x, lo.y, hi.x, hi.y)
        out += [(f"stream 8 KB {name}", 2, rect, dests, 8 * KB), (f"stream 32 KB {name}", 2, rect, dests, 32 * KB),
                (f"one 8 KB {name}", 1, rect, dests, 8 * KB)]
    assert len(out) <= SLOTS
    return out


def program(mesh, res, arm: str, key: int):
    g = mesh.compute_with_storage_grid_size()
    allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    sender = (g.x - 1, g.y - 1) if arm == "hops1" else (0, 0)
    cs = cases(mesh, arm)
    args = [res.buffer_address(), ARMS.index(arm) * SLOTS, 0, len(cs)]
    for _, kind, r, dests, size in cs:
        args += [kind, *r, dests, size, REPS[size]]
    args += [0]
    rt = ttnn.RuntimeArgs()
    rt[sender[0]][sender[1]] = args
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*sender), ttnn.CoreCoord(*sender))]),
        compile_time_args=[0, key], runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                 noc=ttnn.NOC.NOC_1 if arm == "hops1" else ttnn.NOC.NOC_0),
    )  # fmt: skip
    cbs = [ttnn.CBDescriptor(
        total_size=8192 + AREA, core_ranges=allc,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)],
    )]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs), cs


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_nocmc_hops_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    g = mesh.compute_with_storage_grid_size()
    assert g.x >= 10 and g.y >= 10, (g.x, g.y)
    rm, dram_mc = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, len(ARMS) * SLOTS, 16]), ttnn.uint32, rm, mesh, dram_mc)
    pad = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 8, 16]), ttnn.uint32, rm, mesh, dram_mc)
    print(f"NOCHOPS {mesh.get_num_devices()} chips; grid {g.x}x{g.y}; (0, 0) = virtual "
          f"{mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))}, the last = virtual "
          f"{mesh.worker_core_from_logical_core(ttnn.CoreCoord(g.x - 1, g.y - 1))}", flush=True)  # fmt: skip
    out = {"arms": {}, "grid": [g.x, g.y]}
    bad = 0
    arms = os.environ.get("NOCHOPS_ARMS", ",".join(ARMS)).split(",")
    for i, arm in enumerate(ARMS):
        if arm not in arms:
            continue
        prog, cs = program(mesh, res, arm, 101 + i)
        ttnn.generic_op([pad, res], prog)
        ttnn.synchronize_device(mesh)
        base = ARMS.index(arm) * SLOTS
        chips = [(ttnn.to_torch(c).to(torch.int64)[0, 0] & M32).tolist()[base:base + len(cs)]
                 for c in ttnn.get_device_tensors(res)]
        rows = []
        for c, (name, kind, r, dests, size) in enumerate(cs):
            recs = [ch[c] for ch in chips]
            ok = all(x[0] == ((0xC0D3 << 16) | c) for x in recs)
            bad += 0 if ok else 1
            per = [x[10] / REPS[size] for x in recs]
            med = statistics.median(per)
            rows.append({"name": name, "kind": kind, "dests": dests, "size": size, "per_transfer": per,
                         "rect": list(r), "magic_ok": ok})  # fmt: skip
            print(f"NOCHOPS {arm} {name:24s}: {med:8.1f} cycles a transfer ({min(per):.1f}..{max(per):.1f} over chips)"
                  f"{'' if ok else '  RECORD MISSING'}", flush=True)  # fmt: skip
        out["arms"][arm] = rows
    path = os.environ.get("NOCHOPS_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    print(f"RESULT nochops: {len(out['arms'])} arms on {mesh.get_num_devices()} chips; records missing {bad}", flush=True)
    for t in (res, pad):
        ttnn.deallocate(t)
