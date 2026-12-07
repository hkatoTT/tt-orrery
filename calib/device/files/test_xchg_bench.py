"""Many cores writing to one at once, measured on our own (for orrery): each item the
experts op's gate | up grid row swaps its fp32 partials (gu_ctrl.cpp before GC-PIN: each of the row's 8 cores writes
8 KB to every core of the row, itself too, raises the 7 others' arrival semaphore and waits for theirs; BRISC on NoC 1),
and orrery's wait for them is ~0.17 of the device's. tests/kernels/xchg_bench.cpp through ttnn.generic_op on every chip,
BRISC on NoC 1 as the op, three programs:
  one     core logical (0, 0) alone: its writes to the 8 cores (0 .. 7, 0) of its row, 2 / 8 / 32 KB each, the barrier
          (its out port to 8 destinations)
  row     the 8 cores (x, 0) at once: the swap of 8 KB (as the op), then a gather: 7 of them write 8 KB to (0, 0)
  grid    the 64 cores (x, y), x, y = 0 .. 7: each grid row swaps 8 KB within itself at once (as the op's 8 rows)
With XCHG_SMALL=1 two other programs: row_s (the row's swaps of 1 / 2 / 4 KB) and grid_s (the 64 cores' swaps of 2 KB).
Each case: `items` items (32 for the swaps), twice (the warm pass reported). Per case: cycles an item (median over the
cores and the chips), split into the writes with their barrier and the wait for the others' semaphores. Prints "XCHG"
lines and a "RESULT" line.

    XCHG_JSON   a path for every chip's records (JSON)

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_xchg_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/xchg_bench.cpp"
M32 = 0xFFFFFFFF
KB = 1024
T = 8
AREA = T * 32 * KB
# arm: (cores, cases (kind, size, items), DRAM slot base); kinds 0 swap, 1 send, 2 gather
ARMS = {
    "one": ([(0, 0)], [(1, 2 * KB, 32), (1, 8 * KB, 32), (1, 32 * KB, 8)], 0),
    "row": ([(x, 0) for x in range(T)], [(0, 8 * KB, 32), (2, 8 * KB, 32)], 8),
    "grid": ([(x, y) for y in range(T) for x in range(T)], [(0, 8 * KB, 32)], 32),
}
SLOTS = 96
KIND = {0: "swap", 1: "send", 2: "gather"}
# XCHG_SMALL=1: in place of the arms above, the row's and the 8 x 8 grid's swaps
# with 1 / 2 / 4 KB writes (orrery's noc_link_buffer: whether a 2 KB packet holds the links behind it as a wormhole)
if os.environ.get("XCHG_SMALL") == "1":
    ARMS = {
        "row_s": ([(x, 0) for x in range(T)], [(0, 1 * KB, 32), (0, 2 * KB, 32), (0, 4 * KB, 32)], 0),
        "grid_s": ([(x, y) for y in range(T) for x in range(T)], [(0, 2 * KB, 32)], 24),
    }


def program(mesh, res, arm: str, key: int):
    cores, cases, base = ARMS[arm]
    v = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
    rt = ttnn.RuntimeArgs()
    for x, y in cores:
        cid = y * T + x if arm.startswith("grid") else x
        row = [v(c, y) for c in range(T)]  # the core's grid row: peer c is (c, y), the core itself peer x
        args = [res.buffer_address(), base, cid, len(cases), x, T]
        for p in row:
            args += [p.x, p.y]
        for kind, size, items in cases:
            args += [kind, size, items]
        rt[x][y] = args
    xs, ys = sorted({x for x, _ in cores}), sorted({y for _, y in cores})
    where = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(xs[0], ys[0]), ttnn.CoreCoord(xs[-1], ys[-1]))])
    rect8 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(T - 1, T - 1))])
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL, core_ranges=where,
        compile_time_args=[0, key],  # (a program an arm: generic_op's cache does not see the runtime args)
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
    )  # fmt: skip
    cbs = [  # on the 8 x 8 cores: the records and the area, at the same address everywhere
        ttnn.CBDescriptor(
            total_size=8192 + AREA, core_ranges=rect8,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)],
        )
    ]  # fmt: skip
    sems = [ttnn.SemaphoreDescriptor(id=k, core_ranges=rect8, initial_value=0) for k in range(len(cases))]
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=sems, cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_xchg_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():  # (a device timeout fails the test)
            raise


def bench(mesh):
    rm, dram_mc = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, SLOTS, 16]), ttnn.uint32, rm, mesh, dram_mc)
    # (generic_op takes an input and an output: an unused one in front of the records)
    pad = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 8, 16]), ttnn.uint32, rm, mesh, dram_mc)
    print(f"XCHG {mesh.get_num_devices()} chips; core logical (0, 0) = virtual "
          f"{mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))}", flush=True)  # fmt: skip
    out = {"arms": {}}
    bad = 0
    for i, arm in enumerate(ARMS):
        cores, cases, base = ARMS[arm]
        ttnn.generic_op([pad, res], program(mesh, res, arm, 1 + i))
        ttnn.synchronize_device(mesh)
        chips = [(ttnn.to_torch(c).to(torch.int64)[0, 0] & M32).tolist() for c in ttnn.get_device_tensors(res)]
        rows = []
        for k, (kind, size, items) in enumerate(cases):
            recs = []  # every chip's every core's record of case k
            for ch in chips:
                for x, y in cores:
                    cid = y * T + x if arm.startswith("grid") else x
                    recs.append(ch[base + cid * len(cases) + k])
            ok = all(r[0] == ((0xC0D5 << 16) | k) for r in recs)
            bad += 0 if ok else 1
            # (the gather: peer 0 waits, the others send; report the receiver's items and the senders' writes)
            recv = [r for r in recs if kind != 2 or r[5] == 0]
            send = [r for r in recs if kind != 2 or r[5] != 0]
            item = statistics.median(r[8] / items for r in recv)
            wsend = statistics.median(r[6] / items for r in send)
            wait = statistics.median(r[7] / items for r in recv)
            mx = max(r[9] for r in recv)
            byt = (T if kind != 2 else T - 1) * size
            rows.append({"kind": KIND[kind], "size": size, "items": items, "item": [r[8] / items for r in recs],
                         "send": [r[6] / items for r in recs], "wait": [r[7] / items for r in recs],
                         "max": [r[9] for r in recs], "min": [r[10] for r in recs], "j": [r[5] for r in recs],
                         "core": [r[14] for r in recs], "magic_ok": ok})  # fmt: skip
            print(f"XCHG {arm:5s} {KIND[kind]:6s} {size // KB:3d} KB x {T if kind != 2 else T - 1}: {item:8.1f} cycles an "
                  f"item (writes + barrier {wsend:7.1f}, wait {wait:7.1f}; worst item {mx}), {byt / max(item, 1e-9):5.1f} B/c a "
                  f"{'receiver' if kind == 2 else 'core'}{'' if ok else '  RECORD MISSING'}", flush=True)  # fmt: skip
        out["arms"][arm] = rows
    path = os.environ.get("XCHG_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    print(f"RESULT xchg: {len(ARMS)} arms on {mesh.get_num_devices()} chips; records missing {bad}", flush=True)
    for t in (res, pad):
        ttnn.deallocate(t)
