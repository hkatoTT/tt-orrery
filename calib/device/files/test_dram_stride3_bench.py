"""DRAM requests of one 2 KB page at a page step, the cores starting together (orrery's DRAM model).
test_dram_stride_bench.py times each core's second run without a barrier: its writes finished their first runs from
5,000 to 65,000 cycles by the core's place, so the second runs met little contention. This bench puts a barrier before
each run (tests/kernels/dram_stride3_bench.cpp) and records each run's start and end, so an arm gives the cores' spread
and the span (the first start to the last end) under the same contention.

An arm: (mode, layout, m, cores, depth, noc). Cores: n1 = logical (0, 0); n2 / n4 / n8 = x 0..1 / 0..3 / 0..7 of row 0;
n16 = rows 0..1; n32 = rows 0..3 (x 0..7). Layouts of core c's 64 pages (2,048 bytes over the 8 banks, page p in bank
p mod 8 at the bank's offset (p div 8) x 2,048):
  rr  page c x 64 + i: every bank in turn (each bank's pages of a core one after another)
  bk  page b + 8 (k x 64 m + i m), b = c mod 8, k = c div 8: core c in bank b, its own stripe of the bank, request i
      m x 2 KB after the stripe's start (the bank-local stride m pages)
Modes: r reads (`depth` in flight), w writes (non-posted, one barrier at the end), m read then write back each page.

    DRAM_STRIDE3_JSON   every chip's records (JSON)
    DRAM_STRIDE3_ARMS   the arms (default all)

Prints "DRAM_STRIDE3" lines (per arm: cycles a request, the median over the cores and chips of run 1, and the span
of run 1 over the cores, the median over the chips) and a "RESULT" line.

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dram_stride3_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/dram_stride3_bench.cpp"
DIM = 8192
ROWS = 65536  # (1 GiB: 524,288 pages, the stripes of 4 cores a bank at m 256)
PAGE = 2048
CB = 0
COUNT = 64
M32 = 0xFFFFFFFF
MAGIC = 0xD530
MODES = {"r": 0, "w": 1, "m": 2}
CORESETS = {"n1": (1, 1), "n2": (2, 1), "n4": (4, 1), "n8": (8, 1), "n16": (8, 2), "n32": (8, 4)}


def _arms() -> dict:
    a = {}

    def add(mode, layout, m, cores, depth, noc=0):
        a[f"{mode}{layout}{m}_{cores}_d{depth}" + ("_noc1" if noc else "")] = (mode, layout, m, cores, depth, noc)

    for m in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256):
        add("r", "bk", m, "n8", 4)
    for m in (1, 8, 64, 256):
        add("r", "bk", m, "n8", 1)
    for m in (1, 64):
        add("r", "bk", m, "n1", 1)
    for m in (1, 8, 64):
        add("r", "bk", m, "n1", 4)
    for m in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        add("r", "bk", m, "n32", 4)
    for n in ("n1", "n8", "n32"):
        add("r", "rr", 1, n, 4)
    add("r", "rr", 1, "n32", 4, 1)
    for n in ("n1", "n2", "n4", "n8", "n16", "n32"):
        add("w", "rr", 1, n, 4)
    add("w", "rr", 1, "n32", 4, 1)
    add("w", "rr", 1, "n8", 4, 1)
    for m in (1, 8, 64):
        add("w", "bk", m, "n8", 4)
    for m in (1, 8, 64):
        add("w", "bk", m, "n32", 4)
    for m in (1, 64):
        add("w", "bk", m, "n1", 4)
    for m in (1, 64):
        add("m", "bk", m, "n8", 1)
    add("m", "bk", 1, "n32", 1)
    add("m", "rr", 1, "n32", 1)
    return a


ARMS = _arms()


def first_and_step(layout: str, m: int, c: int) -> tuple[int, int]:
    """Core c's first page and page step."""
    if layout == "rr":
        return c * COUNT, 1
    return c % 8 + 8 * (c // 8) * COUNT * m, 8 * m


def program(mesh, w, out, arm: str):
    mode, layout, m, cs, depth, noc = ARMS[arm]
    nx, ny = CORESETS[cs]
    acc = ttnn.TensorAccessorArgs(w).get_compile_time_args()
    a = list(ARMS).index(arm)
    cores = [ttnn.CoreCoord(x, y) for y in range(ny) for x in range(nx)]
    v = lambda c: mesh.worker_core_from_logical_core(c)  # noqa: E731
    v0, v1 = v(cores[0]), v(cores[-1])
    xs, ys = sorted((v0.x, v1.x)), sorted((v0.y, v1.y))
    # (the rectangle in the NoC's own corner order: NoC 0 from the low corner, NoC 1 from the high one)
    rect = [xs[0], ys[0], xs[1], ys[1]] if noc == 0 else [xs[1], ys[1], xs[0], ys[0]]
    rt = ttnn.RuntimeArgs()
    for c_i, c in enumerate(cores):
        first, step = first_and_step(layout, m, c_i)
        rt[c.x][c.y] = [w.buffer_address(), first, COUNT, step, MODES[mode], depth, out.buffer_address(),
                        a * 32 + c_i, len(cores), v0.x, v0.y] + rect  # fmt: skip
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL, core_ranges=crs, compile_time_args=[CB] + acc, runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1,
                                                 noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0),
    )  # fmt: skip
    cbs = [ttnn.CBDescriptor(
        total_size=5 * PAGE, core_ranges=crs,  # (4 data pages, the record in the 5th)
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.bfloat16, page_size=PAGE)],
    )]  # fmt: skip
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in (0, 1)]
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=sems, cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dram_stride3_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    assert mesh.dram_grid_size().x == 8
    rm, dram = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, ROWS, DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, len(ARMS) * 32, 16]), ttnn.uint32, rm, mesh, dram)
    pad = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 8, 16]), ttnn.uint32, rm, mesh, dram)
    arms = os.environ.get("DRAM_STRIDE3_ARMS", ",".join(ARMS)).split(",")
    assert all(a in ARMS for a in arms), arms
    print(f"DRAM_STRIDE3 {mesh.get_num_devices()} chips; {len(arms)} arms", flush=True)
    for arm in arms:
        ttnn.generic_op([pad, out], program(mesh, w, out, arm))
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64)[0, 0] & M32).tolist() for c in ttnn.get_device_tensors(out)]
    store, bad = {"arms": {}}, 0
    med = lambda x: statistics.median(x) if x else float("nan")  # noqa: E731
    for arm in arms:
        a = list(ARMS).index(arm)
        n = CORESETS[ARMS[arm][3]][0] * CORESETS[ARMS[arm][3]][1]
        per_chip = []
        for recs in chips:
            vals = []
            for c_i in range(n):
                r = recs[a * 32 + c_i]
                if r[0] != ((MAGIC << 16) | (a * 32 + c_i)):
                    bad += 1
                    continue
                vals.append([c_i] + [r[k] for k in (4, 5, 6, 7, 8, 9)])
            per_chip.append(vals)
        warm = [v[2] / COUNT for vals in per_chip for v in vals]
        # (run 1's span over the cores: the first start to the last end, the low words' differences)
        spans = [max((v[6] - min(u[5] for u in vals)) & M32 for v in vals) / COUNT for vals in per_chip if vals]
        store["arms"][arm] = {"arm": list(ARMS[arm]), "chips": per_chip}
        print(f"DRAM_STRIDE3 {arm:22s}: {med(warm):7.1f} cycles a request (median over cores and chips), "
              f"span {med(spans):7.1f}", flush=True)  # fmt: skip
    path = os.environ.get("DRAM_STRIDE3_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(store, f)
    print(f"RESULT dram_stride3: {len(arms)} arms on {len(chips)} chips; records missing {bad}", flush=True)
    for t in (w, out, pad):
        ttnn.deallocate(t)
