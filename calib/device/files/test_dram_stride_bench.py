"""DRAM requests of one 2 KB page at a page step, read / write / read-then-write-back (orrery's DRAM model):
whether a scattered page costs more than a streamed one. A small dense model's paged KV cache
update (paged_update_cache: 32 cores, each reads its users' cache tiles one at a time, rewrites one row, writes them
back) takes 21.9 us on the device and 10.1 us on orrery, which books it on 4 DRAM channels 83 % busy as if streamed.

tests/kernels/dram_stride_bench.cpp through ttnn.generic_op on every chip, one program an arm: 32 cores (logical
x 0-7, y 0-3), NCRISC NoC 0, core c's request i to page first(c) + i step of a bf16 tile tensor ([16384, 8192],
2,048-byte pages over the 8 banks), 64 requests a core, every core its own pages: step 1 core c's 64 pages one
after another (c 64 on), else core c in bank c mod 8, its own stripe of the bank (the 4 cores of a bank one stripe
after another: when the cores' pages overlapped, the writes came out at 870 GB/s). Steps: 1 (the pages round the banks:
each bank's pages in turn), 8 (one bank, its pages one after another), 64 (one bank, every 8th page: 16 KB apart), 512
(128 KB apart). Modes: r reads 4 in flight, w posted writes, m read then write back each page (one at a time, as
update_cache). Each kernel runs twice and times the second on the wall clock; a record a core into a DRAM result tensor.

    DRAM_STRIDE_JSON   every chip's records (JSON)
    DRAM_STRIDE_ARMS   the arms (default all: r1 r8 r64 r512 w1 w8 w64 w512 m1 m8 m64 m512)

Prints "DRAM_STRIDE" lines (per arm: cycles a request, the median over the cores and chips, and the slowest core's
median) and a "RESULT" line.

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dram_stride_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/dram_stride_bench.cpp"
DIM = 8192
ROWS = 16384  # (131,072 pages, the stripes of step 512)
PAGE = 2048
CB = 0
NX, NY = 8, 4  # (32 cores, as update_cache's)
COUNT = 64
DEPTH = {0: 4, 1: 4, 2: 1}
MODES = {"r": 0, "w": 1, "m": 2}
ARMS = {f"{m}{s}": (MODES[m], s) for m in "rwm" for s in (1, 8, 64, 512)}
M32 = 0xFFFFFFFF
MAGIC = 0xD510


def first_page(c: int, step: int) -> int:
    """Core c's first page: its own pages, none another core's."""
    if step == 1:
        return c * COUNT
    return c % 8 + 8 * (c // 8) * COUNT * (step // 8)


def program(w, out, arm: str, key: int):
    mode, step = ARMS[arm]
    acc = ttnn.TensorAccessorArgs(w).get_compile_time_args()
    a = list(ARMS).index(arm)
    cores = [ttnn.CoreCoord(x, y) for y in range(NY) for x in range(NX)]
    rt = ttnn.RuntimeArgs()
    for c_i, c in enumerate(cores):
        rt[c.x][c.y] = [w.buffer_address(), first_page(c_i, step), COUNT, step, mode, DEPTH[mode], out.buffer_address(),
                        a * NX * NY + c_i]  # fmt: skip
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL, core_ranges=crs, compile_time_args=[CB] + acc, runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
    )  # fmt: skip
    cbs = [ttnn.CBDescriptor(
        total_size=5 * PAGE, core_ranges=crs,  # (4 data pages, the record in the 5th)
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.bfloat16, page_size=PAGE)],
    )]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dram_stride_bench(mesh_device):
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
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, len(ARMS) * NX * NY, 16]), ttnn.uint32, rm, mesh, dram)
    pad = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 8, 16]), ttnn.uint32, rm, mesh, dram)
    arms = os.environ.get("DRAM_STRIDE_ARMS", ",".join(ARMS)).split(",")
    assert all(a in ARMS for a in arms), arms
    print(f"DRAM_STRIDE {mesh.get_num_devices()} chips; arms {','.join(arms)}", flush=True)
    for arm in arms:
        ttnn.generic_op([pad, out], program(w, out, arm, list(ARMS).index(arm)))
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64)[0, 0] & M32).tolist() for c in ttnn.get_device_tensors(out)]
    store, bad = {"arms": {}}, 0
    for arm in arms:
        a = list(ARMS).index(arm)
        per_chip = []
        for recs in chips:
            vals = []
            for c_i in range(NX * NY):
                r = recs[a * NX * NY + c_i]
                if r[0] != ((MAGIC << 16) | (a * NX * NY + c_i)):
                    bad += 1
                    continue
                vals.append([c_i, r[4], r[5]])
            per_chip.append(vals)
        warm = [v[2] / COUNT for vals in per_chip for v in vals]
        worst = [max(v[2] for v in vals) / COUNT for vals in per_chip if vals]
        med = lambda x: statistics.median(x) if x else float("nan")  # noqa: E731
        store["arms"][arm] = {"mode": ARMS[arm][0], "step": ARMS[arm][1], "chips": per_chip}
        print(f"DRAM_STRIDE {arm:5s}: {med(warm):7.1f} cycles a request (median over cores and chips), slowest core "
              f"{med(worst):7.1f}", flush=True)  # fmt: skip
    path = os.environ.get("DRAM_STRIDE_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(store, f)
    print(f"RESULT dram_stride: {len(arms)} arms on {len(chips)} chips; records missing {bad}", flush=True)
    for t in (w, out, pad):
        ttnn.deallocate(t)
