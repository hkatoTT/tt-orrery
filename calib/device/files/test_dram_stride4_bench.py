"""DRAM requests of one 2 KB page from cores starting together, by which cores send to which DRAM bank (orrery's NoC
links). test_dram_stride3_bench.py showed many cores' writes slower than orrery when two rows' traffic shares the DRAM
column's vertical links as well as each row's links (44 B a cycle on them on the device, 56 in orrery); here each arm
sends one row's / two rows' / one column's cores to one bank each, so that the traffic shares one link, or one endpoint,
or two saturated links in a row (NoC 0's routes from orrery's chip: bank 1's endpoint at the x = 0 column's row y = 2,
reached from row 0 along its row (east, round the torus) with no vertical hop; bank 5's at the x = 9 column, y = 3: row
0 east to x = 9 then one hop south, row 1 straight east).

The kernel is test_dram_stride3_bench.py's (tests/kernels/dram_stride3_bench.cpp: a barrier before each of two runs,
each run's start / end). An arm: (mode, depth, cores (a rectangle of logical cores), per-core bank or "rr", noc). Core c
(in the rectangle's order) sends 64 requests to its bank b, pages b + 8 (64 c + i) (its own 128 KB of the bank, in
order), or with "rr" pages 64 c + i (every bank in turn).

    DRAM_STRIDE4_JSON   every chip's records (JSON)
    DRAM_STRIDE4_ARMS   the arms (default all)

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dram_stride4_bench.py -s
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
ROWS = 16384  # (256 MiB: 131,072 pages)
PAGE = 2048
CB = 0
COUNT = 64
M32 = 0xFFFFFFFF
MAGIC = 0xD530
MODES = {"r": 0, "w": 1, "m": 2}

def _arms() -> dict:
    """name -> (mode, depth, (x0, y0, x1, y1) logical rectangle, banks: a bank a core in the rectangle's row-major
    order, or "rr", noc)."""
    a = {}
    R0, R01, C0 = (0, 0, 7, 0), (0, 0, 7, 1), (0, 0, 0, 3)
    a["w_c00_b1"] = ("w", 4, (0, 0, 0, 0), [1], 0)
    a["w_c00_b5"] = ("w", 4, (0, 0, 0, 0), [5], 0)
    a["w_r0_b1"] = ("w", 4, R0, [1] * 8, 0)
    a["w_r0_b5"] = ("w", 4, R0, [5] * 8, 0)
    a["w_r01_b1"] = ("w", 4, R01, [1] * 16, 0)
    a["w_r01_b5"] = ("w", 4, R01, [5] * 16, 0)
    a["w_r0b1_r1b5"] = ("w", 4, R01, [1] * 8 + [5] * 8, 0)
    a["w_r0b5_r1b1"] = ("w", 4, R01, [5] * 8 + [1] * 8, 0)
    a["w_c0_b5"] = ("w", 4, C0, [5] * 4, 0)
    a["w_c0_b1"] = ("w", 4, C0, [1] * 4, 0)
    a["w_r0_b15"] = ("w", 4, R0, [1, 5] * 4, 0)
    a["w_r01_b0"] = ("w", 4, R01, [0] * 16, 0)
    a["w_r0_rr"] = ("w", 4, R0, "rr", 0)
    a["w_r01_rr"] = ("w", 4, R01, "rr", 0)
    a["r_r0_b1"] = ("r", 4, R0, [1] * 8, 0)
    a["r_r01_b1"] = ("r", 4, R01, [1] * 16, 0)
    a["r_r01_b5"] = ("r", 4, R01, [5] * 16, 0)
    a["r_c0_b5"] = ("r", 4, C0, [5] * 4, 0)
    return a


ARMS = _arms()


def first_and_step(banks, c: int) -> tuple[int, int]:
    """Core c's first page and page step."""
    if banks == "rr":
        return c * COUNT, 1
    return banks[c] + 8 * COUNT * c, 8


def program(mesh, w, out, arm: str):
    mode, depth, (x0, y0, x1, y1), banks, noc = ARMS[arm]
    acc = ttnn.TensorAccessorArgs(w).get_compile_time_args()
    a = list(ARMS).index(arm)
    cores = [ttnn.CoreCoord(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    v = lambda c: mesh.worker_core_from_logical_core(c)  # noqa: E731
    v0, v1 = v(cores[0]), v(cores[-1])
    xs, ys = sorted((v0.x, v1.x)), sorted((v0.y, v1.y))
    # (the rectangle in the NoC's own corner order: NoC 0 from the low corner, NoC 1 from the high one)
    rect = [xs[0], ys[0], xs[1], ys[1]] if noc == 0 else [xs[1], ys[1], xs[0], ys[0]]
    rt = ttnn.RuntimeArgs()
    for c_i, c in enumerate(cores):
        first, step = first_and_step(banks, c_i)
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
def test_dram_stride4_bench(mesh_device):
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
    arms = os.environ.get("DRAM_STRIDE4_ARMS", ",".join(ARMS)).split(",")
    assert all(a in ARMS for a in arms), arms
    print(f"DRAM_STRIDE4 {mesh.get_num_devices()} chips; {len(arms)} arms", flush=True)
    for arm in arms:
        ttnn.generic_op([pad, out], program(mesh, w, out, arm))
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64)[0, 0] & M32).tolist() for c in ttnn.get_device_tensors(out)]
    store, bad = {"arms": {}}, 0
    med = lambda x: statistics.median(x) if x else float("nan")  # noqa: E731
    for arm in arms:
        a = list(ARMS).index(arm)
        x0, y0, x1, y1 = ARMS[arm][2]
        n = (x1 - x0 + 1) * (y1 - y0 + 1)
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
        print(f"DRAM_STRIDE4 {arm:22s}: {med(warm):7.1f} cycles a request (median over cores and chips), "
              f"span {med(spans):7.1f}", flush=True)  # fmt: skip
    path = os.environ.get("DRAM_STRIDE4_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(store, f)
    print(f"RESULT dram_stride4: {len(arms)} arms on {len(chips)} chips; records missing {bad}", flush=True)
    for t in (w, out, pad):
        ttnn.deallocate(t)
