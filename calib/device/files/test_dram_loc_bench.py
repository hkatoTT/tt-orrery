"""Small DRAM reads by core location (orrery's NoC / DRAM model).
decode_prepare's readers (one build of the kernel, in a captured 32-chip decode step) read 64-512 B pieces of
interleaved tensors (page ids crossing the 8 banks), a few dozen to a read barrier: the upper half of the grid (logical
rows 0..4) on BRISC / NoC 0, the lower half (rows 5..9) on NCRISC / NoC 1, at once. On the device their time to the
barrier depends on the core's column much more than in orrery (17.7k..26.3k cycles a core). Here those reads
alone, every column of the grid reading at once, by NoC (0, 1, the split of the op), page size and load.

The kernel is test_dram_many_bench.py's (kernels/dram_many_bench.cpp): core k reads `count` blocks, block j = `nb`
reads of pages first + j jstep + c cstep (c < nb) back to back, one read barrier, then `gap` cycles of spin; a record
(t0, t1, the blocks' barrier waits summed / longest / shortest / first / last, the core's NoC x / y) in an L1 tensor's
shard of each core, slot = the arm's index.

An arm: (dtype, rectangle of logical cores (x0, y0, x1, y1), nb, cstep, jstep, count, gap, first, noc). dtype "r<b>":
a row-major uint32 tensor of b-byte pages. noc 0: RISCV_0 (BRISC) on NoC 0; 1: RISCV_1 (NCRISC) on NoC 1; "s<r>":
the op's split, rows < r on BRISC / NoC 0 and rows >= r on NCRISC / NoC 1 (two kernels, one record slot). first "own":
core k at k count jstep (every core's first read in bank 0: the cores' reads sweep the banks together); "rot": the same
+ k mod 8 (core k starts in bank k mod 8, as the op's cores start at different channel tiles).

    DRAM_LOC_JSON   every chip's records (gzip JSON, the layout of test_dram_many_bench.py's: orrery's
                    tools/orrery_dramread.py --device reads it)
    DRAM_LOC_ARMS   the arms (default all)

Run (a device test): ORRERY_DEVICE_TEST=1 pytest test_dram_loc_bench.py -s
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

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "dram_many_bench.cpp")
NPAGES = 262144  # (each "r<b>" tensor's pages: one row of b bytes a page)
WROWS, WCOLS = 2048, 512  # (the kernel's write tensor: unused here, nw 0)
CB = 0
NBMIN = 8
M32 = 0xFFFFFFFF
MAGIC = 0xD5A0
CLK_MHZ = 1350.0
PAGE = {f"r{b}": b for b in (64, 256, 512)}


def _arms() -> dict:
    R120, UP, LO, ROW0, ROW9 = (0, 0, 11, 9), (0, 0, 11, 4), (0, 5, 11, 9), (0, 0, 11, 0), (0, 9, 11, 9)
    a = {}
    #                    dtype  rect  nb cstep jstep count gap first noc
    a["L512n0"] = ("r512", R120, 8, 1, 8, 32, 0, "rot", 0)  # every core on NoC 0, 8 banks a block
    a["L512n1"] = ("r512", R120, 8, 1, 8, 32, 0, "rot", 1)  # every core on NoC 1
    a["L512sp"] = ("r512", R120, 8, 1, 8, 32, 0, "rot", "s5")  # the op's split: rows 0..4 NoC 0, rows 5..9 NoC 1
    a["L512up"] = ("r512", UP, 8, 1, 8, 32, 0, "rot", 0)  # the split's NoC 0 half alone
    a["L512lo"] = ("r512", LO, 8, 1, 8, 32, 0, "rot", 1)  # its NoC 1 half alone
    a["L512spg"] = ("r512", R120, 8, 1, 8, 32, 3000, "rot", "s5")  # the split, 3,000 cycles between a core's blocks
    a["L512spw"] = ("r512", R120, 8, 1, 8, 32, 0, "own", "s5")  # the split, the cores' reads sweeping the banks together
    a["L64n0"] = ("r64", R120, 16, 1, 16, 64, 0, "rot", 0)  # 64 B reads, 16 a block (each bank twice)
    a["L64n1"] = ("r64", R120, 16, 1, 16, 64, 0, "rot", 1)
    a["L64sp"] = ("r64", R120, 16, 1, 16, 64, 0, "rot", "s5")
    a["L256sp"] = ("r256", R120, 8, 1, 8, 32, 0, "rot", "s5")
    a["L512r0"] = ("r512", ROW0, 8, 1, 8, 32, 0, "rot", 0)  # one row's 12 cores (light load), NoC 0
    a["L512r9"] = ("r512", ROW9, 8, 1, 8, 32, 0, "rot", 1)  # the last row's, NoC 1
    a["L64r0"] = ("r64", ROW0, 16, 1, 16, 64, 0, "rot", 0)
    return a


ARMS = _arms()


def first_of(mode: str, k: int, count: int, jstep: int) -> int:
    if mode == "own":
        return k * count * jstep
    assert mode == "rot"
    return k * count * jstep + k % 8


def program(tensors, wt, rec: int, arm: str, slot: int):
    dt, (x0, y0, x1, y1), nb, cstep, jstep, count, gap, fmode, noc = ARMS[arm]
    w = tensors[dt]
    acc = ttnn.TensorAccessorArgs(w).get_compile_time_args() + ttnn.TensorAccessorArgs(wt).get_compile_time_args()
    cores = [ttnn.CoreCoord(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    if isinstance(noc, str):  # (the op's split at row r: two kernels on two rectangles)
        r = int(noc[1:])
        parts = [((x0, y0, x1, r - 1), ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
                 ((x0, r, x1, y1), ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1)]  # fmt: skip
    elif noc == 1:
        parts = [((x0, y0, x1, y1), ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1)]
    else:
        parts = [((x0, y0, x1, y1), ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0)]
    kernels, cbs = [], []
    for (px0, py0, px1, py1), proc, nocv in parts:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(px0, py0), ttnn.CoreCoord(px1, py1))])
        rt = ttnn.RuntimeArgs()
        for k, c in enumerate(cores):
            if not (px0 <= c.x <= px1 and py0 <= c.y <= py1):
                continue
            first = first_of(fmode, k, count, jstep)
            last = first + (count - 1) * jstep + (nb - 1) * cstep
            assert last < NPAGES, (arm, k, last)
            rt[c.x][c.y] = [w.buffer_address(), first, count, nb, cstep, jstep, gap, rec, slot,
                            wt.buffer_address(), 0, 0, 16, 64, 0, 0]  # fmt: skip
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=crs, compile_time_args=[CB, slot] + acc, runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=nocv),
        ))  # fmt: skip
        cbs.append(ttnn.CBDescriptor(
            total_size=max(NBMIN, nb) * PAGE[dt], core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.uint32, page_size=PAGE[dt])],
        ))  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dram_loc_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    assert gx >= 12 and gy >= 10, (gx, gy)
    assert mesh.dram_grid_size().x == 8
    arms = os.environ.get("DRAM_LOC_ARMS", ",".join(ARMS)).split(",")
    assert all(a in ARMS for a in arms), arms
    nrec = len(ARMS)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    spec = ttnn.ShardSpec(crs, [nrec, 16], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * nrec, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    tensors = {}
    for d in sorted({ARMS[a][0] for a in arms}):
        tensors[d] = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, NPAGES, PAGE[d] // 4]), ttnn.uint32,
                                                    ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    wt = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, WROWS, WCOLS]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                        ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"DRAM_LOC order {','.join(arms)}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at L1 {rec:#x}",
          flush=True)  # fmt: skip
    for arm in arms:
        ttnn.generic_op([tensors[ARMS[arm][0]], res], program(tensors, wt, rec, arm, list(ARMS).index(arm)))
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, nrec, 16) for c in ttnn.get_device_tensors(res)]
    path = os.environ.get("DRAM_LOC_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump({"arms": arms, "all_arms": list(ARMS), "grid": [gx, gy], "clk_mhz": CLK_MHZ, "partners": {},
                       "kernels": {a: [ARMS[a][0], list(ARMS[a][1])] + list(ARMS[a][2:]) for a in arms},
                       "recs": torch.stack(chips).tolist()}, f)  # fmt: skip
    bad = 0
    for arm in arms:
        slot = list(ARMS).index(arm)
        x0, y0, x1, y1 = ARMS[arm][1]
        count = ARMS[arm][5]
        spans, waits = [], []
        for recs in chips:
            rs = []
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    r = recs[y * gx + x][slot].tolist()
                    if r[0] != ((MAGIC << 16) | slot):
                        bad += 1
                        continue
                    rs.append(r)
            if rs:
                t0 = min(r[4] for r in rs)
                spans.append(max((r[5] - t0) & M32 for r in rs) / CLK_MHZ)
                waits.extend(r[6] / count for r in rs)
        med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
        print(f"DRAM_LOC {arm:8s}: span {med(spans):8.2f} us (median over chips), block wait {med(waits):7.1f} "
              f"cycles (median over cores and chips)", flush=True)  # fmt: skip
    print(f"RESULT dram_loc: {len(arms)} arms on {len(chips)} chips; records missing {bad}", flush=True)
    for t in list(tensors.values()) + [res, wt]:
        ttnn.deallocate(t)
