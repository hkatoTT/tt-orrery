"""decode_prepare's reader bursts alone (orrery's NoC / DRAM model). In a captured
32-chip decode step (chip 0, one enqueue) decode_prepare's 96 reader cores each issue,
a unit, 64 DRAM reads (4 groups of 2 x 512 B + 10 x 256 B + 4 x 64 B: two groups to one bank, two to the next) and one
barrier; each core reads one bank pair ((0, 1), (2, 3): the west DRAM column; (4, 5), (6, 7): the east), 24 cores a pair;
the upper rows (logical 0..4) on BRISC with NoC 1, the lower rows (5..9) on NCRISC with NoC 0. On the device their time
to the barrier depends on the core's place much more than in orrery (17.7k..26.3k cycles a core). Here those
bursts alone (kernels/dram_dp_bench.cpp), the op's cores and bank pairs (PAIRS, taken from that capture's NoC log),
by NoC, half, load, spacing of the pages and the pairs' assignment.

An arm: (cores, pairs, nocs, pstride, count, gap). cores "dp": the op's 96 reader cores, "up" / "lo" its upper / lower
half, "r0" / "r9" one row, "p01" the cores of bank pair (0, 1); pairs "dp" (the op's) or "rot" (the k-th core in row
order pair k mod 4); nocs "op" (upper NoC 1, lower NoC 0), "n0", "n1", "sw" (upper NoC 0, lower NoC 1). The upper rows
run on RISCV_0 (BRISC), the lower on RISCV_1 (NCRISC), as the op. pstride: bank pages between a group's reads.

    DRAM_DP_JSON   every chip's records (gzip JSON, the layout of test_dram_many_bench.py's)
    DRAM_DP_ARMS   the arms (default all)

Run (a device test): ORRERY_DEVICE_TEST=1 pytest test_dram_dp_bench.py -s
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

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "dram_dp_bench.cpp")
NPAGES = 2097152  # (512 B pages, 1 GiB: 262,144 a bank)
CB = 0
M32 = 0xFFFFFFFF
MAGIC = 0xD5A0
CLK_MHZ = 1350.0
# logical core "x,y" -> its bank pair's first bank (a captured 32-chip decode step: chip 0, decode_prepare's readers)
PAIRS = {tuple(map(int, kv.split(":")[0].split(","))): int(kv.split(":")[1]) for kv in "0,0:0 1,0:6 3,0:0 4,0:6 5,0:6 6,0:0 7,0:0 8,0:6 10,0:0 11,0:6 0,1:2 1,1:4 2,1:4 3,1:2 5,1:4 6,1:2 7,1:2 8,1:4 9,1:4 10,1:2 0,2:0 1,2:6 2,2:6 3,2:0 4,2:0 5,2:6 7,2:0 8,2:6 9,2:6 10,2:0 0,3:2 2,3:4 3,3:2 4,3:2 5,3:4 6,3:4 7,3:2 9,3:4 10,3:2 0,4:0 1,4:0 2,4:6 4,4:0 5,4:6 6,4:6 7,4:0 8,4:0 9,4:6 0,5:2 1,5:2 2,5:4 3,5:4 4,5:2 6,5:4 7,5:2 8,5:2 9,5:4 10,5:4 1,6:0 2,6:6 3,6:6 4,6:0 5,6:0 6,6:6 8,6:0 9,6:6 10,6:6 0,7:4 1,7:2 3,7:4 4,7:2 5,7:2 6,7:4 7,7:4 8,7:2 10,7:4 0,8:6 1,8:0 2,8:0 3,8:6 5,8:0 6,8:6 7,8:6 8,8:0 9,8:0 10,8:6 0,9:4 1,9:2 2,9:2 3,9:4 4,9:4 5,9:2 7,9:4 8,9:2 9,9:2 10,9:4".split()}


def _arms() -> dict:
    a = {}
    #                 cores  pairs  nocs pstride count gap
    a["DP"] = ("dp", "dp", "op", 1, 8, 0)  # the op's form
    a["DPs64"] = ("dp", "dp", "op", 64, 8, 0)  # a group's reads 64 bank pages (32 KB) apart
    a["DPup"] = ("up", "dp", "op", 1, 8, 0)  # the upper half alone (NoC 1)
    a["DPlo"] = ("lo", "dp", "op", 1, 8, 0)  # the lower half alone (NoC 0)
    a["DPn1"] = ("dp", "dp", "n1", 1, 8, 0)  # every core on NoC 1
    a["DPn0"] = ("dp", "dp", "n0", 1, 8, 0)  # every core on NoC 0
    a["DPsw"] = ("dp", "dp", "sw", 1, 8, 0)  # the NoCs swapped
    a["DPg"] = ("dp", "dp", "op", 1, 8, 4000)  # 4,000 cycles between a core's blocks
    a["DPr0"] = ("r0", "dp", "op", 1, 8, 0)  # row 0 alone (NoC 1)
    a["DPr9"] = ("r9", "dp", "op", 1, 8, 0)  # row 9 alone (NoC 0)
    a["DProt"] = ("dp", "rot", "op", 1, 8, 0)  # the pairs dealt in row order
    a["DPp01"] = ("p01", "dp", "op", 1, 8, 0)  # bank pair (0, 1)'s 24 cores alone
    # one block only: every core's one burst, all starting together and
    # nothing after it, as a decode step's decode_prepare issues it (a core of the 8-block arms that finishes early
    # starts its next block and holds back the others' first)
    a["DP1"] = ("dp", "dp", "op", 1, 1, 0)
    a["DPup1"] = ("up", "dp", "op", 1, 1, 0)
    a["DPlo1"] = ("lo", "dp", "op", 1, 1, 0)
    a["DPsw1"] = ("dp", "dp", "sw", 1, 1, 0)
    a["DPn11"] = ("dp", "dp", "n1", 1, 1, 0)
    a["DPn01"] = ("dp", "dp", "n0", 1, 1, 0)
    a["DPs641"] = ("dp", "dp", "op", 64, 1, 0)
    a["DPp011"] = ("p01", "dp", "op", 1, 1, 0)
    return a


ARMS = _arms()


def cores_of(sel: str) -> list:
    cs = sorted(PAIRS, key=lambda c: (c[1], c[0]))
    if sel == "up":
        return [c for c in cs if c[1] < 5]
    if sel == "lo":
        return [c for c in cs if c[1] >= 5]
    if sel == "r0":
        return [c for c in cs if c[1] == 0]
    if sel == "r9":
        return [c for c in cs if c[1] == 9]
    if sel == "p01":
        return [c for c in cs if PAIRS[c] == 0]
    assert sel == "dp"
    return cs


def program(t, rec: int, arm: str, slot: int):
    sel, pmode, nocs, pstride, count, gap = ARMS[arm]
    acc = ttnn.TensorAccessorArgs(t).get_compile_time_args()
    order = sorted(PAIRS, key=lambda c: (c[1], c[0]))
    cores = cores_of(sel)
    kernels, cbs = [], []
    for upper in (True, False):
        part = [c for c in cores if (c[1] < 5) == upper]
        if not part:
            continue
        n1 = {"op": upper, "n0": False, "n1": True, "sw": not upper}[nocs]
        proc = ttnn.DataMovementProcessor.RISCV_0 if upper else ttnn.DataMovementProcessor.RISCV_1
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in part])
        rt = ttnn.RuntimeArgs()
        for x, y in part:
            k = order.index((x, y))
            b0 = PAIRS[(x, y)] if pmode == "dp" else 2 * (k % 4)
            base = k * 32 * pstride
            assert (base + 31 * pstride) * 8 + b0 + 1 < NPAGES, (arm, k)
            rt[x][y] = [t.buffer_address(), base, count, b0, b0 + 1, pstride, gap, rec, slot]
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=crs, compile_time_args=[CB, slot] + acc, runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=ttnn.NOC.NOC_1 if n1 else ttnn.NOC.NOC_0),
        ))  # fmt: skip
        cbs.append(ttnn.CBDescriptor(
            total_size=64 * 512, core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.uint32, page_size=512)],
        ))  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dram_dp_bench(mesh_device):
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
    arms = os.environ.get("DRAM_DP_ARMS", ",".join(ARMS)).split(",")
    assert all(a in ARMS for a in arms), arms
    nrec = len(ARMS)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    spec = ttnn.ShardSpec(crs, [nrec, 16], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * nrec, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, NPAGES, 128]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                       ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"DRAM_DP order {','.join(arms)}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at L1 {rec:#x}",
          flush=True)  # fmt: skip
    for arm in arms:
        ttnn.generic_op([t, res], program(t, rec, arm, list(ARMS).index(arm)))
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, nrec, 16) for c in ttnn.get_device_tensors(res)]
    path = os.environ.get("DRAM_DP_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump({"arms": arms, "all_arms": list(ARMS), "grid": [gx, gy], "clk_mhz": CLK_MHZ, "partners": {},
                       "kernels": {a: list(ARMS[a]) for a in arms}, "recs": torch.stack(chips).tolist()}, f)  # fmt: skip
    bad = 0
    for arm in arms:
        slot = list(ARMS).index(arm)
        count = ARMS[arm][4]
        spans, waits = [], []
        for recs in chips:
            rs = []
            for x, y in cores_of(ARMS[arm][0]):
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
        print(f"DRAM_DP {arm:6s}: span {med(spans):8.2f} us (median over chips), block wait {med(waits):7.1f} "
              f"cycles (median over cores and chips)", flush=True)  # fmt: skip
    print(f"RESULT dram_dp: {len(arms)} arms on {len(chips)} chips; records missing {bad}", flush=True)
    for x in (t, res):
        ttnn.deallocate(x)
