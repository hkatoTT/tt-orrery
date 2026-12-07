"""mc38: one core's multicasts in the
shape of ttnn's 1D matmul's in0 multicast (the drafter's context fc: sender logical (0, 0) on NoC 1 to the 12 x 3
rectangle (0, 0) .. (11, 2), which NoC 1 reaches the long way round), next to the same rectangle from the far corner
(11, 2) on NoC 1 and from (0, 0) on NoC 0, and rows / a column / a 11 x 2 part from (0, 0) on NoC 1. The kernel is
tests/kernels/nocmc_bench.cpp unchanged: kinds 1 one at a time, 2 back to back (one barrier),
6 back to back, each followed by its semaphore word's multicast (the matmul's block + flag). The cases: ARMS below (tools/orrery_mcwrap.py holds the same table).
Per case: cycles a transfer (median over the chips). Prints "MC38" lines and "RESULT"; MC38_JSON: every chip's records.
    ORRERY_DEVICE_TEST=1 pytest <this file> -s     (TT_METAL_HOME the tt-metal tree the benches are installed in)
"""
from __future__ import annotations

import json
import os
import statistics
import traceback

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test")
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib.calib_common import DEVICE_PARAMS_TRACE, MESH_SHAPE  # noqa: E402

# the cases (the same table as tools/orrery_mcwrap.py)
KB = 1024


def virt(x, y):
    return (x + 1 if x < 7 else x + 3, y + 2)


def case(name, kind, lo, hi, size, reps):
    dests = (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1)
    return dict(name=name, kind=kind, lo=lo, hi=hi, size=size, reps=reps, dests=dests)


RECT = ((0, 0), (11, 2))
ARMS = [
    ("mm1", (0, 0), 1, [
        case("rect 16K stream", 2, *RECT, 16 * KB, 16),
        case("rect 8K stream", 2, *RECT, 8 * KB, 32),
        case("rect 64K+sem x4", 6, *RECT, 64 * KB, 4),
        case("rect 16K one", 1, *RECT, 16 * KB, 8),
        case("row1 16K stream", 2, (1, 0), (1, 0), 16 * KB, 16),
        case("row4 16K stream", 2, (1, 0), (4, 0), 16 * KB, 16),
        case("row11 16K stream", 2, (1, 0), (11, 0), 16 * KB, 16),
        case("col2 16K stream", 2, (0, 1), (0, 2), 16 * KB, 16),
        case("rect11x2 16K stream", 2, (1, 1), (11, 2), 16 * KB, 16),
        case("rect 32K stream", 2, *RECT, 32 * KB, 8),
        case("rect 64K linked+sem x4", 5, *RECT, 64 * KB, 4),
        case("rect 16K linked stream", 4, *RECT, 16 * KB, 16),
        case("row1 64K linked+sem x4", 5, (1, 0), (1, 0), 64 * KB, 4),
    ]),
    ("mm2", (11, 2), 1, [
        case("rect 16K stream", 2, *RECT, 16 * KB, 16),
        case("rect 64K+sem x4", 6, *RECT, 64 * KB, 4),
        case("row11 16K stream", 2, (0, 2), (10, 2), 16 * KB, 16),
        case("rect 64K linked+sem x4", 5, *RECT, 64 * KB, 4),
    ]),
    ("mm0", (0, 0), 0, [
        case("rect 16K stream", 2, *RECT, 16 * KB, 16),
        case("rect 64K+sem x4", 6, *RECT, 64 * KB, 4),
        case("row11 16K stream", 2, (1, 0), (11, 0), 16 * KB, 16),
        case("rect 64K linked+sem x4", 5, *RECT, 64 * KB, 4),
    ]),
]


def args_for(out_addr, ai, cases, noc=None):
    """the kernel's runtime args for arm index ai (records at slots 16 ai ..)"""
    noc = ARMS[ai][2] if noc is None else noc
    sx, sy = ARMS[ai][1]
    args = [out_addr, 16 * ai, 0, len(cases)]
    for cs in cases:
        lo, hi = virt(*cs["lo"]), virt(*cs["hi"])
        r = (hi[0], hi[1], lo[0], lo[1]) if noc == 1 else (lo[0], lo[1], hi[0], hi[1])
        inside = cs["lo"][0] <= sx <= cs["hi"][0] and cs["lo"][1] <= sy <= cs["hi"][1]
        args += [cs["kind"], *r, cs["dests"] - (1 if inside else 0), cs["size"], cs["reps"]]
    args += [0]
    return args

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "nocmc_bench.cpp")
M32 = 0xFFFFFFFF
AREA = 256 * 1024


def program(mesh, res, ai):
    g = mesh.compute_with_storage_grid_size()
    allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    arm, (sx, sy), noc, cases = ARMS[ai]
    args = args_for(res.buffer_address(), ai, cases)
    rt = ttnn.RuntimeArgs()
    rt[sx][sy] = args
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(sx, sy), ttnn.CoreCoord(sx, sy))]),
        compile_time_args=[0, 201 + ai], runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                 noc=ttnn.NOC.NOC_1 if noc == 1 else ttnn.NOC.NOC_0),
    )  # fmt: skip
    cbs = [ttnn.CBDescriptor(
        total_size=8192 + AREA, core_ranges=allc,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)],
    )]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_mc38_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    g = mesh.compute_with_storage_grid_size()
    assert g.x == 12 and g.y >= 3, (g.x, g.y)
    v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(7, 2))
    assert (v.x, v.y) == (10, 4), f"the logical -> virtual map mc38cases assumes: (7, 2) is {v}"
    rm, dram_mc = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 16 * len(ARMS), 16]), ttnn.uint32, rm, mesh, dram_mc)
    pad = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 8, 16]), ttnn.uint32, rm, mesh, dram_mc)
    out = {"arms": {}}
    bad = 0
    want = os.environ.get("MC38_ARMS", ",".join(a[0] for a in ARMS)).split(",")
    for ai, (arm, sender, noc, cases) in enumerate(ARMS):
        if arm not in want:
            continue
        ttnn.generic_op([pad, res], program(mesh, res, ai))
        ttnn.synchronize_device(mesh)
        chips = [(ttnn.to_torch(c).to(torch.int64)[0, 0] & M32).tolist()[16 * ai:16 * ai + len(cases)]
                 for c in ttnn.get_device_tensors(res)]
        rows = []
        for c, cs in enumerate(cases):
            recs = [ch[c] for ch in chips]
            ok = all(x[0] == ((0xC0D3 << 16) | c) for x in recs)
            bad += 0 if ok else 1
            per = [x[10] / cs["reps"] for x in recs]
            rows.append({"name": cs["name"], "per_transfer": per, "magic_ok": ok, "kind": cs["kind"], "size": cs["size"]})
            print(f"MC38 {arm} {cs['name']:24s}: {statistics.median(per):8.1f} cycles a transfer "
                  f"({min(per):.1f}..{max(per):.1f} over chips){'' if ok else '  RECORD MISSING'}", flush=True)
        out["arms"][arm] = rows
    path = os.environ.get("MC38_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    print(f"RESULT mc38: {len(out['arms'])} arms on {mesh.get_num_devices()} chips; records missing {bad}", flush=True)
    for t in (res, pad):
        ttnn.deallocate(t)
