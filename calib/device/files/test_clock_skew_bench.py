"""Do the cores' wall clocks agree? (For orrery's fidelity.) The strided DRAM bench with a start barrier
(test_dram_stride3_bench.py) started its cores on one multicast semaphore, yet their wall-clock starts spread by about
500 cycles in a pattern set by the logical column (not by the distance from the multicaster, and the same on every chip
up to its harvested columns): either the clocks of the columns are offset, or the starts really differ. Every device
timestamp we compare orrery with (the device profiler's kernel starts and ends, the benches' stamps) is a core's own
wall clock, so an offset between columns would lengthen a multi-column op's first-start-to-last-end by up to its range
and shorten the gaps between ops by as much.

Two-way time transfer (tests/kernels/clock_skew_bench.cpp): a reference core R pings each other core C in turn, K
times, over NoC 0; C answers over NoC 1 (the reverse path). d1 = tc - t1 = off + lat, d2 = t2 - tc = lat - off: C's
clock offset from R's off = (d1 - d2) / 2 and the round trip d1 + d2. Two references (arms): R = logical (0, 0) and R =
the grid's middle; their offsets must differ by a constant if they are clocks. (Each arm its own compile-time
args: generic_op caches a program by them, not by the runtime args' lengths, and R's list is long.)

    CLOCK_SKEW_JSON   every chip's records (JSON)
    CLOCK_SKEW_REFS   the references, "x,y;x,y" (default 0,0 and the grid's middle)

Prints "CLOCK_SKEW" lines (per arm: the offsets' range and the round trip, medians over the chips; per logical column
the offset, median over rows and chips) and a "RESULT" line.

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_clock_skew_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/clock_skew_bench.cpp"
CB = 0
K = 8
M32 = 0xFFFFFFFF
MAGIC = 0xC10C
PAGES = 256  # (an arm's pages: R's records 0..127, the targets' 128..255)


def program(mesh, out, arm: int, ref, cores):
    v = lambda c: mesh.worker_core_from_logical_core(c)  # noqa: E731
    rv = v(ref)
    targets = [c for c in cores if (c.x, c.y) != (ref.x, ref.y)]
    assert len(targets) < 128
    jof = {(c.x, c.y): j for j, c in enumerate(targets)}
    base = arm * PAGES
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    rt0, rt1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c in cores:
        is_ref = int((c.x, c.y) == (ref.x, ref.y))
        if is_ref:
            words = []
            for t in targets:
                tv = v(t)
                words.append(tv.x | (tv.y << 8) | (jof[(t.x, t.y)] << 16))
            rt0[c.x][c.y] = [1, out.buffer_address(), base, len(targets)] + words
            rt1[c.x][c.y] = [1, out.buffer_address(), base, 0, rv.x, rv.y]
        else:
            rt0[c.x][c.y] = [0, out.buffer_address(), base, 0]
            rt1[c.x][c.y] = [0, out.buffer_address(), base, jof[(c.x, c.y)], rv.x, rv.y]
    k0 = ttnn.KernelDescriptor(
        kernel_source=KERNEL, core_ranges=crs, compile_time_args=[0, CB, K, arm], runtime_args=rt0,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )  # fmt: skip
    k1 = ttnn.KernelDescriptor(
        kernel_source=KERNEL, core_ranges=crs, compile_time_args=[1, CB, K, arm], runtime_args=rt1,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
    )  # fmt: skip
    cbs = [ttnn.CBDescriptor(
        total_size=64, core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.uint32, page_size=64)],
    )]  # fmt: skip
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in (0, 1)]
    return ttnn.ProgramDescriptor(kernels=[k0, k1], semaphores=sems, cbs=cbs), targets


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_clock_skew_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    g = mesh.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
    refs = [ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x // 2, g.y // 2)]
    if os.environ.get("CLOCK_SKEW_REFS"):  # (x,y;x,y)
        refs = [ttnn.CoreCoord(*map(int, r.split(","))) for r in os.environ["CLOCK_SKEW_REFS"].split(";")]
    rm, dram = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, len(refs) * PAGES, 16]), ttnn.uint32, rm, mesh, dram)
    pad = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 8, 16]), ttnn.uint32, rm, mesh, dram)
    print(f"CLOCK_SKEW {mesh.get_num_devices()} chips; grid {g.x} x {g.y}; refs {[(r.x, r.y) for r in refs]}; K {K}",
          flush=True)  # fmt: skip
    tlists = []
    for a, ref in enumerate(refs):
        prog, targets = program(mesh, out, a, ref, cores)
        tlists.append(targets)
        ttnn.generic_op([pad, out], prog)
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64)[0, 0] & M32).tolist() for c in ttnn.get_device_tensors(out)]
    med = lambda x: statistics.median(x) if x else float("nan")  # noqa: E731
    sgn = lambda d: d - (1 << 32) if d >= (1 << 31) else d  # noqa: E731
    store, bad = {"grid": [g.x, g.y], "K": K, "refs": [[r.x, r.y] for r in refs], "arms": []}, 0
    try:  # (the chips' device ids in the order of get_device_tensors: to match a profile's chip ids)
        store["device_ids"] = [int(t.device().id()) for t in ttnn.get_device_tensors(out)]
    except Exception as e:  # noqa: BLE001
        store["device_ids_error"] = repr(e)
    print(f"CLOCK_SKEW device ids {store.get('device_ids', store.get('device_ids_error'))}", flush=True)
    for a, ref in enumerate(refs):
        per_chip = []
        for recs in chips:
            rows = []
            for j, t in enumerate(tlists[a]):
                rr, rc = recs[a * PAGES + j], recs[a * PAGES + 128 + j]
                if rc[0] != ((MAGIC << 16) | j):
                    bad += 1
                    continue
                t1, t2, tc = rr[:K], rr[K : 2 * K], rc[1 : 1 + K]
                d1 = [sgn((tc[k] - t1[k]) & M32) for k in range(K)]
                d2 = [sgn((t2[k] - tc[k]) & M32) for k in range(K)]
                rows.append({"x": t.x, "y": t.y, "vx": rc[K + 1], "vy": rc[K + 2], "d1": d1, "d2": d2})
            per_chip.append(rows)
        store["arms"].append({"ref": [ref.x, ref.y], "chips": per_chip})
        # (the reps after the first: by then the target's kernel runs)
        offs = [[(med(r["d1"][1:]) - med(r["d2"][1:])) / 2 for r in rows] for rows in per_chip if rows]
        rtts = [med([med(r["d1"][1:]) + med(r["d2"][1:]) for r in rows]) for rows in per_chip if rows]
        rng = [max(o) - min(o) for o in offs if o]
        print(f"CLOCK_SKEW ref {ref.x},{ref.y}: offset range {med(rng):.0f} cycles (median over chips, min "
              f"{min(rng):.0f} max {max(rng):.0f}); round trip {med(rtts):.0f}", flush=True)  # fmt: skip
        cols = []
        for x in range(g.x):
            v = [(med(r["d1"][1:]) - med(r["d2"][1:])) / 2 for rows in per_chip for r in rows if r["x"] == x]
            cols.append(f"{med(v):.0f}" if v else "ref")
        print(f"CLOCK_SKEW ref {ref.x},{ref.y} by logical column (median over rows and chips): {' '.join(cols)}",
              flush=True)  # fmt: skip
        rws = []
        for y in range(g.y):
            v = [(med(r["d1"][1:]) - med(r["d2"][1:])) / 2 for rows in per_chip for r in rows if r["y"] == y]
            rws.append(f"{med(v):.0f}" if v else "ref")
        print(f"CLOCK_SKEW ref {ref.x},{ref.y} by logical row: {' '.join(rws)}", flush=True)
    path = os.environ.get("CLOCK_SKEW_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(store, f)
    print(f"RESULT clock_skew: {len(refs)} arms on {len(chips)} chips; records missing {bad}", flush=True)
    for t in (out, pad):
        ttnn.deallocate(t)
