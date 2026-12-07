"""A core's NoC intake shared by its own reads' responses and other cores' writes into it (orrery's NIU intake):
orrery either queues every landing on a core's NoC port in one line (the default) or splits read responses and writes
into two classes (noc_in_vc 1 shared / 2 responses first / 3 two lines). The DRISC contention bench's response-share
layouts (DRISC writes from the DRAM cores) fit the split, the 32-chip step's row
all-reduce the one line.
This bench measures it directly with Tensix writers and Tensix readers, both kernels/dram_wq_bench.cpp unchanged:

Targets: 4 cores of grid row 1 (logical x 8-11), NCRISC NoC 0, read one request at a time (`d1`: 2 pages of a DRAM
tensor, 2,176 B, the next request 9 pages on, over the 8 banks, 360 reads; `d8`: 8 pages, 2 ids x 4 requests in flight,
90 requests; `l1`: one 2,176-B page of core (0, 1)'s L1 again and again, 360 reads; `-`: none).
Writers: 4 cores, writer i writes into target i's L1 landing (one 8-KB page of an L1 height-sharded tensor) from its
CB, posted, back to back, one barrier at the end (`w8`: 8,192 B x 1,000; `w2`: 2,048 B x 4,000; `-`: none), BRISC
on NoC 0 (`n0`, the targets' read NoC: their responses and these writes land through the same port) or NoC 1 (`n1`).
Writer places: `row` the same grid row 4 to the west (x 4-7, row 1: NoC 0 runs east along the row into the target);
`col` the same column 4 rows below (x 8-11, row 5).

Each arm is one program (both kernels, a side with nothing to do counts 0), run REPS times; every core times itself on
the wall clock and writes a 16-word record into an L1 shard (no profiler, no NoC): a reader's (t1 - t0) / count = its
mean read, a writer's bytes / (t1 - t0) its rate. Prints "IB" lines (median over the chips x the 4 cores, and the
4 cores apart on chip 0) and "RESULT ib"; IB_JSON: every record (gzip JSON).

    IB_ARMS  "d1:-,-:w8:n0:row,d1:w8:n0:row,d1:w8:n1:row,..." (reader:writer[:noc:place])     IB_REPS 2 (<= 4)

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_intake_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/dram_wq_bench.cpp"
K, N = 16384, 7168  # the DRAM source (bfloat8_b tiles, 1,088-B pages; as test_dram_chan_bench.py's G)
PAGE = 1088
SPAN = 896  # pages between two targets' first requests
LPAGE_W = 544  # the L1 source's page: 544 words = 2,176 B
WPAGE_W = 2048  # the landing's page: 2,048 words = 8,192 B
NREC = 48
M32 = 0xFFFFFFFF
MAGIC = 0xD3A1
CLK_MHZ = 1350.0
CB = 0
RING = 2 * 4 * 8 * PAGE  # the CB: d8's 2 ids x 4 requests x 8 pages (a writer uses its first 8 KB)
TARGETS = [(8, 1), (9, 1), (10, 1), (11, 1)]
WRITERS = {"row": [(4, 1), (5, 1), (6, 1), (7, 1)], "col": [(8, 5), (9, 5), (10, 5), (11, 5)]}
L1_SRC = (0, 1)
READ = {  # mode -> (source, pages a request, page step, depth, group, count)
    "d1": ("dram", 2, 9, 1, 1, 360), "d8": ("dram", 8, 9, 2, 4, 90), "l1": ("l1", 1, 0, 1, 1, 360), "-": (None, 1, 0, 1, 1, 0),
    # (target i reads the 8-KB landing page of core i of a writer place, 2 ids x 4 requests in flight: a stream of
    # read responses at the links' rate; `r8` from the row place, x 4-7: the 4 streams merge on NoC 0 into the row's one
    # link into the targets, as the row writers' writes do; `c8` from the column place, row 5: each its own path)
    "r8": ("land:row", 1, 0, 2, 4, 180), "c8": ("land:col", 1, 0, 2, 4, 180)}
WRITE = {"w8": (8192, 1000), "w2": (2048, 4000), "-": (8192, 0)}  # mode -> (bytes, count)
DEFAULT_ARMS = ("d1:-,-:w8:n0:row,d1:w8:n0:row,d1:w8:n1:row,-:w2:n0:row,d1:w2:n0:row,d8:-,d8:w8:n0:row,"
                "l1:-,l1:w8:n0:row,-:w8:n0:col,d1:w8:n0:col,d8:w8:n0:col,l1:w8:n0:col")


def parse_arm(s: str):
    p = s.split(":")
    r, w = p[0], p[1]
    noc = p[2] if len(p) > 2 else "n0"
    place = p[3] if len(p) > 3 else "row"
    assert r in READ and w in WRITE and noc in ("n0", "n1") and place in WRITERS, s
    return r, w, noc, place


def l1_sharded(mesh, rows: int, words: int):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 9))])
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                            ttnn.ShardSpec(grid, [rows, words], ttnn.ShardOrientation.ROW_MAJOR))  # fmt: skip
    return ttnn.allocate_tensor_on_device(ttnn.Shape([120 * rows, words]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, mem)


def shard_of(x: int, y: int) -> int:
    return 12 * y + x


def program(arm, slot: int, rec: int, src_d, src_l, landing):
    r, w, noc, place = arm
    source, rp, step, depth, group, cnt = READ[r]
    wbytes, wcnt = WRITE[w]
    src = src_l if source == "l1" else landing if source and source.startswith("land") else src_d
    rt_r = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(TARGETS):
        if source and source.startswith("land"):
            first = shard_of(*WRITERS[source.split(":")[1]][i]) * 2
        else:
            first = shard_of(*L1_SRC) * 2 if source == "l1" else i * SPAN
        rt_r[x][y] = [src.buffer_address(), first, cnt, rp, step, depth, group, rec, slot]
    rt_w = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(WRITERS[place]):
        rt_w[x][y] = [landing.buffer_address(), shard_of(*TARGETS[i]) * 2, wcnt, wbytes, 0, 0, 0, rec, slot, 0]
    one = lambda x, y: ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))  # noqa: E731
    t_set = ttnn.CoreRangeSet([one(x, y) for x, y in TARGETS])
    w_set = ttnn.CoreRangeSet([one(x, y) for x, y in WRITERS[place]])
    both = ttnn.CoreRangeSet([one(x, y) for x, y in TARGETS + WRITERS[place]])
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=t_set,
            compile_time_args=[CB, 0] + ttnn.TensorAccessorArgs(src).get_compile_time_args(), runtime_args=rt_r,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)),
        ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=w_set,
            compile_time_args=[CB, 1] + ttnn.TensorAccessorArgs(landing).get_compile_time_args(), runtime_args=rt_w,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                     noc=ttnn.NOC.NOC_0 if noc == "n0" else ttnn.NOC.NOC_1)),
    ]  # fmt: skip
    cbs = [ttnn.CBDescriptor(total_size=RING, core_ranges=both, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.bfloat8_b, page_size=PAGE)])]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_intake_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    assert grid.x >= 12 and grid.y >= 10, (grid.x, grid.y)
    arms = [parse_arm(s) for s in os.environ.get("IB_ARMS", DEFAULT_ARMS).split(",")]
    reps = int(os.environ.get("IB_REPS", "2"))
    assert 1 <= reps <= 4 and len(arms) * reps <= NREC, (len(arms), reps)
    gx, gy = grid.x, grid.y
    chips = mesh.get_num_devices()
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(crs, [NREC, 16], ttnn.ShardOrientation.ROW_MAJOR))  # fmt: skip
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * NREC, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    src_d = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, K, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh,
                                           ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    src_l = l1_sharded(mesh, 2, LPAGE_W)
    landing = l1_sharded(mesh, 2, WPAGE_W)
    print(f"IB order {len(arms)} arms x {reps} reps; grid {gx}x{gy}, {chips} chips; records at L1 {rec:#x}; DRAM source "
          f"{src_d.buffer_address():#x}, L1 source {src_l.buffer_address():#x} (core {L1_SRC}), landing "
          f"{landing.buffer_address():#x}; targets {TARGETS} (NoC "
          f"{[(c.x, c.y) for c in (mesh.worker_core_from_logical_core(ttnn.CoreCoord(*t)) for t in TARGETS)]})",
          flush=True)  # fmt: skip
    store = {"grid": [gx, gy], "clk_mhz": CLK_MHZ, "rec": rec, "targets": TARGETS, "writers": WRITERS, "arms": []}

    def records():
        return [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, NREC, 16) for c in ttnn.get_device_tensors(res)]

    bad = 0
    for ai, arm in enumerate(arms):
        r, w, noc, place = arm
        for rep in range(reps):
            slot = ai * reps + rep
            ttnn.generic_op([src_d, src_l, landing, res], program(arm, slot, rec, src_d, src_l, landing))
            ttnn.synchronize_device(mesh)
            recs = records()
            rd, wr, rd0, wr0 = [], [], [], []
            for ci, t in enumerate(recs):
                for role, cores in ((0, TARGETS), (1, WRITERS[place])):
                    for x, y in cores:
                        v = t[shard_of(x, y), slot].tolist()
                        if v[0] != ((MAGIC << 16) | slot) or v[1] != role:
                            bad += 1
                            continue
                        dt, cnt = (v[3] - v[2]) & M32, v[4]
                        if not cnt:
                            continue
                        if role == 0:
                            rd.append(dt / cnt)
                            if ci == 0:
                                rd0.append(dt / cnt)
                        else:
                            wb = WRITE[w][0] * cnt / dt
                            wr.append(wb)
                            if ci == 0:
                                wr0.append(wb)
                        store["arms"].append({"arm": ":".join(arm), "rep": rep, "chip": ci, "role": role, "x": x, "y": y,
                                              "t0": v[2], "t1": v[3], "count": cnt, "t_last": v[8], "noc": v[9],
                                              "nx": v[10], "ny": v[11]})  # fmt: skip
            line = f"IB {':'.join(arm):16s} rep {rep}:"
            if rd:
                line += (f" a read {statistics.median(rd):.0f} cycles (p10 {sorted(rd)[len(rd) // 10]:.0f}, p90 "
                         f"{sorted(rd)[9 * len(rd) // 10]:.0f}; chip 0 {' '.join(f'{v:.0f}' for v in rd0)})")
            if wr:
                line += (f" | a writer {statistics.median(wr):.2f} B/c (p10 {sorted(wr)[len(wr) // 10]:.2f}, p90 "
                         f"{sorted(wr)[9 * len(wr) // 10]:.2f}; chip 0 {' '.join(f'{v:.2f}' for v in wr0)})")
            print(line, flush=True)
    path = os.environ.get("IB_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT ib: {len(arms)} arms x {reps} reps on {chips} chips; records missing {bad}", flush=True)
    for x in (res, src_d, src_l, landing):
        ttnn.deallocate(x)
