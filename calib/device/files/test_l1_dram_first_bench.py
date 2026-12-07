"""DRAM reads first, then small reads from other cores' L1: KDA's
128-user recurrence reader issues its first batch's 18 DRAM reads at the op's start (the saved slot, 4 KB + 2,112 B,
and 16 state tiles of 2 KB, on consecutive pages of interleaved DRAM tensors), then its first batch's rows, 132 reads
of 64 B from the prepare's L1 tensors on other cores (token-major; pair-major 33 of 256 B). On the device the top rows
took 20 - 30 us to ISSUE those L1 reads whatever their count, and the arrival wait after them was ~0.1 us; orrery issued
them in 7 - 11 us and waited 45 us. Does a core's NoC hold its L1 read requests behind its own (or every core's) DRAM
reads? Each reader: dram_n DRAM reads (pages first .. first + dram_n - 1 of a 4 KB-page interleaved DRAM tensor:
read 0 the whole page, read 1 2,112 B, then 2,048 B each), then the l1sr layouts' L1 reads (tensors 8, pairs a
reader, layout tm = 4 reads of 64 B a pair, pm = one read of 256 B a pair; the targets: every core), without a barrier
between them (mode 1, the op's form) or with one (mode 2: the DRAM part alone, then the L1 part alone).
tests/kernels/l1_dram_first_bench.cpp through ttnn.generic_op on every chip, one program an arm, each run L1DF_RUNS (3)
times; every reader times itself on the wall clock and writes a record (16 words at rec + 64 slot: 0 magic
0xD3A2 << 16 | slot, 1 count, 2 t0, 3 t1, 4 t at the last L1 issue, 5 bytes, 6 NoC xy, 7 t after the DRAM issue,
8 t after the DRAM barrier (mode 2), 9 dram_n).
Prints "L1DF <arm>" lines (us a reader: median and slowest over chips, runs and readers; the DRAM issue, the L1
issue (from the DRAM issue's end) and the whole) and a RESULT line; L1DF_JSON: every chip's records (gzip JSON:
rows[arm].chips[chip] = [run, x, y, t1 - t0, t_issue - t0, count, t_dram - t0, t_dbar - t0 (or -1)]).
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_l1_dram_first_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/l1_dram_first_bench.cpp"
CB_SRC, CB_DST, CB_DRAM = 0, 1, 2
SRC_BYTES = 64 * 1024  # up to 32 pages (2 KB tiles) on a target
RING_BYTES = 32 * 1024  # the readers' scratch ring (reads wrap in it)
DRAM_CB_BYTES = 80 * 1024  # the DRAM reads' landing (36 reads at most)
DPAGE = 4096  # the DRAM tensor's page (an fp32 tile)
DSTRIDE = 40  # pages a reader
TILE, ROW, PAIR, ROWS = 2048, 64, 256, 4
NREC = 64
M32 = 0xFFFFFFFF
MAGIC = 0xD3A2
CLK_MHZ = 1350.0
MAX_ARGS = 330


def cores_of(gx, gy, which: str) -> list:
    """'all', 'rows A-B' (logical rows, every column)"""
    allc = [(i % gx, i // gx) for i in range(gx * gy)]
    if which == "all":
        return allc
    kind, arg = which.split(" ")
    assert kind == "rows", which
    a, b = map(int, arg.split("-"))
    return [c for c in allc if a <= c[1] <= b]


# (label, readers, layout, pairs a reader, dram_n, mode); tensors 8, targets every core, NoC 0 (RISCV_0)
ARMS = [
    ("tm4", "all", "tm", 4, 0, 0),  # 128 L1 reads of 64 B alone
    ("tm4_d", "all", "tm", 4, 18, 1),  # 18 DRAM reads, then the 128 L1 reads (the recurrence's first batch)
    ("tm4_db", "all", "tm", 4, 18, 2),  # the same with a barrier between
    ("pm4", "all", "pm", 4, 0, 0),  # 32 L1 reads of 256 B alone
    ("pm4_d", "all", "pm", 4, 18, 1),  # 18 DRAM reads, then 32 of 256 B
    ("d18", "all", "tm", 0, 18, 2),  # the DRAM reads alone
    ("tm4_d6", "all", "tm", 4, 6, 1),  # a third of the DRAM bytes
    ("tm4_d36", "all", "tm", 4, 36, 1),  # twice the DRAM bytes
    ("tm4_h", "rows 0-4", "tm", 4, 0, 0),  # half the readers (the top half), L1 reads alone
    ("tm4_hd", "rows 0-4", "tm", 4, 18, 1),  # half the readers: half the chip's DRAM load
]


def reads_of(n_readers: int, n_targets: int, layout: str, pairs: int, tensors: int = 8):
    """per reader its reads [(target index, offset in the source CB)] and the read's bytes (as l1sr's reads_of)"""
    total = max(n_readers * pairs, 1)
    per_tensor = (total * PAIR + TILE - 1) // TILE

    def at(t, byte):
        p = t * per_tensor + byte // TILE
        return p % n_targets, (p // n_targets) * TILE + byte % TILE

    out = []
    for j in range(n_readers):
        lst = []
        for t in range(tensors):
            for q in range(pairs):
                g = j * pairs + q
                if layout == "pm":
                    lst.append(at(t, g * PAIR))
                else:
                    lst += [at(t, (r * total + g) * ROW) for r in range(ROWS)]
        out.append(lst)
    return out, (PAIR if layout == "pm" else ROW)


def arm_program(mesh, gx, gy, rec: int, dram, arm: int, slot: int):
    label, rd, layout, pairs, dram_n, mode = ARMS[arm]
    readers, targets = cores_of(gx, gy, rd), cores_of(gx, gy, "all")
    lists, nbytes = reads_of(len(readers), len(targets), layout, pairs)
    dacc = ttnn.TensorAccessorArgs(dram).get_compile_time_args()
    daddr = dram.buffer_address()

    def xy(c):
        v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        return v.x | (v.y << 8)

    t_xy = [xy(c) for c in targets]
    args = {}
    for j, ((x, y), lst) in enumerate(zip(readers, lists)):
        assert all(off + nbytes <= SRC_BYTES for _, off in lst) and all(off % 64 == 0 for _, off in lst)
        args[(x, y)] = [rec, slot, len(lst), len(t_xy), daddr, j * DSTRIDE, dram_n] + t_xy + \
            [(t << 16) | (off >> 4) for t, off in lst]  # fmt: skip
        assert len(args[(x, y)]) <= MAX_ARGS, (label, len(args[(x, y)]))

    rt = ttnn.RuntimeArgs()
    for x, y in readers:
        rt[x][y] = args[(x, y)]
    one = lambda c: ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))  # noqa: E731
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    fmt = lambda i, ps: [ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=ps)]  # noqa: E731
    cbs = [
        ttnn.CBDescriptor(total_size=SRC_BYTES, core_ranges=grid, format_descriptors=fmt(CB_SRC, TILE)),
        ttnn.CBDescriptor(total_size=RING_BYTES, core_ranges=grid, format_descriptors=fmt(CB_DST, TILE)),
        ttnn.CBDescriptor(total_size=DRAM_CB_BYTES, core_ranges=grid, format_descriptors=fmt(CB_DRAM, TILE)),
    ]
    kernels = [ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        core_ranges=ttnn.CoreRangeSet([one(c) for c in readers]),
        compile_time_args=[CB_SRC, CB_DST, nbytes, RING_BYTES, arm, CB_DRAM, mode] + dacc,
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs), readers, lists, nbytes


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_l1_dram_first_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    assert gy >= 10, (gx, gy)
    runs = int(os.environ.get("L1DF_RUNS", "3"))
    labels = [a[0] for a in ARMS]
    arms = os.environ.get("L1DF_ARMS", ",".join(labels)).split(",")
    assert all(a in labels for a in arms) and len(ARMS) * 4 <= NREC and runs <= 4, (arms, runs)
    dmax = max(a[4] for a in ARMS)
    assert dmax <= DSTRIDE and 4096 + 2176 + 2048 * (dmax - 2) <= DRAM_CB_BYTES, dmax
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    spec = ttnn.ShardSpec(crs, [NREC, 16], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * NREC, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    pages = gx * gy * DSTRIDE
    dram = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32 * pages, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh,
                                          ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"L1DF order {','.join(arms)} runs {runs}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at "
          f"L1 {rec:#x}; DRAM {pages} pages of {DPAGE} B at {dram.buffer_address():#x}", flush=True)  # fmt: skip
    slots, info = {}, {}
    for arm in arms:
        a = labels.index(arm)
        for r in range(runs):
            slots[(arm, r)] = 4 * a + r
            prog, readers, lists, nbytes = arm_program(mesh, gx, gy, rec, dram, a, 4 * a + r)
            ttnn.generic_op([dram, res], prog)
        info[arm] = (len(readers), len(lists[0]), nbytes, ARMS[a][4])
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, NREC, 16) for c in ttnn.get_device_tensors(res)]
    bad, store = 0, {"arms": arms, "runs": runs, "grid": [gx, gy], "clk_mhz": CLK_MHZ, "rows": []}
    med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
    for arm in arms:
        nr, nreads, nbytes, dn = info[arm]
        per = {"arm": arm, "chips": []}
        ts, tis, tds, slow = [], [], [], []
        for t in chips:
            recs = []
            for r in range(runs):
                sl = slots[(arm, r)]
                run_t = []
                for core in range(gx * gy):
                    x = t[core, sl].tolist()
                    if x[0] != ((MAGIC << 16) | sl):
                        continue
                    dt, di, dd = (x[3] - x[2]) & M32, (x[4] - x[2]) & M32, (x[7] - x[2]) & M32
                    db = (x[8] - x[2]) & M32 if x[8] else -1
                    recs.append([r, core % gx, core // gx, dt, di, x[1], dd, db])
                    ts.append(dt / CLK_MHZ)
                    tis.append((di - (db if db >= 0 else dd)) / CLK_MHZ)
                    tds.append(dd / CLK_MHZ)
                    run_t.append(dt / CLK_MHZ)
                if run_t:
                    slow.append(max(run_t))
            bad += len(recs) != runs * nr
            per["chips"].append(recs)
        store["rows"].append(per)
        print(f"L1DF {arm:8s}: {nr} readers x {dn} DRAM + {nreads} L1 reads of {nbytes} B; us a reader median "
              f"{med(ts):.3f}, slowest a run (median) {med(slow):.3f}; DRAM issue {med(tds):.3f}, L1 issue "
              f"{med(tis):.3f}", flush=True)  # fmt: skip
    path = os.environ.get("L1DF_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT l1_dram_first: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}",
          flush=True)  # fmt: skip
    for x in (res, dram):
        ttnn.deallocate(x)
