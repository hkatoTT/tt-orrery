"""Small reads from other cores' L1 by the tile layout of their source (orrery's L1 read path): changing KDA's
recurrence reader from a pair's 4 rows read as one 256 B read (pair-major: 8 pairs a 2 KB tile, so
3-4 reader cores read one tile at once) to 4 reads of 64 B from 4 tiles (token-major) made the recurrence run 6.6 us a
layer (7 %) faster on the device, while orrery saw it slower. This bench reads such layouts with nothing else running:
R reader cores, each with `pairs` pairs of `tensors` tensors; the pages (2 KB tiles) of an L1-interleaved buffer lie
round robin on the target cores (page p on target p % T at (p // T) x 2 KB of the source CB).
  layout pm: tile k of tensor t holds pairs 8k .. 8k + 7, a pair's 256 B at (g % 8) x 256; one 256 B read a pair
             (split: the same 256 B as 4 reads of 64 B, back to back)
  layout tm: a tensor's rows are row r of every pair, 64 B a row, 32 rows a tile: pair g's row r at row r x P + g
             (P the pairs of all readers); 4 reads of 64 B a pair, from 4 tiles
  order tp: tensor by tensor, each tensor's pairs in turn (and a pair's 4 rows in turn); pt: pair by pair
tests/kernels/l1_small_read_bench.cpp (all reads in flight at once, then one barrier) through ttnn.generic_op on every
chip, one program an arm, each run L1SR_RUNS (3) times; every reader times itself on the wall clock and writes a record
(16 words at rec + 64 slot: 0 magic 0xD3A2 << 16 | slot, 1 count, 2 t0, 3 t1, 4 t at the last issue, 5 bytes).
Prints "L1SR <arm>" lines (us a reader: median and slowest over chips, runs and readers; the issue's us) and a RESULT
line; L1SR_JSON: every chip's records (gzip JSON: rows[arm].chips[chip] = [run, x, y, t1 - t0, t_issue - t0, count]).
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_l1_small_read_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/l1_small_read_bench.cpp"
CB_SRC, CB_DST = 0, 1
SRC_BYTES = 64 * 1024  # up to 32 pages (2 KB tiles) on a target
RING_BYTES = 32 * 1024  # the readers' scratch ring (reads wrap in it)
TILE, ROW, PAIR, ROWS = 2048, 64, 256, 4
NREC = 128
M32 = 0xFFFFFFFF
MAGIC = 0xD3A2
CLK_MHZ = 1350.0
MAX_ARGS = 330


def cores_of(gx, gy, which: str) -> list:
    """'all', 'rows A-B' (logical rows, every column), 'spread K' (K cores evenly spaced over rows 5-9)"""
    allc = [(i % gx, i // gx) for i in range(gx * gy)]
    if which == "all":
        return allc
    kind, arg = which.split(" ")
    if kind == "rows":
        a, b = map(int, arg.split("-"))
        return [c for c in allc if a <= c[1] <= b]
    if kind == "spread":
        n, pool = int(arg), [c for c in allc if c[1] >= 5]
        return [pool[(i * len(pool)) // n] for i in range(n)]
    raise ValueError(which)


# (label, readers, targets, layout, pairs a reader, tensors, split, order, noc)
ARMS = [
    ("pm2", "rows 0-4", "all", "pm", 2, 8, 0, "tp", 0),
    ("pm2s", "rows 0-4", "all", "pm", 2, 8, 1, "tp", 0),
    ("tm2", "rows 0-4", "all", "tm", 2, 8, 0, "tp", 0),
    ("pm2_t8", "rows 0-4", "spread 8", "pm", 2, 8, 0, "tp", 0),
    ("pm2s_t8", "rows 0-4", "spread 8", "pm", 2, 8, 1, "tp", 0),
    ("tm2_t8", "rows 0-4", "spread 8", "tm", 2, 8, 0, "tp", 0),
    ("pm2_dis", "rows 0-4", "rows 5-9", "pm", 2, 8, 0, "tp", 0),
    ("tm2_dis", "rows 0-4", "rows 5-9", "tm", 2, 8, 0, "tp", 0),
    ("pm4", "rows 0-4", "all", "pm", 4, 8, 0, "tp", 0),
    ("tm4", "rows 0-4", "all", "tm", 4, 8, 0, "tp", 0),
    ("pm1", "rows 0-4", "all", "pm", 1, 8, 0, "tp", 0),
    ("tm1", "rows 0-4", "all", "tm", 1, 8, 0, "tp", 0),
    ("pm2_pt", "rows 0-4", "all", "pm", 2, 8, 0, "pt", 0),
    ("tm2_pt", "rows 0-4", "all", "tm", 2, 8, 0, "pt", 0),
    ("pm2_n1", "rows 0-4", "all", "pm", 2, 8, 0, "tp", 1),
    ("tm2_n1", "rows 0-4", "all", "tm", 2, 8, 0, "tp", 1),
    # set b (after the arms above found hot far cores): the far cores' count, the read's size on 8 far cores (split 2: a
    # reader's pairs of a tensor as one read, 512 B / 1 KB), half the readers on NoC 1 (noc 2: even readers RISCV_0 /
    # NoC 0, odd ones RISCV_1 / NoC 1), 24 readers on 8 far cores
    ("pm2_t4", "rows 0-4", "spread 4", "pm", 2, 8, 0, "tp", 0),
    ("tm2_t4", "rows 0-4", "spread 4", "tm", 2, 8, 0, "tp", 0),
    ("pm2_t16", "rows 0-4", "spread 16", "pm", 2, 8, 0, "tp", 0),
    ("tm2_t16", "rows 0-4", "spread 16", "tm", 2, 8, 0, "tp", 0),
    ("pm2m_t8", "rows 0-4", "spread 8", "pm", 2, 8, 2, "tp", 0),
    ("pm4m_t8", "rows 0-4", "spread 8", "pm", 4, 8, 2, "tp", 0),
    ("pm2_t8_mix", "rows 0-4", "spread 8", "pm", 2, 8, 0, "tp", 2),
    ("tm2_t8_mix", "rows 0-4", "spread 8", "tm", 2, 8, 0, "tp", 2),
    ("tm2_t8_r24", "rows 0-1", "spread 8", "tm", 2, 8, 0, "tp", 0),
    ("tm2_t8_n1", "rows 0-4", "spread 8", "tm", 2, 8, 0, "tp", 1),
]


def reads_of(n_readers: int, n_targets: int, layout: str, pairs: int, tensors: int, split: int, order: str):
    """per reader its reads [(target index, offset in the source CB)] and the read's bytes"""
    total = n_readers * pairs
    per_tensor = (total * PAIR + TILE - 1) // TILE  # tiles a tensor (pm: 8 pairs a tile; tm: 32 rows of 64 B a tile)

    def at(t, byte):  # tensor t's byte -> (target, offset)
        p = t * per_tensor + byte // TILE
        return p % n_targets, (p // n_targets) * TILE + byte % TILE

    out = []
    for j in range(n_readers):
        seq = [(t, j * pairs + q) for t in range(tensors) for q in range(pairs)]
        if order == "pt":
            seq = [(t, j * pairs + q) for q in range(pairs) for t in range(tensors)]
        lst = []
        for t, g in seq:
            if layout == "pm" and split == 2:
                if g == j * pairs:  # (the reader's pairs of tensor t, contiguous in its tile: one read)
                    lst.append(at(t, g * PAIR))
            elif layout == "pm":
                lst += [at(t, g * PAIR + r * ROW) for r in range(ROWS)] if split else [at(t, g * PAIR)]
            else:
                lst += [at(t, (r * total + g) * ROW) for r in range(ROWS)]
        out.append(lst)
    return out, (PAIR * pairs if split == 2 else PAIR if layout == "pm" and not split else ROW)


def arm_program(mesh, gx, gy, rec: int, arm: int, slot: int):
    label, rd, tg, layout, pairs, tensors, split, order, noc = ARMS[arm]
    readers, targets = cores_of(gx, gy, rd), cores_of(gx, gy, tg)
    lists, nbytes = reads_of(len(readers), len(targets), layout, pairs, tensors, split, order)

    def xy(c):
        v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        return v.x | (v.y << 8)

    t_xy = [xy(c) for c in targets]
    args = {}
    for (x, y), lst in zip(readers, lists):
        assert all(off + nbytes <= SRC_BYTES for _, off in lst) and all(off % 16 == 0 for _, off in lst)
        args[(x, y)] = [rec, slot, len(lst), len(t_xy)] + t_xy + [(t << 16) | (off >> 4) for t, off in lst]
        assert len(args[(x, y)]) <= MAX_ARGS, (label, len(args[(x, y)]))

    def rt_of(cores):
        rt = ttnn.RuntimeArgs()
        for x, y in cores:
            rt[x][y] = args[(x, y)]
        return rt

    one = lambda c: ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))  # noqa: E731
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    fmt = lambda i: [ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=TILE)]  # noqa: E731
    cbs = [
        ttnn.CBDescriptor(total_size=SRC_BYTES, core_ranges=grid, format_descriptors=fmt(CB_SRC)),
        ttnn.CBDescriptor(total_size=RING_BYTES, core_ranges=grid, format_descriptors=fmt(CB_DST)),
    ]
    groups = [(readers, noc)] if noc < 2 else [(readers[0::2], 0), (readers[1::2], 1)]
    kernels = [ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        core_ranges=ttnn.CoreRangeSet([one(c) for c in rd]),
        compile_time_args=[CB_SRC, CB_DST, nbytes, RING_BYTES, arm],
        runtime_args=rt_of(rd),
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1 if n else ttnn.DataMovementProcessor.RISCV_0,
            noc=ttnn.NOC.NOC_1 if n else ttnn.NOC.NOC_0,
        ),
    ) for rd, n in groups]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs), readers, lists, nbytes


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_l1_small_read_bench(mesh_device):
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
    runs = int(os.environ.get("L1SR_RUNS", "3"))
    labels = [a[0] for a in ARMS]
    arms = os.environ.get("L1SR_ARMS", ",".join(labels)).split(",")
    assert all(a in labels for a in arms) and len(ARMS) * 4 <= NREC and runs <= 4, (arms, runs)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    spec = ttnn.ShardSpec(crs, [NREC, 16], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * NREC, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    dummy = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                           ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"L1SR order {','.join(arms)} runs {runs}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at "
          f"L1 {rec:#x}", flush=True)  # fmt: skip
    slots, info = {}, {}
    for arm in arms:
        a = labels.index(arm)
        for r in range(runs):
            slots[(arm, r)] = 4 * a + r
            prog, readers, lists, nbytes = arm_program(mesh, gx, gy, rec, a, 4 * a + r)
            ttnn.generic_op([dummy, res], prog)
        info[arm] = (len(readers), len(lists[0]), nbytes)
        ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, NREC, 16) for c in ttnn.get_device_tensors(res)]
    bad, store = 0, {"arms": arms, "runs": runs, "grid": [gx, gy], "clk_mhz": CLK_MHZ, "rows": []}
    med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
    for arm in arms:
        nr, nreads, nbytes = info[arm]
        per = {"arm": arm, "chips": []}
        ts, tis, slow = [], [], []
        for t in chips:
            recs = []
            for r in range(runs):
                sl = slots[(arm, r)]
                run_t = []
                for core in range(gx * gy):
                    x = t[core, sl].tolist()
                    if x[0] != ((MAGIC << 16) | sl):
                        continue
                    dt, di = (x[3] - x[2]) & M32, (x[4] - x[2]) & M32
                    recs.append([r, core % gx, core // gx, dt, di, x[1]])
                    ts.append(dt / CLK_MHZ)
                    tis.append(di / CLK_MHZ)
                    run_t.append(dt / CLK_MHZ)
                if run_t:
                    slow.append(max(run_t))
            bad += len(recs) != runs * nr
            per["chips"].append(recs)
        store["rows"].append(per)
        print(f"L1SR {arm:9s}: {nr} readers x {nreads} reads of {nbytes} B; us a reader median {med(ts):.3f}, "
              f"slowest a run (median) {med(slow):.3f}; issue {med(tis):.3f}", flush=True)  # fmt: skip
    path = os.environ.get("L1SR_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT l1_small_read: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}",
          flush=True)  # fmt: skip
    for x in (res, dummy):
        ttnn.deallocate(x)
