"""DRAM reads shaped like the experts op's two weight streams (orrery's per-row and gate | up / down shares):
the 64 gate | up cores (logical x 4-11, y 0-7) each read only bank x - 4 (its grid
column's bank, as the op's W1 stream), with 2 x 4 requests of 8 pages in flight; the 32 down cores (logical x 0-3,
y 0-7, q = 4 y + x) each read only bank q mod 8 (as the op's W2 stream), with fewer in flight. orrery makes the op's
gate | up stream finish its last items late and the down stream finish early against the device (the last
items' GC-PART waits 26k against 3k cycles; the device's down reads end with gate | up's, orrery's 25-33k after), and
gives the deep W1 ring a gain the device does not have. This bench asks how the device shares a bank between
the two kinds of reader with no compute in the way, and which grid rows of each kind lag.

tests/kernels/dram_wq_bench.cpp (test_dram_wq_bench.py's kernel, role 0: the reader, unchanged) through ttnn.generic_op
on every chip, one program an arm, each run DRAM_MIX_RUNS (3) times; every core times itself on the wall clock and
writes a record into an L1 shard (no profiler). Request i of a core from page first + i 72 (its bank, the next request 9
bank-local pages on), first = core index x 896 + bank.

  arms (DRAM_MIX_ARMS, default all), each kind: (RISC, NoC, ids in flight x requests an id, requests):
  gu      gate | up only:  NCRISC NoC 0, 2 x 4, 90
  dn1     down only:       NCRISC NoC 0, 1 x 4, 40
  mix1    gu + dn1 together
  mix2    gu + down with 2 x 4 in flight, 40
  gub     gate | up only, both NoCs (the op's form): NCRISC NoC 0 1 x 4, 45 and BRISC NoC 1 1 x 4, 45
  mixb    gub + down both NoCs: NCRISC NoC 0 1 x 2, 20 and BRISC NoC 1 1 x 2, 20
  c0, c1, c3, c5, c7   one grid column (4 + b) alone on its bank b: NCRISC NoC 0, 2 x 4, 90
  gu11    gu with 1 x 1 in flight
  p02 p13 p0123 p4567 p04 p15  those grid columns together, each on its bank
  e30 e37 e07 e307 e012 e4567 f01 f07  bank 3's (e) or bank 1's (f) readers at those rows only

Prints "DRAM_MIX" lines (per arm and kind: the time per grid row, the median over the chips and runs, and the slowest
core) and a "RESULT" line; DRAM_MIX_JSON: every chip's records (gzip JSON).

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dram_mix_bench.py -s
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
K, N = 16384, 7168
PAGE = 1088
BANKS = 8
CB = 0
SPAN, STEP = 896, 72
NREC = 240  # record slots a core: arm x run (NCRISC), + 120 (BRISC); 120 / 60 before the e / f arms
BR_SLOT = 120
M32 = 0xFFFFFFFF
MAGIC = 0xD3A1
CLK_MHZ = 1350.0
GU = [(x, y) for y in range(8) for x in range(4, 12)]
DN = [(x, y) for y in range(8) for x in range(4)]
# arm: [(kind, cores, risc 1 NCRISC / 0 BRISC, noc, depth, group, count)]
ARMS = {
    "gu": [("gu", GU, 1, 0, 2, 4, 90)],
    "dn1": [("dn", DN, 1, 0, 1, 4, 40)],
    "mix1": [("gu", GU, 1, 0, 2, 4, 90), ("dn", DN, 1, 0, 1, 4, 40)],
    "mix2": [("gu", GU, 1, 0, 2, 4, 90), ("dn", DN, 1, 0, 2, 4, 40)],
    "gub": [("gu", GU, 1, 0, 1, 4, 45), ("gu", GU, 0, 1, 1, 4, 45)],
    "mixb": [("gu", GU, 1, 0, 1, 4, 45), ("gu", GU, 0, 1, 1, 4, 45), ("dn", DN, 1, 0, 1, 2, 20),
             ("dn", DN, 0, 1, 1, 2, 20)],
    # one grid column alone (its 8 cores, one a row, on its bank: is the row staircase of gu the bank's own
    # or the other banks' traffic's), and gu with 1 read in flight a core
    **{f"c{b}": [("gu", [(4 + b, y) for y in range(8)], 1, 0, 2, 4, 90)] for b in (0, 1, 3, 5, 7)},
    "gu11": [("gu", GU, 1, 0, 1, 1, 90)],
    # a few grid columns together, each on its bank, as in gu: the banks sharing NoC 0's DRAM column x = 0
    # (0 / 1 / 2 / 3: endpoints y 11 / 2 / 9 / 5) or x = 9 (4 .. 7), or one on each: where does gu's staircase come from
    **{f"p{''.join(map(str, bs))}": [("gu", [(4 + b, y) for y in range(8)], 1, 0, 2, 4, 90) for b in bs]
       for bs in ((0, 2), (1, 3), (0, 1, 2, 3), (4, 5, 6, 7), (0, 4), (1, 5))},
    # a few readers of one bank at chosen rows (each its own kernel): the endpoint's arbitration. Bank 3 (column
    # 7, NoC 0 endpoint (0, 5): row 3 comes in from the west, rows 0-2 down the column without its wrap, rows 4-7 after
    # it), bank 1 (column 5, endpoint (0, 2): row 0 from the west, the others down the column after its wrap)
    **{f"e{''.join(map(str, rs))}": [("gu", [(7, y)], 1, 0, 2, 4, 90) for y in rs]
       for rs in ((3, 0), (3, 7), (0, 7), (3, 0, 7), (0, 1, 2), (4, 5, 6, 7))},
    **{f"f{''.join(map(str, rs))}": [("gu", [(5, y)], 1, 0, 2, 4, 90) for y in rs] for rs in ((0, 1), (0, 7))},
}


def bank_of(kind, x, y):
    return x - 4 if kind == "gu" else (4 * y + x) % BANKS


def arm_program(w, rec: int, arm: str, slot: int):
    addr = w.buffer_address()
    acc = ttnn.TensorAccessorArgs(w).get_compile_time_args()
    kernels, cbs, all_cores = [], [], []
    for kind, cores, risc, noc, depth, group, count in ARMS[arm]:
        rt = ttnn.RuntimeArgs()
        for x, y in cores:
            i = GU.index((x, y)) if kind == "gu" else 64 + DN.index((x, y))
            first = i * SPAN + bank_of(kind, x, y)
            assert first % BANKS == bank_of(kind, x, y)
            assert (first + STEP * (count - 1)) // BANKS + 8 <= K * N // (32 * 32) // BANKS
            rt[x][y] = [addr, first, count, 8, STEP, depth, group, rec, slot + (0 if risc else BR_SLOT)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*cores[0]), ttnn.CoreCoord(*cores[-1]))])
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=crs, compile_time_args=[CB, 0] + acc, runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1 if risc else ttnn.DataMovementProcessor.RISCV_0,
                noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0),
        ))  # fmt: skip
        if cores[0] not in all_cores:
            all_cores.append(cores[0])
            cbs.append(ttnn.CBDescriptor(
                total_size=2 * 4 * 8 * PAGE, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.bfloat8_b,
                                                            page_size=PAGE)],
            ))  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
# (no fabric: the bench needs none, and with the watcher the fabric's eth program outgrows the kernel config area,
# ACTIVE_ETH 31,808 against 26,624 B: a watcher run stops at the open)
@pytest.mark.parametrize("device_params", [{k: v for k, v in DEVICE_PARAMS_TRACE.items() if not k.startswith("fabric")}],
                         indirect=True)
def test_dram_mix_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    assert grid.x >= 12 and grid.y >= 8, (grid.x, grid.y)
    assert mesh.dram_grid_size().x == BANKS
    runs = int(os.environ.get("DRAM_MIX_RUNS", "3"))
    arms = os.environ.get("DRAM_MIX_ARMS", ",".join(ARMS)).split(",")
    assert all(a in ARMS for a in arms) and len(ARMS) * 3 <= BR_SLOT and runs <= 3, (arms, runs)
    gx, gy = grid.x, grid.y
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    spec = ttnn.ShardSpec(crs, [NREC, 16], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * NREC, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, K, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh,
                                       ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"DRAM_MIX order {','.join(arms)} runs {runs}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at L1 "
          f"{rec:#x}", flush=True)  # fmt: skip
    slots = {}
    for arm in arms:
        a = list(ARMS).index(arm)
        for r in range(runs):
            slots[(arm, r)] = 3 * a + r
            ttnn.generic_op([w, out, res], arm_program(w, rec, arm, 3 * a + r))
        ttnn.synchronize_device(mesh)
        print(f"DRAM_MIX arm {arm} done", flush=True)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, NREC, 16) for c in ttnn.get_device_tensors(res)]
    bad, store = 0, {"arms": arms, "runs": runs, "grid": [gx, gy], "clk_mhz": CLK_MHZ, "rows": []}
    med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
    for arm in arms:
        per = {"arm": arm, "chips": []}
        rows, worst = {}, {}
        want = sum(len(c[1]) for c in ARMS[arm])
        for t in chips:
            recs, n = [], 0
            for r in range(runs):
                slow = {}
                for br in (0, BR_SLOT):
                    sl = slots[(arm, r)] + br
                    for core in range(gx * gy):
                        x = t[core, sl].tolist()
                        if x[0] != ((MAGIC << 16) | sl):
                            continue
                        lx, ly = core % gx, core // gx
                        kind = "gu" if lx >= 4 else "dn"
                        dt = (x[3] - x[2]) & M32
                        recs.append([r, lx, ly, 1 if br else 0, dt, x[4], (x[8] - x[2]) & M32, x[9], x[2]])
                        rows.setdefault((kind, ly), []).append(dt / CLK_MHZ)
                        slow[kind] = max(slow.get(kind, 0), dt / CLK_MHZ)
                        n += 1
                for k_, v in slow.items():
                    worst.setdefault(k_, []).append(v)
            bad += n != runs * want
            per["chips"].append(recs)
        store["rows"].append(per)
        for kind in ("gu", "dn"):
            line = " ".join(f"{y}:{med(rows[(kind, y)]):.1f}" for y in range(8) if (kind, y) in rows)
            if line:
                print(f"DRAM_MIX {arm:5s} {kind}: per grid row (us, median over chips and runs) {line}; slowest core "
                      f"{med(worst[kind]):.1f} us", flush=True)  # fmt: skip
    path = os.environ.get("DRAM_MIX_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT dram_mix: {len(arms)} arms x {runs} runs on {len(chips)} chips; record sets short {bad}", flush=True)
    for x in (res, w, out):
        ttnn.deallocate(x)
