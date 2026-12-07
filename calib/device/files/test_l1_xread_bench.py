"""Reads from other cores' L1 with the readers and the cores holding the data chosen apart (on the device,
many cores reading an L1-interleaved tensor slow down past ~1,000 reads in flight a chip, while
orrery does not). The kernel tests/kernels/l1_xread_bench.cpp (RISCV_0 / NoC 0, every read in flight at once): R reader
cores each read M times `bytes` from the L1 of T target cores (reader j's targets: the T list from its start on, up to
M of them in turn; the start spreads the readers evenly over the targets). Arms vary (i) whether the readers hold the
data too (targets = the readers, disjoint, or all), (ii) the read size at the same bytes a reader (512 B .. 4 KB),
(iii) the targets' count with 64 readers (spread over the cores apart from the readers; and one row of 8 as a
link-bound control). Each arm runs 1 + ORRERY_CALIB_L1XB_REPS (default 5) times; the times come from the profiler's final
report (each chip's generic_op rows in order: the arms' list is printed, "L1XB ARM k .."). ORRERY_CALIB_L1XB_ARMS=a,b,..
runs those labels only. Prints "L1XB DONE"; a failure is printed ("L1XB FAILED ..") and the test ends normally.

Run: ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_l1_xread_bench.py -s
"""

from __future__ import annotations

import collections
import os
import traceback

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib.calib_common import DEVICE_PARAMS_TRACE, MESH_SHAPE, mapper  # noqa: E402

KERNEL = "tests/orrery_calib/kernels/l1_xread_bench.cpp"
CB_SRC, CB_DST = 0, 1
SRC_BYTES = 32 * 1024  # 8 slots of the largest read on every reader and target
DST_BYTES = 64 * 1024  # the readers' ring: M x bytes (64 KB a reader at most)
MAX_TRIDS = 14


def cores_of(grid, which: str) -> list:
    """'all', 'first N', 'last N', 'rows A-B' (logical rows, every column), 'spread K' (K evenly spaced among the
    cores after the first 64: apart from 'first 64')"""
    allc = [(i % grid.x, i // grid.x) for i in range(grid.x * grid.y)]
    if which == "all":
        return allc
    kind, arg = which.split(" ")
    if kind == "first":
        return allc[: int(arg)]
    if kind == "last":
        return allc[-int(arg) :]
    if kind == "rows":
        a, b = map(int, arg.split("-"))
        return [c for c in allc if a <= c[1] <= b]
    if kind == "every2":  # every other core of logical rows A-B (a checkerboard: half of each row)
        a, b = map(int, arg.split("-"))
        return [c for c in allc if a <= c[1] <= b and (c[0] + c[1]) % 2 == 0]
    if kind == "spread":
        n, pool = int(arg), allc[64:]
        return [pool[(i * len(pool)) // n] for i in range(n)]
    raise ValueError(which)


# (label, readers, targets, M reads a reader, bytes a read)
ARMS = [
    # the reference: L1-interleaved reads (64 readers x 32 x 2 KB over all cores, ~17 a target; 32 light)
    ("ref64_all", "first 64", "all", 32, 2048),
    ("ref32_all", "first 32", "all", 32, 2048),
    # (i) the readers holding the data or not (60 readers = rows 0-4; 60 targets)
    ("i_disjoint", "rows 0-4", "rows 5-9", 32, 2048),
    ("i_same", "rows 0-4", "rows 0-4", 32, 2048),
    ("i_all", "rows 0-4", "all", 32, 2048),
    # (ii) the read size, 64 KB a reader, 64 readers over all cores (and 32 readers: the light side)
    ("ii_512", "first 64", "all", 128, 512),
    ("ii_1k", "first 64", "all", 64, 1024),
    ("ii_4k", "first 64", "all", 16, 4096),
    ("ii_512_r32", "first 32", "all", 128, 512),
    # (iii) the targets' count, 64 readers x 32 x 2 KB, the targets spread over the cores apart from the readers
    ("iii_t8", "first 64", "spread 8", 32, 2048),
    ("iii_t16", "first 64", "spread 16", 32, 2048),
    ("iii_t32", "first 64", "spread 32", 32, 2048),
    ("iii_t56", "first 64", "spread 56", 32, 2048),
    ("iii_t8row", "first 64", "last 8", 32, 2048),  # one row's 8 cores: the row's links carry every response
    # a target's load without the chip's: 16 readers on 8 targets (64 a target), 32 readers on 56 (18 a target)
    ("iii_r16_t8", "first 16", "spread 8", 32, 2048),
    ("iii_r32_t56", "first 32", "spread 56", 32, 2048),
]


# ORRERY_CALIB_L1XB_SET=b: the second set (the readers also serving: what makes it ~2x slower), arm numbers from 16 on
# (a 6th field: the readers' NoC, RISCV_1 on NoC 1 when 1)
ARMS_B = [
    ("b_same", "rows 0-4", "rows 0-4", 32, 2048),  # = i_same (the reference of this set)
    ("b_disjoint", "rows 0-4", "rows 5-9", 32, 2048),  # = i_disjoint
    ("b_same_n1", "rows 0-4", "rows 0-4", 32, 2048, 1),
    ("b_disjoint_n1", "rows 0-4", "rows 5-9", 32, 2048, 1),
    ("b_same_half", "every2 0-4", "every2 0-4", 32, 2048),  # 30 cores, each a reader and a target
    ("b_half_on_all", "every2 0-4", "rows 0-4", 32, 2048),  # 30 readers on all 60 of the rows (half serve only)
    ("b_same_1k", "rows 0-4", "rows 0-4", 64, 1024),
    ("b_same_m16", "rows 0-4", "rows 0-4", 16, 2048),  # half the reads a reader
    ("b_all120", "all", "all", 32, 2048),  # every core a reader and a target (120 x 32 on the device: 25.14 us)
]


def plan(readers, targets, m: int):
    """reader j's targets (indices into targets) in its read order, and the reads each target serves"""
    n_t = min(m, len(targets))
    lists, load = [], collections.Counter()
    for j in range(len(readers)):
        # (m a multiple of T: every reader reads every target m / T times; start at j so the readers do not all
        # begin on the same target)
        start = (j * m + (j if m % len(targets) == 0 else 0)) % len(targets)
        lst = [(start + k) % len(targets) for k in range(n_t)]
        lists.append(lst)
        for i in range(m):
            load[lst[i % n_t]] += 1
    return lists, load


def program(mesh, arm: int, readers, targets, m: int, nbytes: int, noc: int = 0):
    depth = max(d for d in range(1, MAX_TRIDS + 1) if m % d == 0)  # depth x group = M: every read in flight
    group = m // depth
    assert depth * group * nbytes <= DST_BYTES and 8 * nbytes <= SRC_BYTES
    t_xy = []
    for x, y in targets:
        v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        t_xy.append(v.x | (v.y << 8))
    union = sorted(set(readers) | set(targets))
    one = lambda c: ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))  # noqa: E731
    cr_all = ttnn.CoreRangeSet([one(c) for c in union])
    cr_rd = ttnn.CoreRangeSet([one(c) for c in readers])
    rt = ttnn.RuntimeArgs()
    lists, _ = plan(readers, targets, m)
    for (x, y), lst in zip(readers, lists):
        rt[x][y] = [m, len(lst)] + [t_xy[k] for k in lst]
    fmt = lambda i, b: [ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=b)]  # noqa: E731
    # (CB_SRC first, on the readers and targets alike: the same address on every core of the union, the kernel reads
    # the targets' L1 at its own CB_SRC's address)
    cbs = [
        ttnn.CBDescriptor(total_size=SRC_BYTES, core_ranges=cr_all, format_descriptors=fmt(CB_SRC, 2048)),
        ttnn.CBDescriptor(total_size=DST_BYTES, core_ranges=cr_all, format_descriptors=fmt(CB_DST, 2048)),
    ]
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        core_ranges=cr_rd,
        # (the arm's number last, unused by the kernel: generic_op caches a program by its CT args, cores and CBs)
        compile_time_args=[CB_SRC, CB_DST, nbytes, depth, group, arm],
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1 if noc else ttnn.DataMovementProcessor.RISCV_0,
            noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0,
        ),
    )
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs)


@pytest.mark.timeout(400)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_l1_xread_bench(mesh_device):
    try:
        reps = int(os.environ.get("ORRERY_CALIB_L1XB_REPS", "5"))
        only = set(filter(None, os.environ.get("ORRERY_CALIB_L1XB_ARMS", "").split(",")))
        grid = mesh_device.compute_with_storage_grid_size()
        rep = mapper(mesh_device, (None, None))
        dummy = ttnn.from_torch(
            torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
            mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        def out():
            return ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
            )

        print(f"\nL1XB grid {grid.x}x{grid.y}, runs a arm 1 + {reps}", flush=True)
        arms = ARMS_B if os.environ.get("ORRERY_CALIB_L1XB_SET", "a") == "b" else ARMS
        base = len(ARMS) if arms is ARMS_B else 0
        for k, spec in enumerate(arms):
            arm = base + k
            label, rd, tg, m, nbytes = spec[:5]
            noc = spec[5] if len(spec) > 5 else 0
            if only and label not in only:
                continue
            readers, targets = cores_of(grid, rd), cores_of(grid, tg)
            _, load = plan(readers, targets, m)
            v = [load[k] for k in range(len(targets))]
            print(
                f"L1XB ARM {arm} {label}: {len(readers)} readers ({rd}), {len(targets)} targets ({tg}), "
                f"{m} x {nbytes} B, NoC {noc}, {len(readers) * m} reads in flight, a target {min(v)}..{max(v)}, "
                f"runs {1 + reps}",
                flush=True,
            )
            try:
                prog = program(mesh_device, arm, readers, targets, m, nbytes, noc)
                for _ in range(1 + reps):
                    ttnn.deallocate(ttnn.generic_op([dummy, out()], prog))
                ttnn.synchronize_device(mesh_device)
            except Exception as e:  # noqa: BLE001 (printed; the rest of the arms still run)
                print(f"L1XB FAILED {label}: {e!r}", flush=True)
                traceback.print_exc()
        print("L1XB DONE", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"L1XB FAILED setup: {e!r}", flush=True)
        traceback.print_exc()
