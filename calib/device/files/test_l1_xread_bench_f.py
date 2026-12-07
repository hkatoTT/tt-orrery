"""(set f: the read requests' VC and per-reader targets in the reader's row / column,
tests/kernels/l1_xread_bench_vc.cpp.) Reads from other cores' L1 with the readers and the cores holding the data chosen
apart (on the device, many cores reading an L1-interleaved tensor slow down past ~1,000 reads in flight a chip, while
orrery does not). The kernel tests/kernels/l1_xread_bench.cpp (RISCV_0 / NoC 0, every read in flight at once): R reader
cores each read M times `bytes` from the L1 of T target cores (reader j's targets: the T list from its start on, up to
M of them in turn; the start spreads the readers evenly over the targets). Arms vary (i) whether the readers hold the
data too (targets = the readers, disjoint, or all), (ii) the read size at the same bytes a reader (512 B .. 4 KB),
(iii) the targets' count with 64 readers (spread over the cores apart from the readers; and one row of 8 as a
link-bound control). Each arm runs 1 + ORRERY_CALIB_L1XB_REPS (default 5) times; the times come from the profiler's final
report (each chip's generic_op rows in order: the arms' list is printed, "L1XB ARM k .."). ORRERY_CALIB_L1XB_ARMS=a,b,..
runs those labels only. Prints "L1XB DONE"; a failure is printed ("L1XB FAILED ..") and the test ends normally.

Run: ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_l1_xread_bench_f.py -s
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
KERNEL_VC = "tests/orrery_calib/kernels/l1_xread_bench_vc.cpp"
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
    if kind == "odd2":  # the other half of that checkerboard
        a, b = map(int, arg.split("-"))
        return [c for c in allc if a <= c[1] <= b and (c[0] + c[1]) % 2 == 1]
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


# ORRERY_CALIB_L1XB_SET=c: does a core slow down by serving and reading on the same NoC (its NIU)
# or by serving and reading at all? Rows 0-4's checkerboard halves read each other: each group (readers, targets,
# NoC) a kernel of its own (RISCV_0 on NoC 0 / RISCV_1 on NoC 1); arm numbers after set b's
ARMS_C = [
    ("c_split", [("every2 0-4", "odd2 0-4", 0), ("odd2 0-4", "every2 0-4", 1)], 32, 2048),  # read on one, serve on the other
    ("c_one0", [("every2 0-4", "odd2 0-4", 0), ("odd2 0-4", "every2 0-4", 0)], 32, 2048),  # both on NoC 0
    ("c_one1", [("every2 0-4", "odd2 0-4", 1), ("odd2 0-4", "every2 0-4", 1)], 32, 2048),  # both on NoC 1
    ("c_half0", [("every2 0-4", "odd2 0-4", 0)], 32, 2048),  # one half reads, the other serves only (NoC 0)
    ("c_half1", [("odd2 0-4", "every2 0-4", 1)], 32, 2048),  # the other way (NoC 1)
    ("c_split_m16", [("every2 0-4", "odd2 0-4", 0), ("odd2 0-4", "every2 0-4", 1)], 16, 2048),
    ("c_one0_m16", [("every2 0-4", "odd2 0-4", 0), ("odd2 0-4", "every2 0-4", 0)], 16, 2048),
]


# ORRERY_CALIB_L1XB_SET=d (after set c): which side of c_half1's collapse: the roles swapped (odd readers
# on NoC 0, even readers on NoC 1), the read count around the collapse (NoC 1, odd on even: 16 fine, 32 collapsed),
# both halves on NoC 0 at 24, and the targets in rows 5-9 (the paths apart from the readers' rows)
ARMS_D = [
    ("d_half0_odd", [("odd2 0-4", "every2 0-4", 0)], 32, 2048),
    ("d_half1_even", [("every2 0-4", "odd2 0-4", 1)], 32, 2048),
    ("d_half1_m20", [("odd2 0-4", "every2 0-4", 1)], 20, 2048),
    ("d_half1_m24", [("odd2 0-4", "every2 0-4", 1)], 24, 2048),
    ("d_half1_m28", [("odd2 0-4", "every2 0-4", 1)], 28, 2048),
    ("d_one0_m24", [("every2 0-4", "odd2 0-4", 0), ("odd2 0-4", "every2 0-4", 0)], 24, 2048),
    ("d_half1_far", [("odd2 0-4", "every2 5-9", 1)], 32, 2048),
    ("d_half0_far", [("every2 0-4", "odd2 5-9", 0)], 32, 2048),
]


# ORRERY_CALIB_L1XB_SET=e (after set d): what sets NoC 1's collapse in rows 0-4's checkerboard (c_half1,
# 30 readers x 32 x 2 KB: 10.9 us, 16 reads 1.9 us): the responses all crossing NoC 1's y wrap (readers rows 5-9 on
# targets rows 0-4) against none (NoC 0 the same way), the read size at the same bytes (packets x 2 / x 0.5), fewer
# readers (rows 0-1's 12), and a reader's reads in flight capped (a 5th field: at most that many, a trid each)
ARMS_E = [
    ("e_rev1", [("odd2 5-9", "every2 0-4", 1)], 32, 2048),
    ("e_rev0", [("every2 5-9", "odd2 0-4", 0)], 32, 2048),
    ("e_half1_1k", [("odd2 0-4", "every2 0-4", 1)], 64, 1024),
    ("e_half1_4k", [("odd2 0-4", "every2 0-4", 1)], 16, 4096),
    ("e_half1_r12", [("odd2 0-1", "every2 0-4", 1)], 32, 2048),
    ("e_half1_cap8", [("odd2 0-4", "every2 0-4", 1)], 32, 2048, 8),
    ("e_half1_cap4", [("odd2 0-4", "every2 0-4", 1)], 32, 2048, 4),
    ("e_one0_cap8", [("every2 0-4", "odd2 0-4", 0), ("odd2 0-4", "every2 0-4", 0)], 32, 2048, 8),
]


# ORRERY_CALIB_L1XB_SET=f (after set e): (1) the read requests' VC: every read request uses static VC 1
# (the firmware's NOC_CTRL), and a receiving NIU acts on one request packet per VC at a time (tt-isa-documentation,
# NoC ordering): does spreading the requests over the unicast request VCs 0..3 lift NoC 1's checkerboard collapse
# (c_half1) and NoC 0's both-halves one (c_one0)? (2) the paths: targets only in the reader's row (x only) / column
# (y only). Groups: (readers, targets, noc, sel, vc): sel "" all, "row" / "col" the reader's own; vc "" the
# firmware's (kernel vc_mode 0), "fK" static VC K, "rN" reader j's VC j % N, "t4" per read (j + i) % 4
ARMS_F = [
    ("f_half1_f1", [("odd2 0-4", "every2 0-4", 1, "", "f1")], 32, 2048),
    ("f_half1_f0", [("odd2 0-4", "every2 0-4", 1, "", "f0")], 32, 2048),
    ("f_half1_r4", [("odd2 0-4", "every2 0-4", 1, "", "r4")], 32, 2048),
    ("f_half1_r2", [("odd2 0-4", "every2 0-4", 1, "", "r2")], 32, 2048),
    ("f_half1_t4", [("odd2 0-4", "every2 0-4", 1, "", "t4")], 32, 2048),
    ("f_half0_r4", [("every2 0-4", "odd2 0-4", 0, "", "r4")], 32, 2048),
    ("f_one0_r4", [("every2 0-4", "odd2 0-4", 0, "", "r4"), ("odd2 0-4", "every2 0-4", 0, "", "r4")], 32, 2048),
    ("f_ref64_r4", [("first 64", "all", 0, "", "r4")], 32, 2048),
    ("f_row1", [("odd2 0-4", "every2 0-4", 1, "row", "")], 32, 2048),
    ("f_col1", [("odd2 0-4", "every2 0-4", 1, "col", "")], 32, 2048),
    ("f_row0", [("odd2 0-4", "every2 0-4", 0, "row", "")], 32, 2048),
    ("f_col0", [("odd2 0-4", "every2 0-4", 0, "col", "")], 32, 2048),
]


# ORRERY_CALIB_L1XB_SET=g (after set f: the x ring alone, f_row0 / f_row1, ran 1.1 .. 2.3 times the
# network model with its row's phase and the chip's harvest): flows on logical row 0 only (physical row 2), explicit
# (reader, [targets]) lists in logical x, a group's NoC; 32 x 2 KB unless said. g_one: one flow, the target k Tensix
# columns on; g_two_in: two readers on one target; g_two_out: one reader on two targets; g_row: row 0's 6 readers (odd
# x) on its 6 targets (even x), all-to-all as f_row; g_next / g_prev: each reader on its next / previous target only
def _row0(pairs):
    return [((r, 0), [(t, 0) for t in ts]) for r, ts in pairs]
_ALL6 = [(r, [0, 2, 4, 6, 8, 10]) for r in (1, 3, 5, 7, 9, 11)]
ARMS_G = (
    [(f"g_one{k}_n{n}", _row0([(0, [k])]), n, 32, 2048) for n in (0, 1) for k in (1, 3, 6, 11)]
    + [(f"g_one{k}_1k_n0", _row0([(0, [k])]), 0, 64, 1024) for k in (1, 6)]
    + [(f"g_two_in_n{n}", _row0([(0, [6]), (3, [6])]), n, 32, 2048) for n in (0, 1)]
    + [(f"g_two_out_n{n}", _row0([(0, [3, 6])]), n, 32, 2048) for n in (0, 1)]
    + [(f"g_row_n{n}", _row0(_ALL6), n, 32, 2048) for n in (0, 1)]
    + [("g_next_n0", _row0([(r, [(r + 1) % 12]) for r in (1, 3, 5, 7, 9, 11)]), 0, 32, 2048),
       ("g_prev_n0", _row0([(r, [r - 1]) for r in (1, 3, 5, 7, 9, 11)]), 0, 32, 2048)]
)


# ORRERY_CALIB_L1XB_SET=h (after set g: g_next_n0, 6 readers each on its next target, the 6 responses of
# ~16 hops all on one ring, ran 15.7 us against 4.75 us of link time; one flow 1.46 us at any distance): the ring's
# law: the number of such flows, the read size, the reads in flight, NoC 1 (each reader on its previous target there:
# the long way round in -x), the requests' VC spread, half the reads. (label, pairs, noc, m, bytes, cap, vc)
_NEXT = [(r, [(r + 1) % 12]) for r in (1, 3, 5, 7, 9, 11)]
_PREV = [(r, [r - 1]) for r in (1, 3, 5, 7, 9, 11)]
ARMS_H = (
    [(f"h_next{k}_n0", _row0(_NEXT[:k]), 0, 32, 2048, 0, "") for k in (1, 2, 3, 4, 6)]
    + [("h_next6_1k_n0", _row0(_NEXT), 0, 64, 1024, 0, ""), ("h_next6_4k_n0", _row0(_NEXT), 0, 16, 4096, 0, "")]
    + [("h_next6_cap4_n0", _row0(_NEXT), 0, 32, 2048, 4, ""), ("h_next6_cap8_n0", _row0(_NEXT), 0, 32, 2048, 8, "")]
    + [("h_next6_m16_n0", _row0(_NEXT), 0, 16, 2048, 0, ""), ("h_next6_r4_n0", _row0(_NEXT), 0, 32, 2048, 0, "r4")]
    + [("h_prev6_n1", _row0(_PREV), 1, 32, 2048, 0, ""), ("h_next6_n1", _row0(_NEXT), 1, 32, 2048, 0, "")]
)


def program_g(mesh, arm: int, pairs, noc: int, m: int, nbytes: int, cap: int = 0, vc: str = ""):
    """sets g / h: one kernel, reader j reads its own targets in turn (l1_xread_bench_vc.cpp); cap: a reader's reads
    in flight at most (0: all); vc: the requests' VC spec as set f's"""
    depth = max(d for d in range(1, MAX_TRIDS + 1) if m % d == 0)
    group = m // depth
    if cap:
        depth, group = cap, 1
    assert depth * group * nbytes <= DST_BYTES and 8 * nbytes <= SRC_BYTES
    one = lambda c: ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))  # noqa: E731
    readers = [r for r, _ in pairs]
    union = sorted({c for r, ts in pairs for c in [r] + ts})
    cr_all = ttnn.CoreRangeSet([one(c) for c in union])
    fmt = lambda i, b: [ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=b)]  # noqa: E731
    cbs = [
        ttnn.CBDescriptor(total_size=SRC_BYTES, core_ranges=cr_all, format_descriptors=fmt(CB_SRC, 2048)),
        ttnn.CBDescriptor(total_size=DST_BYTES, core_ranges=cr_all, format_descriptors=fmt(CB_DST, 2048)),
    ]
    def xy(c):
        v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        return v.x | (v.y << 8)
    rt = ttnn.RuntimeArgs()
    mode = vc_of(vc, 0)[0]
    for j, (r, ts) in enumerate(pairs):
        rt[r[0]][r[1]] = [m, len(ts)] + [xy(t) for t in ts] + ([vc_of(vc, j)[1]] if mode else [])
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL_VC,
        core_ranges=ttnn.CoreRangeSet([one(c) for c in readers]),
        compile_time_args=[CB_SRC, CB_DST, nbytes, depth, group, arm, 0, mode],
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1 if noc else ttnn.DataMovementProcessor.RISCV_0,
            noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0,
        ),
    )
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs)


def own_targets(readers, targets, sel):
    """per reader its targets: all, or those in its own logical row / column"""
    if not sel:
        return [list(targets)] * len(readers)
    k = 1 if sel == "row" else 0
    return [[t for t in targets if t[k] == r[k]] for r in readers]


def vc_of(spec, j):
    if spec.startswith("f"):
        return 1, int(spec[1:])
    if spec.startswith("r"):
        return 1, j % int(spec[1:])
    if spec == "t4":
        return 2, j % 4
    return 0, 1


def program_f(mesh, arm: int, groups, m: int, nbytes: int):
    """set f: groups = [(readers, targets, noc, sel, vc)], a kernel each (l1_xread_bench_vc.cpp)"""
    depth = max(d for d in range(1, MAX_TRIDS + 1) if m % d == 0)
    group = m // depth
    assert depth * group * nbytes <= DST_BYTES and 8 * nbytes <= SRC_BYTES
    one = lambda c: ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))  # noqa: E731
    union = sorted({c for rd, tg, *_ in groups for c in rd + tg})
    cr_all = ttnn.CoreRangeSet([one(c) for c in union])
    fmt = lambda i, b: [ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=b)]  # noqa: E731
    cbs = [
        ttnn.CBDescriptor(total_size=SRC_BYTES, core_ranges=cr_all, format_descriptors=fmt(CB_SRC, 2048)),
        ttnn.CBDescriptor(total_size=DST_BYTES, core_ranges=cr_all, format_descriptors=fmt(CB_DST, 2048)),
    ]
    kernels = []
    for gi, (readers, targets, noc, sel, vc) in enumerate(groups):
        def xy(c):
            v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
            return v.x | (v.y << 8)
        rt = ttnn.RuntimeArgs()
        mode = vc_of(vc, 0)[0]
        for j, (r, own) in enumerate(zip(readers, own_targets(readers, targets, sel))):
            n_t = min(m, len(own))
            start = (j * m + (j if m % len(own) == 0 else 0)) % len(own)
            lst = [own[(start + k) % len(own)] for k in range(n_t)]
            rt[r[0]][r[1]] = [m, len(lst)] + [xy(t) for t in lst] + ([vc_of(vc, j)[1]] if mode else [])
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL_VC,
            core_ranges=ttnn.CoreRangeSet([one(c) for c in readers]),
            compile_time_args=[CB_SRC, CB_DST, nbytes, depth, group, arm, gi, mode],
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1 if noc else ttnn.DataMovementProcessor.RISCV_0,
                noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0,
            ),
        ))
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def program_groups(mesh, arm: int, groups, m: int, nbytes: int, cap: int = 0):
    """set c: groups = [(readers, targets, noc)], a kernel each; cap: a reader's reads in flight at most (0: all)"""
    depth = max(d for d in range(1, MAX_TRIDS + 1) if m % d == 0)
    group = m // depth
    if cap:
        depth, group = cap, 1
    assert depth * group * nbytes <= DST_BYTES and 8 * nbytes <= SRC_BYTES
    one = lambda c: ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))  # noqa: E731
    union = sorted({c for rd, tg, _ in groups for c in rd + tg})
    cr_all = ttnn.CoreRangeSet([one(c) for c in union])
    fmt = lambda i, b: [ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=b)]  # noqa: E731
    cbs = [
        ttnn.CBDescriptor(total_size=SRC_BYTES, core_ranges=cr_all, format_descriptors=fmt(CB_SRC, 2048)),
        ttnn.CBDescriptor(total_size=DST_BYTES, core_ranges=cr_all, format_descriptors=fmt(CB_DST, 2048)),
    ]
    kernels = []
    for gi, (readers, targets, noc) in enumerate(groups):
        t_xy = []
        for x, y in targets:
            v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            t_xy.append(v.x | (v.y << 8))
        rt = ttnn.RuntimeArgs()
        lists, _ = plan(readers, targets, m)
        for (x, y), lst in zip(readers, lists):
            rt[x][y] = [m, len(lst)] + [t_xy[k] for k in lst]
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL,
            core_ranges=ttnn.CoreRangeSet([one(c) for c in readers]),
            compile_time_args=[CB_SRC, CB_DST, nbytes, depth, group, arm, gi],
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1 if noc else ttnn.DataMovementProcessor.RISCV_0,
                noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0,
            ),
        ))
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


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
        if os.environ.get("ORRERY_CALIB_L1XB_SET", "a") in ("g", "h"):
            which_h = os.environ.get("ORRERY_CALIB_L1XB_SET") == "h"
            base_g = len(ARMS) + len(ARMS_B) + len(ARMS_C) + len(ARMS_D) + len(ARMS_E) + len(ARMS_F)
            if which_h:
                base_g += len(ARMS_G)
            arms_gh = ARMS_H if which_h else [a + (0, "") for a in ARMS_G]
            for k, (label, pairs, noc, m, nbytes, cap, vc) in enumerate(arms_gh):
                arm = base_g + k
                if only and label not in only:
                    continue
                desc = "; ".join(f"{r} on {ts}" for r, ts in pairs)
                print(f"L1XB ARM {arm} {label}: NoC {noc}, {m} x {nbytes} B, cap {cap or 'all'}, vc '{vc}', runs {1 + reps}: {desc}", flush=True)
                try:
                    prog = program_g(mesh_device, arm, pairs, noc, m, nbytes, cap, vc)
                    for _ in range(1 + reps):
                        ttnn.deallocate(ttnn.generic_op([dummy, out()], prog))
                    ttnn.synchronize_device(mesh_device)
                except Exception as e:  # noqa: BLE001 (printed; the rest of the arms still run)
                    print(f"L1XB FAILED {label}: {e!r}", flush=True)
                    traceback.print_exc()
            print("L1XB DONE", flush=True)
            return
        if os.environ.get("ORRERY_CALIB_L1XB_SET", "a") == "f":
            base_f = len(ARMS) + len(ARMS_B) + len(ARMS_C) + len(ARMS_D) + len(ARMS_E)
            for k, (label, gspec, m, nbytes) in enumerate(ARMS_F):
                arm = base_f + k
                if only and label not in only:
                    continue
                groups = [(cores_of(grid, rd), cores_of(grid, tg), noc, sel, vc) for rd, tg, noc, sel, vc in gspec]
                desc = "; ".join(f"{len(g[0])} readers ({sp[0]}) on {len(g[1])} targets ({sp[1]}) NoC {sp[2]} sel '{sp[3]}' vc '{sp[4]}'"
                                 for g, sp in zip(groups, gspec))
                print(f"L1XB ARM {arm} {label}: {desc}, {m} x {nbytes} B, cap all, runs {1 + reps}", flush=True)
                try:
                    prog = program_f(mesh_device, arm, groups, m, nbytes)
                    for _ in range(1 + reps):
                        ttnn.deallocate(ttnn.generic_op([dummy, out()], prog))
                    ttnn.synchronize_device(mesh_device)
                except Exception as e:  # noqa: BLE001 (printed; the rest of the arms still run)
                    print(f"L1XB FAILED {label}: {e!r}", flush=True)
                    traceback.print_exc()
            print("L1XB DONE", flush=True)
            return
        if os.environ.get("ORRERY_CALIB_L1XB_SET", "a") in ("c", "d", "e"):
            which = os.environ.get("ORRERY_CALIB_L1XB_SET")
            arms_x = {"c": ARMS_C, "d": ARMS_D, "e": ARMS_E}[which]
            base_x = len(ARMS) + len(ARMS_B) + {"c": 0, "d": len(ARMS_C), "e": len(ARMS_C) + len(ARMS_D)}[which]
            for k, spec_x in enumerate(arms_x):
                label, gspec, m, nbytes = spec_x[:4]
                cap = spec_x[4] if len(spec_x) > 4 else 0
                arm = base_x + k
                if only and label not in only:
                    continue
                groups = [(cores_of(grid, rd), cores_of(grid, tg), noc) for rd, tg, noc in gspec]
                desc = "; ".join(f"{len(r)} readers ({rd}) on {len(t)} targets ({tg}) NoC {noc}"
                                 for (r, t, _), (rd, tg, noc) in zip(groups, gspec))
                print(f"L1XB ARM {arm} {label}: {desc}, {m} x {nbytes} B, cap {cap or 'all'}, runs {1 + reps}", flush=True)
                try:
                    prog = program_groups(mesh_device, arm, groups, m, nbytes, cap)
                    for _ in range(1 + reps):
                        ttnn.deallocate(ttnn.generic_op([dummy, out()], prog))
                    ttnn.synchronize_device(mesh_device)
                except Exception as e:  # noqa: BLE001 (printed; the rest of the arms still run)
                    print(f"L1XB FAILED {label}: {e!r}", flush=True)
                    traceback.print_exc()
            print("L1XB DONE", flush=True)
            return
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
