"""The NoC multicast's rate on Blackhole, measured on our own (for orrery): the experts
op's GC-XCOL multicasts a 256 KB slice of x from a grid column's top core to the 7 cores below it (NoC 1, the
rectangle from the column's bottom core to its top one, the sender in it) and runs at ~17 B/c on the device, against
~58 B/c for one core's back-to-back 2 KB unicasts; orrery runs it at the link's rate. tests/kernels/
nocmc_bench.cpp through ttnn.generic_op on every chip, three programs:
  brisc     core logical (0, 0), BRISC on NoC 0: writes of 2 / 8 / 32 / 128 / 256 KB to (0, 1), and multicasts of 2 /
            32 / 256 KB to (0, 1) .. (0, k), k = 1 / 3 / 7 (the sender left out of the rectangle)
  ncrisc    the same on NCRISC, NoC 1, the multicasts as the op's (the rectangle (0, k) .. (0, 0): the sender in it)
  contend   the cores logical (x, 0), x = 0 .. 7, NCRISC on NoC 1 at once: each a 256 KB multicast down its own column
            ((x, 7) .. (x, 0), 7 others), as the op's 8 top cores in GC-XCOL
  rect      core logical (0, 8), BRISC on NoC 1 (outside the rectangles): multicasts of 2 / 8 / 32 KB to the rectangles
            of the 8 x 8 cores below it: 1 x 2, 1 x 8 (a column), 8 x 1 (a row), 4 x 8, 8 x 4, 8 x 8 (as the experts op's
            builder 0 multicasting its records to the 64 gate | up and the 32 down cores, RB-GO)
  row       core logical (0, 9), NCRISC on NoC 1: multicasts of 2 / 8 / 32 KB to (1, 9) .. (8, 9), the rest of
            its own row (the router matmul's x, kernels/router/rm_x.cpp: the sender just outside the rectangle, NoC 1's
            corner order), one at a time and back to back; and 32 KB back to back on to (1, 9) .. (4, 9)
  rects     the rect arm's sender, back to back: 8 / 32 KB to 8 x 1, 8 x 8, 1 x 8
  tiny      core (0, 9), NCRISC on NoC 1: 16 / 256 B multicasts to (1, 9) .. (8, 9) (a semaphore's size), one at a
            time and back to back
  linked    core (0, 9), NCRISC on NoC 1, to (1, 9) .. (8, 9): 8 / 32 KB streams unlinked (kind 2) and linked
            (kind 4), and each followed by a 4-byte semaphore multicast with the data linked (kind 5, rm_x.cpp's form)
            and unlinked (kind 6): whether a linked multicast's next packet skips the path's fixed cost (orrery's
            noc_mc_linked)
  rmx       core (0, 9), NCRISC on NoC 1, to (1, 9) .. (8, 9): the router matmul's x sender's form (rm_x.cpp):
            32 KB chunks of 2 KB DRAM reads, 4 chunks ahead, alone (kind 7) and each chunk then multicast with its
            semaphore, linked (kind 8) and unlinked (kind 9); and the multicasts alone (kind 5): what the reads and the
            multicasts cost together on one core (orrery's router RM-X)
  lrect     the rect sender (0, 8), BRISC on NoC 1: 32 KB to 8 x 8 and to the column 1 x 8, unlinked / linked /
            linked + semaphore (kinds 2 / 4 / 5): whether a linked multicast skips the path's fixed cost on these shapes
  lrow0     core (0, 9), BRISC on NoC 0: the same to (1, 9) .. (8, 9)
  xproj     decode_matmul's x (decode_matmul_ctrl.cpp: RISCV_0 on NoC 1, the x_proj form kc 128 / x_chunk 8):
            core (0, 0) to the whole grid (NoC 1's corner order, the sender in it, the others counted), 16 KB chunks of
            2 KB DRAM reads, 4 chunks ahead, each chunk then multicast linked with its 4-byte semaphore (kind 8), the
            multicasts alone (kind 5) and the reads alone (kind 7), 16 chunks: whether a linked multicast's next packet
            and semaphore skip the path's fixed cost on a rectangle of the whole grid (lrect goes to 8 x 8)
  xprojbg   xproj with every core of the grid (the sender's too) streaming DRAM reads on NCRISC / NoC 0 meanwhile
            (kernels/nocmc_bg.cpp: 8 KB requests, 4 in flight, 1 MB a core), as decode_matmul's weight stream under its
            x multicast: what the receivers' landing and the DRAM's load cost the x phase (orrery's X zone of x_proj with
            linked + the port's L1 side is 0.90 of the device's on a captured x_proj decode matmul)
  xprojbgs  xprojbg with the background on the sender's core only, xprojbgr on the receivers only (the sender's
            core without it), xprojbgq on every fourth receiver: where the multicast's slowdown under the background
            comes from (on the device 741.5 -> 872.5 cycles a chunk with every core streaming; orrery unchanged)
  xprojbgr1 xprojbgr with the receivers' requests 1 / 2 / 8 in flight (xprojbgr1 / 2 / 8) and 2 KB requests 4 in
            flight (xprojbgr2k): how the multicast's slowdown goes with the rate and the size of the responses landing
  row0      core (0, 9), BRISC on NoC 0: 32 KB to (1, 9) .. (8, 9) one at a time and back to back, 8 KB back to
            back, and 2 KB writes back to back to (1, 9)
Each case: `reps` transfers one at a time (each waits for its barrier), timed by the kernel on the chip's wall clock,
twice (the warm run reported). Per case: cycles a transfer and bytes a cycle (median over the chips). Prints "NOCMC"
lines and a "RESULT" line.

    NOCMC_JSON   a path for every chip's records (JSON)
    NOCMC_ARMS   the arms (default all)

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_nocmc_bench.py -s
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

KERNEL = "tests/orrery_calib/kernels/nocmc_bench.cpp"
BG_KERNEL = "tests/orrery_calib/kernels/nocmc_bg.cpp"  # (the xprojbg arms' background)
BG_TOTAL, BG_REQ, BG_INFLIGHT, BG_PAGES = 1024 * 1024, 8 * 1024, 4, 256  # (xprojbg's background, a core)
SLOTS = 32  # record slots an arm (brisc, ncrisc, contend)
M32 = 0xFFFFFFFF
KB = 1024
REPS = {16: 64, 256: 64, 2 * KB: 64, 8 * KB: 32, 16 * KB: 16, 32 * KB: 16, 128 * KB: 8, 256 * KB: 4}
AREA = 256 * KB


def cases(mesh, noc: int) -> list:
    """(name, kind, (x0, y0, x1, y1) NoC coordinates, dests, size) for core (0, 0) on `noc`."""
    v = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
    out = [(f"write {s // KB} KB to (0, 1)", 0, (v(0, 1).x, v(0, 1).y, 0, 0), 1, s) for s in REPS]
    for k in (1, 3, 7):
        if noc == 0:  # (the sender left out: (0, 1) .. (0, k))
            rect = (v(0, 1).x, v(0, 1).y, v(0, k).x, v(0, k).y)
        else:  # (as the op: from the column's bottom core to its top one, the sender in it)
            rect = (v(0, k).x, v(0, k).y, v(0, 0).x, v(0, 0).y)
        out += [(f"multicast {s // KB} KB to {k}", 1, rect, k, s) for s in (2 * KB, 32 * KB, 256 * KB)]
    assert len(out) <= SLOTS
    return out


RECTS = [(1, 2), (1, 8), (8, 1), (4, 8), (8, 4), (8, 8)]  # (columns, rows) of the logical cores (0 .., 0 ..)
RECT_SIZES = (2 * KB, 8 * KB, 32 * KB)
RECT_SENDER = (0, 8)


def rect_cases(mesh) -> list:
    """(name, kind, (x0, y0, x1, y1), dests, size) for the sender (0, 8) on NoC 1: NoC 1's corner order (from the
    rectangle's bottom-right core to its top-left one), the sender outside."""
    v = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
    out = []
    for w, h in RECTS:
        rect = (v(w - 1, h - 1).x, v(w - 1, h - 1).y, v(0, 0).x, v(0, 0).y)
        out += [(f"multicast {s // KB} KB to {w} x {h}", 1, rect, w * h, s) for s in RECT_SIZES]
    assert len(out) <= SLOTS
    return out


def row_cases(mesh, arm: str) -> list:
    """the row arms' cases: (name, kind, (x0, y0, x1, y1), dests, size)."""
    v = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
    out = []
    if arm == "row":  # NoC 1's corner order: (8, 9) first
        r8, r4 = (v(8, 9).x, v(8, 9).y, v(1, 9).x, v(1, 9).y), (v(4, 9).x, v(4, 9).y, v(1, 9).x, v(1, 9).y)
        out += [(f"multicast {s // KB} KB to the row's 8", 1, r8, 8, s) for s in RECT_SIZES]
        out += [(f"stream {s // KB} KB to the row's 8", 2, r8, 8, s) for s in RECT_SIZES]
        out += [("stream 32 KB to the row's 4", 2, r4, 4, 32 * KB)]
    elif arm == "rects":
        for w, h in ((8, 1), (8, 8), (1, 8)):
            rect = (v(w - 1, h - 1).x, v(w - 1, h - 1).y, v(0, 0).x, v(0, 0).y)
            out += [(f"stream {s // KB} KB to {w} x {h}", 2, rect, w * h, s) for s in (8 * KB, 32 * KB)]
    elif arm == "linked":  # the row's 8 from (0, 9) on NoC 1: unlinked / linked streams, data + semaphore
        r8 = (v(8, 9).x, v(8, 9).y, v(1, 9).x, v(1, 9).y)
        for kind, what in ((2, "stream"), (4, "linked stream"), (5, "linked + sem"), (6, "unlinked + sem")):
            out += [(f"{what} {s // KB} KB to the row's 8", kind, r8, 8, s) for s in (8 * KB, 32 * KB)]
    elif arm == "rmx":  # rm_x's form from (0, 9) on NoC 1: reads alone, reads + multicasts, multicasts alone
        r8 = (v(8, 9).x, v(8, 9).y, v(1, 9).x, v(1, 9).y)
        out += [("reads 32 KB chunks", 7, r8, 8, 32 * KB), ("reads + linked mc + sem", 8, r8, 8, 32 * KB),
                ("reads + unlinked mc + sem", 9, r8, 8, 32 * KB), ("linked mc + sem alone", 5, r8, 8, 32 * KB)]
    elif arm == "lrect":  # linked on NoC 1 from the rect sender (0, 8): 8 x 8 and the column 1 x 8, 32 KB
        for w, h in ((8, 8), (1, 8)):
            rect = (v(w - 1, h - 1).x, v(w - 1, h - 1).y, v(0, 0).x, v(0, 0).y)
            for kind, what in ((2, "stream"), (4, "linked stream"), (5, "linked + sem")):
                out += [(f"{what} 32 KB to {w} x {h}", kind, rect, w * h, 32 * KB)]
    elif arm == "lrow0":  # linked on NoC 0 from (0, 9) to (1, 9) .. (8, 9), 32 KB (NoC 0's corner order)
        r8 = (v(1, 9).x, v(1, 9).y, v(8, 9).x, v(8, 9).y)
        for kind, what in ((2, "stream"), (4, "linked stream"), (5, "linked + sem")):
            out += [(f"{what} 32 KB to the row's 8 (NoC 0)", kind, r8, 8, 32 * KB)]
    elif arm in ("xproj",) + BG_ARMS:  # decode_matmul's x from (0, 0) on NoC 1 to the whole grid, the sender in it
        g = mesh.compute_with_storage_grid_size()
        rect = (v(g.x - 1, g.y - 1).x, v(g.x - 1, g.y - 1).y, v(0, 0).x, v(0, 0).y)
        dests = g.x * g.y - 1
        out += [(f"reads + linked mc + sem 16 KB to the grid", 8, rect, dests, 16 * KB),
                (f"linked mc + sem 16 KB to the grid", 5, rect, dests, 16 * KB),
                (f"reads 16 KB chunks", 7, rect, dests, 16 * KB)]
    elif arm == "tiny":  # small multicasts as a semaphore's, from (0, 9) on NoC 1: alone and back to back
        r8 = (v(8, 9).x, v(8, 9).y, v(1, 9).x, v(1, 9).y)
        out += [(f"multicast {s} B to the row's 8", 1, r8, 8, s) for s in (16, 256)]
        out += [(f"stream {s} B to the row's 8", 2, r8, 8, s) for s in (16, 256)]
    else:  # row0: NoC 0's corner order, (1, 9) first
        r8 = (v(1, 9).x, v(1, 9).y, v(8, 9).x, v(8, 9).y)
        out += [("multicast 32 KB to the row's 8", 1, r8, 8, 32 * KB), ("stream 32 KB to the row's 8", 2, r8, 8, 32 * KB),
                ("stream 8 KB to the row's 8", 2, r8, 8, 8 * KB),
                ("stream 2 KB writes to (1, 9)", 3, (v(1, 9).x, v(1, 9).y, 0, 0), 1, 2 * KB)]
    assert len(out) <= SLOTS
    return out


ARMS = ("brisc", "ncrisc", "contend", "rect", "row", "rects", "row0", "tiny", "linked", "rmx", "lrect", "lrow0", "xproj",
        "xprojbg", "xprojbgs", "xprojbgr", "xprojbgq", "xprojbgr1", "xprojbgr2", "xprojbgr8", "xprojbgr2k")
BG_ARMS = ("xprojbg", "xprojbgs", "xprojbgr", "xprojbgq", "xprojbgr1", "xprojbgr2", "xprojbgr8", "xprojbgr2k")
# (the receivers' background by requests in flight and size: (inflight, request bytes))
BG_SHAPE = {"xprojbgr1": (1, 8 * 1024), "xprojbgr2": (2, 8 * 1024), "xprojbgr8": (8, 8 * 1024), "xprojbgr2k": (4, 2 * 1024)}
# (a core's background bytes by arm, so that it outlasts the sender's cases with fewer cores reading faster)
BG_BYTES = {"xprojbg": BG_TOTAL, "xprojbgr": BG_TOTAL, "xprojbgq": 4 * BG_TOTAL, "xprojbgs": 8 * BG_TOTAL,
            "xprojbgr1": BG_TOTAL, "xprojbgr2": BG_TOTAL, "xprojbgr8": BG_TOTAL, "xprojbgr2k": BG_TOTAL // 2}


def program(mesh, res, arm: str, key: int, src=None, bg=None):
    rect8 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(8, 9))])  # (rows 8 / 9: the senders)
    rt = ttnn.RuntimeArgs()
    extra = []  # (the background kernel of xprojbg)
    if arm in ("xproj",) + BG_ARMS:  # the sender (0, 0) on BRISC / NoC 1, as decode_matmul_ctrl.cpp
        g = mesh.compute_with_storage_grid_size()
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        rect8 = grid  # (the CB on every core of the grid: the multicast's destinations)
        cs = row_cases(mesh, arm)
        args = [res.buffer_address(), ARMS.index(arm) * SLOTS, 0, len(cs)]
        for _, kind, r, dests, size in cs:
            args += [kind, *r, dests, size, REPS[size]]
        args += [src.buffer_address()]
        rt[0][0] = args
        risc, noc = ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1
        where = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        if arm in BG_ARMS:
            # (where the background runs: every core, the sender's only, the receivers only, every fourth receiver)
            pick = {"xprojbg": lambda i: True, "xprojbgs": lambda i: i == 0, "xprojbgq": lambda i: i != 0 and i % 4 == 0}.get(
                arm, lambda i: i != 0)  # (xprojbgr and the BG_SHAPE arms: the receivers only)
            inflight, req = BG_SHAPE.get(arm, (BG_INFLIGHT, BG_REQ))
            brt = ttnn.RuntimeArgs()
            ranges = []
            for y in range(g.y):
                for x in range(g.x):
                    i = y * g.x + x
                    if not pick(i):
                        continue
                    brt[x][y] = [bg[1].buffer_address(), i, bg[0].buffer_address(), BG_BYTES[arm], req, inflight,
                                 (7 * i) % BG_PAGES, BG_PAGES]  # fmt: skip
                    ranges.append(ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)))
            extra.append(ttnn.KernelDescriptor(
                kernel_source=BG_KERNEL, core_ranges=ttnn.CoreRangeSet(ranges), compile_time_args=[0, key], runtime_args=brt,
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ))  # fmt: skip
    elif arm in ("row", "rects", "row0", "tiny", "linked", "rmx", "lrect", "lrow0"):
        cs = row_cases(mesh, arm)
        sender = RECT_SENDER if arm in ("rects", "lrect") else (0, 9)
        args = [res.buffer_address(), ARMS.index(arm) * SLOTS, 1 if arm in ("row", "tiny", "linked", "rmx") else 0, len(cs)]
        for _, kind, r, dests, size in cs:
            args += [kind, *r, dests, size, REPS[size]]
        args += [src.buffer_address() if src is not None else 0]  # (the DRAM buffer the kinds 7..9 read)
        rt[sender[0]][sender[1]] = args
        risc = ttnn.DataMovementProcessor.RISCV_1 if arm in ("row", "tiny", "linked", "rmx") else ttnn.DataMovementProcessor.RISCV_0
        noc = ttnn.NOC.NOC_0 if arm in ("row0", "lrow0") else ttnn.NOC.NOC_1
        where = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*sender), ttnn.CoreCoord(*sender))])
    elif arm == "rect":
        cs = rect_cases(mesh)
        args = [res.buffer_address(), 3 * SLOTS, 1, len(cs)]
        for _, kind, r, dests, size in cs:
            args += [kind, *r, dests, size, REPS[size]]
        rt[RECT_SENDER[0]][RECT_SENDER[1]] = args
        risc, noc = ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1
        where = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*RECT_SENDER), ttnn.CoreCoord(*RECT_SENDER))])
    elif arm == "contend":
        v = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
        cores = [(x, 0) for x in range(8)]
        for x, _ in cores:
            rt[x][0] = [res.buffer_address(), 2 * SLOTS + x, 1, 1,
                        1, v(x, 7).x, v(x, 7).y, v(x, 0).x, v(x, 0).y, 7, AREA, REPS[AREA]]  # fmt: skip
        cs = [(f"multicast 256 KB to 7, column {x}", 1, None, 7, AREA) for x, _ in cores]
        risc, noc = ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1
        where = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))])
    else:
        n = 0 if arm == "brisc" else 1
        cs = cases(mesh, n)
        args = [res.buffer_address(), 0 if arm == "brisc" else SLOTS, n, len(cs)]
        for _, kind, r, dests, size in cs:
            args += [kind, *r, dests, size, REPS[size]]
        rt[0][0] = args
        risc = ttnn.DataMovementProcessor.RISCV_0 if n == 0 else ttnn.DataMovementProcessor.RISCV_1
        noc = ttnn.NOC.NOC_0 if n == 0 else ttnn.NOC.NOC_1
        where = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL, core_ranges=where,
        compile_time_args=[0, key],  # (a program an arm: generic_op's cache does not see the runtime args)
        runtime_args=rt, config=ttnn.DataMovementConfigDescriptor(processor=risc, noc=noc),
    )  # fmt: skip
    cbs = [  # on the 8 x 8 cores: the records and the area, at the same address everywhere
        ttnn.CBDescriptor(
            total_size=8192 + AREA, core_ranges=rect8,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)],
        )
    ]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=[kernel] + extra, semaphores=[], cbs=cbs), cs


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_nocmc_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():  # (a device timeout fails the test)
            raise


def bench(mesh):
    rm, dram_mc = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, len(ARMS) * SLOTS, 16]), ttnn.uint32, rm, mesh, dram_mc)
    # (generic_op takes an input and an output: an unused one in front of the records)
    pad = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 8, 16]), ttnn.uint32, rm, mesh, dram_mc)
    # the DRAM buffer the arm rmx reads: 128 pages of 2 KB (rows of 512 uint32) over the banks
    src = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 128, 512]), ttnn.uint32, rm, mesh, dram_mc)
    # xprojbg: the background's DRAM buffer (BG_PAGES pages of BG_REQ bytes over the banks) and its records
    bsrc = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, BG_PAGES, BG_REQ // 4]), ttnn.uint32, rm, mesh, dram_mc)
    bres = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 256, 16]), ttnn.uint32, rm, mesh, dram_mc)
    print(f"NOCMC {mesh.get_num_devices()} chips; the probe at logical (0, 0) = virtual "
          f"{mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))}", flush=True)  # fmt: skip
    out = {"arms": {}}
    bad = 0
    arms = os.environ.get("NOCMC_ARMS", ",".join(ARMS)).split(",")
    for i, arm in enumerate(ARMS):
        if arm not in arms:
            continue
        prog, cs = program(mesh, res, arm, 1 + i, src, (bsrc, bres))
        ttnn.generic_op([pad, res], prog)
        ttnn.synchronize_device(mesh)
        base = ARMS.index(arm) * SLOTS
        chips = []
        for chip in ttnn.get_device_tensors(res):
            rec = (ttnn.to_torch(chip).to(torch.int64)[0, 0] & M32).tolist()
            chips.append(rec[base : base + len(cs)])
        rows = []
        for c, (name, kind, _r, dests, size) in enumerate(cs):
            recs = [ch[c] for ch in chips]
            magic = c if arm != "contend" else 0  # (the contend cores: each its case 0)
            ok = all(r[0] == ((0xC0D3 << 16) | magic) for r in recs)
            bad += 0 if ok else 1
            reps = REPS[size]
            per = [r[10] / reps for r in recs]
            med = statistics.median(per)
            rows.append({"name": name, "kind": kind, "dests": dests, "size": size, "per_transfer": per,
                         "cold": [r[9] / reps for r in recs], "min": [r[11] for r in recs],
                         "max": [r[12] for r in recs], "magic_ok": ok, "rect": recs[0][2:6]})  # fmt: skip
            print(f"NOCMC {arm:7s} {name:32s}: {med:9.1f} cycles a transfer, {size / max(med, 1e-9):6.1f} B/c ({min(per):.1f}.."
                  f"{max(per):.1f} over chips){'' if ok else '  RECORD MISSING'}", flush=True)  # fmt: skip
        out["arms"][arm] = rows
        if arm in BG_ARMS:  # the background's own time a core (cycles), over the chips: it must outlast the cases
            g = mesh.compute_with_storage_grid_size()
            bt = []
            for chip in ttnn.get_device_tensors(bres):
                rec = (ttnn.to_torch(chip).to(torch.int64)[0, 0] & M32).tolist()
                bt += [r[3] for r in rec[: g.x * g.y] if r[0] >> 16 == 0xB6]
            sender_total = sum(2 * statistics.median(r["per_transfer"]) * REPS[r["size"]] for r in rows)
            print(f"NOCMC {arm} background: {len(bt)} cores, median {statistics.median(bt) if bt else 0:.0f} cycles "
                  f"(min {min(bt) if bt else 0}), the sender's cases ~{sender_total:.0f} cycles", flush=True)  # fmt: skip
            out.setdefault("background", {})[arm] = bt
    path = os.environ.get("NOCMC_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    print(f"RESULT nocmc: {len(out['arms'])} arms on {mesh.get_num_devices()} chips; records missing {bad}", flush=True)
    for t in (res, pad, src, bsrc, bres):
        ttnn.deallocate(t)
